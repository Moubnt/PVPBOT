"""Offline representation/migration tests; no optimizer steps or game access."""
from copy import deepcopy
import pickle

import numpy as np
import pytest
import torch

from pvpbot2.boundary_ppo import BoundaryMaskablePPO
from pvpbot2.checkpoint import capture_rng_state
from pvpbot2.defense_roll_readout import FEATURE_SPECS
from pvpbot2.distance_local_roll_readout import DistanceLocalRollReadout, VERSION
from pvpbot2.full_tactic_policy import (FullTacticMaskablePolicy,
    migrate_defense_roll_readout_learning_rate, migrate_distance_local_roll_readout,
    apply_defense_roll_readout_lr_multipliers)
from pvpbot2.frozen_inference import frozen_rollout_policy
from pvpbot2.model_migration import parameter_hashes, optimizer_state_hashes
from test_defense_roll_readout_learning_rate import direct_model
from test_full_tactic_head_input_scale import model, cases, outputs
from test_semantic_actor_first_learning_rate import rank1_model, compensated_model, scaled_model


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)


@pytest.fixture
def radial():
    names = [n for n, _ in FEATURE_SPECS]
    schema = dict(short_names=names, short_shape=[2, len(names)],
                  long_shape=[1, 1], candidate_shape=[1, 1], flat_shape=[2*len(names)+2])
    return DistanceLocalRollReadout(schema)


def observed(branch, distances):
    obs = torch.zeros(len(distances), branch.observation_dimension, dtype=branch.weight.dtype)
    obs[:, branch.feature_indices[:2]] = 1.
    obs[:, branch.feature_indices[2]] = torch.tensor(distances, dtype=obs.dtype)/20.
    return obs


@pytest.fixture
def predecessor(direct_model):
    migrate_defense_roll_readout_learning_rate(direct_model, multiplier=30., evidence_source='synthetic LR30')
    return direct_model


def test_normalized_gaussian_basis_and_eleven_zero_weights(radial):
    obs = observed(radial, [0., .5, 1., 4., 10., 18.])
    assert sum(p.numel() for p in radial.parameters()) == 11
    assert radial(obs).shape == (6, 1) and torch.count_nonzero(radial(obs)) == 0
    expected = torch.softmax(-.5*((torch.tensor([0., .5, 1., 4., 10., 18.])[:, None]
                                    - torch.arange(11))/.75).square(), dim=-1)
    torch.testing.assert_close(radial.basis(obs), expected, atol=2e-7, rtol=2e-6)
    torch.testing.assert_close(radial.basis(obs).sum(-1), torch.ones(6))
    assert radial.selection['indices'][0] == len(FEATURE_SPECS)
    assert all(isinstance(v, torch.Tensor) for v in radial.state_dict().values())
    # Native module dtype conversion preserves contract and backpropagation.
    radial.double()
    with torch.no_grad(): radial.weight.copy_(torch.arange(11, dtype=torch.float64))
    radial(obs.double()).sum().backward()
    assert torch.isfinite(radial.weight.grad).all() and radial.weight.grad.sum() == pytest.approx(6.)


def test_unknown_position_contributes_zero_after_learning_not_distance_zero(radial):
    obs = observed(radial, [0., 0., 4., 4., 4., -1., float('nan'), float('inf')])
    obs[1, radial.feature_indices[0]] = 0.
    obs[2, radial.feature_indices[1]] = 0.
    obs[3, radial.feature_indices[0]] = .5
    obs[4, radial.feature_indices[1]] = float('nan')
    with torch.no_grad(): radial.weight.fill_(2.)
    result = radial(obs)
    assert result[0].item() == pytest.approx(2.)
    assert torch.equal(result[1:], torch.zeros_like(result[1:]))
    radial.weight.grad = None
    radial(obs[1:]).sum().backward()
    assert torch.equal(radial.weight.grad, torch.zeros_like(radial.weight))


@pytest.mark.parametrize('buffer', ['contract_fingerprint', 'feature_indices', 'feature_multipliers', 'centers_metres', 'width_metres'])
def test_saved_contract_rejects_corruption_even_non_strict(radial, buffer):
    state = deepcopy(radial.state_dict())
    state[buffer].view(-1)[0] += 1
    with pytest.raises(RuntimeError): radial.load_state_dict(state, strict=False)


def test_migration_preserves_old_outputs_Adam_RNG_counts_and_roundtrip(predecessor, tmp_path):
    m = predecessor
    for p in m.policy.defense_roll_readout.parameters():
        m.policy.optimizer.state[p] = dict(step=torch.tensor(99.), exp_avg=torch.full_like(p, .001),
                                          exp_avg_sq=torch.full_like(p, .00002))
    with torch.no_grad(): m.policy.defense_roll_readout.net[-1].weight.fill_(.02)
    # Reliable and unknown inputs; all three output classes include singleton masks.
    obs, masks, actions = cases(m)
    probe = DistanceLocalRollReadout(m.policy.full_tactic_schema)
    obs += observed(probe, [1., 2., 5., 8.])
    obs[2, probe.feature_indices[1]] = 0.
    expected = outputs(m.policy, obs, masks, actions)
    old = dict(m.policy.named_parameters()); optimizer = m.policy.optimizer
    state_refs = {n: optimizer.state.get(p) for n, p in old.items()}
    hashes, adam = parameter_hashes(m), optimizer_state_hashes(m)
    counts = (m.num_timesteps, m._n_updates, m._episode_num, m.boundary_policy_version)
    rng = capture_rng_state()
    report = migrate_distance_local_roll_readout(m, evidence_source='synthetic locality experiment')
    after_rng = capture_rng_state()
    assert report['new_parameter_count'] == 11 and report['no_training_performed']
    assert m.policy.optimizer is optimizer
    assert all(dict(m.policy.named_parameters())[n] is p and optimizer.state.get(p) is state_refs[n] for n, p in old.items())
    assert all(parameter_hashes(m)[n] == h for n, h in hashes.items())
    assert optimizer_state_hashes(m)['state'] == adam['state']
    wanted_groups = deepcopy(adam['groups']); wanted_groups[2]['params'].append('distance_local_roll.weight')
    assert optimizer_state_hashes(m)['groups'] == wanted_groups
    assert m.policy.distance_local_roll.weight not in optimizer.state
    assert m.policy.distance_local_roll.weight.dtype == torch.float32  # rank1 head stores float64 internally
    assert counts == (m.num_timesteps, m._n_updates, m._episode_num, m.boundary_policy_version)
    assert rng['python'] == after_rng['python'] and pickle.dumps(rng['numpy']) == pickle.dumps(after_rng['numpy'])
    assert torch.equal(rng['torch_cpu'], after_rng['torch_cpu'])
    for x, y in zip(outputs(m.policy, obs, masks, actions), expected):
        assert x.dtype == y.dtype
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    m.save(tmp_path/'local_zero')
    restored = BoundaryMaskablePPO.load(tmp_path/'local_zero', device='cpu', env=None)
    assert parameter_hashes(restored) == parameter_hashes(m)
    assert optimizer_state_hashes(restored) == optimizer_state_hashes(m)
    assert restored.policy_kwargs['distance_local_roll_version'] == VERSION
    # Nonzero saved weights and populated new Adam state must also roundtrip.
    with torch.no_grad(): m.policy.distance_local_roll.weight.copy_(torch.linspace(.3, -.4, 11))
    p = m.policy.distance_local_roll.weight
    optimizer.state[p] = dict(step=torch.tensor(2.), exp_avg=torch.full_like(p, .002), exp_avg_sq=torch.full_like(p, .00001))
    expected = outputs(m.policy, obs, masks, actions)
    m.save(tmp_path/'local_nonzero')
    restored = BoundaryMaskablePPO.load(tmp_path/'local_nonzero', device='cpu', env=None)
    assert parameter_hashes(restored) == parameter_hashes(m)
    assert optimizer_state_hashes(restored) == optimizer_state_hashes(m)
    restored.policy.save(tmp_path/'standalone')
    standalone = FullTacticMaskablePolicy.load(tmp_path/'standalone', device='cpu')
    frozen, _ = frozen_rollout_policy(restored, device='cpu')
    for policy in (restored.policy, standalone, frozen):
        for x, y in zip(outputs(policy, obs, masks, actions), expected):
            torch.testing.assert_close(x, y, rtol=0, atol=0)


def test_Roll_only_delta_respects_masks_and_native_PPO_local_gradient(predecessor):
    m = predecessor
    migrate_distance_local_roll_readout(m, evidence_source='native synthetic loss')
    branch = m.policy.distance_local_roll
    obs = observed(branch, [1., 6.])
    masks = np.zeros((2, 27), bool); masks[:, [0, 9, 12, 13]] = True
    actions = torch.tensor([[0, 0, 1], [0, 0, 1]])
    before = outputs(m.policy, obs, masks, actions)
    with torch.no_grad(): branch.weight.fill_(.125)
    after = outputs(m.policy, obs, masks, actions)
    expected = before[0].clone(); expected[:, 13] += .125
    torch.testing.assert_close(after[0], expected, rtol=0, atol=1e-7)
    torch.testing.assert_close(after[1], before[1], rtol=0, atol=0)
    with torch.no_grad(): branch.weight.zero_()
    # Native evaluate_actions, clipped surrogate, entropy and critic paths;
    # synthetic opposing advantages verify reachable local learning, not labels.
    with torch.no_grad(): values, old_logp, _ = m.policy.evaluate_actions(obs, actions, action_masks=masks)
    advantages = torch.tensor([1., -1.]); advantages = (advantages-advantages.mean())/(advantages.std()+1e-8)
    values2, logp, entropy = m.policy.evaluate_actions(obs, actions, action_masks=masks)
    ratio = (logp-old_logp).exp()
    loss = -torch.minimum(advantages*ratio, advantages*ratio.clamp(.8, 1.2)).mean()
    loss = loss - .02*entropy.mean() + m.vf_coef*(values2.flatten()-values.flatten()).square().mean()
    loss.backward()
    grad = branch.weight.grad.clone()
    assert torch.isfinite(grad).all() and torch.all(grad[:3] < 0) and torch.all(grad[4:] > 0)
    m.policy.optimizer.zero_grad(set_to_none=True)
    masks[:, 13] = False; actions[:, 2] = 0
    with torch.no_grad(): branch.weight.fill_(100.)
    dist = m.policy.get_distribution(obs, action_masks=masks)
    assert torch.count_nonzero(dist.distributions[2].probs[:, 1]) == 0
    (-dist.log_prob(actions).mean()-.02*dist.entropy().mean()).backward()
    assert torch.equal(branch.weight.grad, torch.zeros_like(branch.weight))


def test_repeated_native_scheduler_preserves_old_groups_and_appended_order(predecessor):
    m = predecessor
    migrate_distance_local_roll_readout(m, evidence_source='schedule')
    original_names = [g['params'] for g in optimizer_state_hashes(m)['groups']]
    class Logger:
        def record(self, *args): pass
    m._logger = Logger(); m.lr_schedule = lambda progress: 1e-4*progress
    for progress in (1., .37, 0., .9):
        m._current_progress_remaining = progress
        for _ in range(3):
            m._update_learning_rate(m.policy.optimizer)
            apply_defense_roll_readout_lr_multipliers(m.policy, m.policy.optimizer)
            assert [g['lr'] for g in m.policy.optimizer.param_groups] == pytest.approx([progress*1e-4*s for s in (1., .01, 30.)])
            assert [g['params'] for g in optimizer_state_hashes(m)['groups']] == original_names


@pytest.mark.parametrize('condition', ['nonempty', 'wrong_lr', 'reordered_group', 'pending_gradient'])
def test_invalid_predecessor_rejected_without_any_state_mutation(predecessor, condition):
    m = predecessor
    if condition == 'nonempty': m.rollout_buffer.pos = 1
    elif condition == 'wrong_lr': m.policy.optimizer.param_groups[2]['lr'] *= 2
    elif condition == 'reordered_group': m.policy.optimizer.param_groups[2]['params'].reverse()
    else: next(m.policy.parameters()).grad = torch.zeros_like(next(m.policy.parameters()))
    hashes, adam = parameter_hashes(m), optimizer_state_hashes(m)
    with pytest.raises(ValueError): migrate_distance_local_roll_readout(m, evidence_source='guard')
    assert parameter_hashes(m) == hashes and optimizer_state_hashes(m) == adam
    assert not hasattr(m.policy, 'distance_local_roll')


def test_constructor_refuses_unknown_or_unscoped_extension_and_duplicate_migration(predecessor):
    m = predecessor
    options = m.policy._get_constructor_parameters()
    for changes in ({'distance_local_roll_version': 'unknown'},
                    {'distance_local_roll_version': VERSION, 'defense_roll_readout_lr_multiplier': 10.}):
        with pytest.raises(ValueError): FullTacticMaskablePolicy(**{**options, **changes})
    migrate_distance_local_roll_readout(m, evidence_source='valid')
    before, adam = parameter_hashes(m), optimizer_state_hashes(m)
    with pytest.raises(ValueError): migrate_distance_local_roll_readout(m, evidence_source='duplicate')
    assert parameter_hashes(m) == before and optimizer_state_hashes(m) == adam
