"""Offline LR-only split; policy optimizer.step is prohibited by the fixture."""
from copy import deepcopy
import pickle

import numpy as np
import pytest
import torch

from pvpbot2.boundary_ppo import BoundaryMaskablePPO
from pvpbot2.checkpoint import capture_rng_state
from pvpbot2.full_tactic_policy import (FullTacticMaskablePolicy, migrate_distance_local_roll_readout,
    migrate_distance_local_roll_learning_rate, apply_defense_roll_readout_lr_multipliers,
    apply_semantic_actor_first_lr_multiplier)
from pvpbot2.frozen_inference import frozen_rollout_policy
from pvpbot2.model_migration import parameter_hashes, optimizer_state_hashes
from test_distance_local_roll_readout import predecessor, observed
from test_defense_roll_readout_learning_rate import direct_model
from test_full_tactic_head_input_scale import model, cases, outputs
from test_semantic_actor_first_learning_rate import rank1_model, compensated_model, scaled_model


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)


@pytest.fixture
def local_model(predecessor):
    m = predecessor
    migrate_distance_local_roll_readout(m, evidence_source='synthetic LR source')
    with torch.no_grad():
        m.policy.distance_local_roll.weight.copy_(torch.linspace(.08, -.3, 11))
        m.policy.defense_roll_readout.net[-1].weight.fill_(.01)
    return m


def sample(m):
    obs, masks, actions = cases(m)
    obs += observed(m.policy.distance_local_roll, [1., 2., 5., 8.])
    obs[2, m.policy.distance_local_roll.feature_indices[1]] = 0.
    return obs, masks, actions


def probabilities(policy, obs, masks):
    with torch.no_grad():
        return [d.probs.clone() for d in policy.get_distribution(obs, action_masks=masks).distributions]


def assert_groups(policy, multiplier, base_lr):
    parameters = dict(policy.named_parameters())
    semantic = [p for n, p in parameters.items() if n in
                ('mlp_extractor.semantic_policy.0.weight', 'mlp_extractor.semantic_policy.0.bias')]
    direct = [p for n, p in parameters.items() if n.startswith('defense_roll_readout.')]
    local = [parameters['distance_local_roll.weight']]
    selected = set(semantic+direct+local)
    base = [p for p in parameters.values() if p not in selected]
    assert len(policy.optimizer.param_groups) == 4
    for group, wanted, scale in zip(policy.optimizer.param_groups, (base, semantic, direct, local),
                                   (1., .01, 30., multiplier)):
        assert len(group['params']) == len(wanted)
        assert all(a is b for a, b in zip(group['params'], wanted))
        assert group['lr'] == pytest.approx(base_lr*scale)
    assert len(set(p for g in policy.optimizer.param_groups for p in g['params'])) == len(parameters)


@pytest.mark.parametrize('populated_local_state', [False, True])
def test_exact_state_forward_RNG_and_all_serialization_paths(local_model, tmp_path, populated_local_state):
    m = local_model; optimizer = m.policy.optimizer
    for p in m.policy.defense_roll_readout.parameters():
        optimizer.state[p] = dict(step=torch.tensor(96.), exp_avg=torch.full_like(p, .0002),
                                  exp_avg_sq=torch.full_like(p, .000003))
    if populated_local_state:
        p = m.policy.distance_local_roll.weight
        optimizer.state[p] = dict(step=torch.tensor(47.), exp_avg=torch.linspace(-.003, .003, 11),
                                  exp_avg_sq=torch.linspace(.000001, .000002, 11))
    obs, masks, actions = sample(m)
    before_outputs = outputs(m.policy, obs, masks, actions)+tuple(probabilities(m.policy, obs, masks))
    weights, adam = parameter_hashes(m), optimizer_state_hashes(m)
    parameters = dict(m.policy.named_parameters())
    references = {n: optimizer.state.get(p) for n, p in parameters.items()}
    old_group_objects = list(optimizer.param_groups)
    counters = {n: getattr(m, n) for n in ('num_timesteps', '_n_updates', '_episode_num', '_total_timesteps',
                                          '_current_progress_remaining', 'boundary_policy_version')}
    rng = capture_rng_state()
    report = migrate_distance_local_roll_learning_rate(m, multiplier=300., evidence_source='synthetic LR-only experiment')
    after_rng = capture_rng_state()
    assert report['all_parameters_buffers_and_Adam_moments_steps_exact']
    assert m.policy.optimizer is optimizer and parameter_hashes(m) == weights
    assert all(dict(m.policy.named_parameters())[n] is p and optimizer.state.get(p) is references[n]
               for n, p in parameters.items())
    assert all(a is b for a, b in zip(optimizer.param_groups[:3], old_group_objects))
    assert optimizer_state_hashes(m)['state'] == adam['state']
    expected = deepcopy(adam['groups']); expected[2]['params'].remove('distance_local_roll.weight')
    assert optimizer_state_hashes(m)['groups'][:3] == expected
    assert counters == {n: getattr(m, n) for n in counters}
    assert rng['python'] == after_rng['python'] and pickle.dumps(rng['numpy']) == pickle.dumps(after_rng['numpy'])
    assert torch.equal(rng['torch_cpu'], after_rng['torch_cpu'])
    assert_groups(m.policy, 300., adam['groups'][0]['lr'])
    m.save(tmp_path/'four_group')
    restored = BoundaryMaskablePPO.load(tmp_path/'four_group', device='cpu', env=None)
    assert parameter_hashes(restored) == weights
    assert optimizer_state_hashes(restored) == optimizer_state_hashes(m)
    assert restored.policy_kwargs['distance_local_roll_lr_multiplier'] == 300.
    assert_groups(restored.policy, 300., adam['groups'][0]['lr'])
    restored.policy.save(tmp_path/'standalone')
    standalone = FullTacticMaskablePolicy.load(tmp_path/'standalone', device='cpu')
    assert_groups(standalone, 300., 0.)
    frozen, _ = frozen_rollout_policy(restored, device='cpu')
    for policy in (m.policy, restored.policy, standalone, frozen):
        current = outputs(policy, obs, masks, actions)+tuple(probabilities(policy, obs, masks))
        for x, y in zip(current, before_outputs):
            assert x.dtype == y.dtype
            torch.testing.assert_close(x, y, rtol=0, atol=0)


def test_native_schedule_and_helpers_apply_four_multipliers_once(local_model):
    m = local_model
    migrate_distance_local_roll_learning_rate(m, multiplier=300, evidence_source='scheduler')
    class Logger:
        def __init__(self): self.values = {}
        def record(self, key, value, **kwargs): self.values[key] = value
    m._logger = Logger(); m.lr_schedule = lambda p: 1e-4*p
    state_before = optimizer_state_hashes(m)['state']
    for progress in (1., .37, 0., .9):
        m._current_progress_remaining = progress
        for _ in range(3):
            m._update_learning_rate(m.policy.optimizer)
            m._update_learning_rate([m.policy.optimizer])
            apply_defense_roll_readout_lr_multipliers(m.policy, m.policy.optimizer)
            apply_semantic_actor_first_lr_multiplier(m.policy, m.policy.optimizer)
            assert_groups(m.policy, 300., 1e-4*progress)
            assert m._logger.values['train/distance_local_roll_learning_rate'] == pytest.approx(1e-4*progress*300)
    assert optimizer_state_hashes(m)['state'] == state_before


def test_native_evaluate_gradients_and_legal_masks_exact_after_LR_only_split(local_model):
    m = local_model
    obs, masks, actions = sample(m)
    def gradients():
        m.policy.optimizer.zero_grad(set_to_none=True)
        value, logp, entropy = m.policy.evaluate_actions(obs, actions, action_masks=masks)
        (value.square().mean()-logp.mean()-.02*entropy.mean()).backward()
        return {n: None if p.grad is None else p.grad.clone() for n, p in m.policy.named_parameters()}
    before = gradients()
    assert torch.isfinite(before['distance_local_roll.weight']).all()
    assert before['distance_local_roll.weight'].abs().max() > 0
    m.policy.optimizer.zero_grad(set_to_none=True)
    migrate_distance_local_roll_learning_rate(m, multiplier=300., evidence_source='gradient equivalence')
    after = gradients()
    for n in before:
        if before[n] is None: assert after[n] is None
        else: torch.testing.assert_close(after[n], before[n], rtol=0, atol=0)
    probs = probabilities(m.policy, obs, masks)[2]
    assert probs[0, 1] == 0 and probs[2, 1] == 0


@pytest.mark.parametrize('corruption', ['order', 'duplicate', 'multiplier', 'option', 'role', 'config'])
def test_corrupt_four_group_contract_is_rejected_without_reassigning_LR(local_model, corruption):
    m = local_model
    migrate_distance_local_roll_learning_rate(m, multiplier=300., evidence_source='guard')
    groups = m.policy.optimizer.param_groups
    if corruption == 'order': groups[2]['params'].reverse()
    elif corruption == 'duplicate': groups[3]['params'].append(groups[2]['params'][0])
    elif corruption == 'multiplier': groups[3]['lr_multiplier'] = 30.
    elif corruption == 'option': groups[3]['eps'] *= 2
    elif corruption == 'role': groups[3]['distance_local_roll_role'] = 'wrong'
    else: m.policy.distance_local_roll_lr_multiplier = None
    old_lrs = [g['lr'] for g in groups]
    with pytest.raises(ValueError): apply_defense_roll_readout_lr_multipliers(m.policy, m.policy.optimizer)
    assert [g['lr'] for g in groups] == old_lrs


def test_bad_migration_is_rejected_before_weights_Adam_or_config_change(local_model):
    m = local_model
    weights, adam = parameter_hashes(m), optimizer_state_hashes(m)
    for multiplier in (0, -1, True, '300', float('nan'), float('inf')):
        with pytest.raises(ValueError):
            migrate_distance_local_roll_learning_rate(m, multiplier=multiplier, evidence_source='invalid')
    m.rollout_buffer.pos = 1
    with pytest.raises(ValueError): migrate_distance_local_roll_learning_rate(m, multiplier=300, evidence_source='pending')
    m.rollout_buffer.pos = 0
    assert parameter_hashes(m) == weights and optimizer_state_hashes(m) == adam
    assert m.policy.distance_local_roll_lr_multiplier is None
    migrate_distance_local_roll_learning_rate(m, multiplier=300, evidence_source='valid')
    adam = optimizer_state_hashes(m)
    with pytest.raises(ValueError): migrate_distance_local_roll_learning_rate(m, multiplier=300, evidence_source='duplicate')
    assert parameter_hashes(m) == weights and optimizer_state_hashes(m) == adam


def test_constructor_rejects_multiplier_without_exact_branch_or_finite_positive_value(local_model):
    options = local_model.policy._get_constructor_parameters()
    for values in ({'distance_local_roll_lr_multiplier': 300., 'distance_local_roll_version': None},
                   {'distance_local_roll_lr_multiplier': 300., 'defense_roll_readout_lr_multiplier': 10.},
                   {'distance_local_roll_lr_multiplier': True},
                   {'distance_local_roll_lr_multiplier': float('nan')},
                   {'distance_local_roll_lr_multiplier': 0}):
        with pytest.raises(ValueError): FullTacticMaskablePolicy(**{**options, **values})


def test_missing_saved_field_reloads_legacy_three_groups_exactly(local_model, tmp_path):
    m = local_model
    assert 'distance_local_roll_lr_multiplier' not in m.policy_kwargs
    weights, adam = parameter_hashes(m), optimizer_state_hashes(m)
    m.save(tmp_path/'legacy')
    restored = BoundaryMaskablePPO.load(tmp_path/'legacy', device='cpu', env=None)
    assert restored.policy.distance_local_roll_lr_multiplier is None
    assert len(restored.policy.optimizer.param_groups) == 3
    assert parameter_hashes(restored) == weights and optimizer_state_hashes(restored) == adam
    apply_defense_roll_readout_lr_multipliers(restored.policy, restored.policy.optimizer)
    assert optimizer_state_hashes(restored) == adam
