"""Offline LR-only checks; no real data collection, training, or game control."""
from copy import deepcopy
import pickle
import numpy as np
import pytest
import torch

from pvpbot2.boundary_ppo import BoundaryMaskablePPO
from pvpbot2.checkpoint import capture_rng_state
from pvpbot2.full_tactic_policy import (
    FullTacticMaskablePolicy, DEFENSE_ROLL_READOUT_LR_VERSION,
    migrate_semantic_actor_first_learning_rate, migrate_defense_roll_readout,
    migrate_defense_roll_readout_learning_rate,
    apply_defense_roll_readout_lr_multipliers, apply_semantic_actor_first_lr_multiplier)
from pvpbot2.frozen_inference import frozen_rollout_policy
from pvpbot2.model_migration import parameter_hashes, optimizer_state_hashes
from test_full_tactic_head_input_scale import model, cases, outputs
from test_semantic_actor_first_learning_rate import rank1_model, compensated_model, scaled_model


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)


@pytest.fixture
def direct_model(rank1_model):
    m = rank1_model
    migrate_semantic_actor_first_learning_rate(m, evidence_source='synthetic source')
    migrate_defense_roll_readout(m)
    return m


def assert_groups(policy, multiplier, base_lr):
    names = dict(policy.named_parameters())
    direct = [p for n, p in names.items() if n.startswith('defense_roll_readout.')]
    semantic = [names['mlp_extractor.semantic_policy.0.'+name] for name in ('weight', 'bias')]
    excluded = set(direct+semantic)
    base = [p for p in names.values() if p not in excluded]
    assert len(policy.optimizer.param_groups) == 3
    flat = []
    for group, expected, scale in zip(policy.optimizer.param_groups, (base, semantic, direct), (1., .01, multiplier)):
        assert len(group['params']) == len(expected)
        assert all(a is b for a, b in zip(group['params'], expected))
        assert group['lr'] == pytest.approx(base_lr*scale)
        flat.extend(group['params'])
    assert len(flat) == len(set(flat)) == len(names)


@pytest.mark.parametrize('multiplier', [10., 30.])
@pytest.mark.parametrize('populated_direct_state', [False, True])
def test_migration_exact_state_order_RNG_forward_and_native_roundtrip(direct_model, tmp_path, multiplier, populated_direct_state):
    m = direct_model
    if populated_direct_state:
        for p in m.policy.defense_roll_readout.parameters():
            m.policy.optimizer.state[p] = dict(step=torch.tensor(88.),
                exp_avg=torch.full_like(p, .00017), exp_avg_sq=torch.full_like(p, .00003))
    with torch.no_grad():
        m.policy.defense_roll_readout.net[-1].weight.fill_(.005)
    obs, masks, actions = cases(m)
    expected = outputs(m.policy, obs, masks, actions)
    before, adam = parameter_hashes(m), optimizer_state_hashes(m)
    params = dict(m.policy.named_parameters())
    optimizer = m.policy.optimizer
    state_refs = {name: optimizer.state.get(p) for name, p in params.items()}
    counters = (m.num_timesteps, m._n_updates, m._episode_num, m.boundary_policy_version)
    rng = capture_rng_state()
    report = migrate_defense_roll_readout_learning_rate(m, multiplier=multiplier, evidence_source='synthetic direct LR')
    after_rng = capture_rng_state()
    assert m.policy.optimizer is optimizer
    assert all(params[name] is p for name, p in m.policy.named_parameters())
    assert all(optimizer.state.get(p) is state_refs[name] for name, p in params.items())
    assert parameter_hashes(m) == before and optimizer_state_hashes(m)['state'] == adam['state']
    assert counters == (m.num_timesteps, m._n_updates, m._episode_num, m.boundary_policy_version)
    assert rng['python'] == after_rng['python']
    assert pickle.dumps(rng['numpy']) == pickle.dumps(after_rng['numpy'])
    assert torch.equal(rng['torch_cpu'], after_rng['torch_cpu'])
    assert report['all_parameters_and_Adam_moments_steps_exact']
    after_groups = optimizer_state_hashes(m)['groups']
    for before_group, after_group in zip(adam['groups'], after_groups):
        assert {k: v for k, v in before_group.items() if k != 'params'} == {k: v for k, v in after_group.items() if k != 'params'}
    assert after_groups[0]['params'] == [n for n in adam['groups'][0]['params'] if not n.startswith('defense_roll_readout.')]
    assert after_groups[1]['params'] == adam['groups'][1]['params']
    assert after_groups[2]['params'] == [n for n in adam['groups'][0]['params'] if n.startswith('defense_roll_readout.')]
    assert_groups(m.policy, multiplier, adam['groups'][0]['lr'])
    for x, y in zip(outputs(m.policy, obs, masks, actions), expected):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    m.save(tmp_path/'direct_lr')
    restored = BoundaryMaskablePPO.load(tmp_path/'direct_lr', env=None, device='cpu')
    assert parameter_hashes(restored) == before
    assert optimizer_state_hashes(restored) == optimizer_state_hashes(m)
    assert restored.policy_kwargs['defense_roll_readout_optimizer_version'] == DEFENSE_ROLL_READOUT_LR_VERSION
    assert restored.policy_kwargs['defense_roll_readout_lr_multiplier'] == multiplier
    assert_groups(restored.policy, multiplier, adam['groups'][0]['lr'])
    restored.policy.save(tmp_path/'standalone')
    standalone = FullTacticMaskablePolicy.load(tmp_path/'standalone', device='cpu')
    assert_groups(standalone, multiplier, 0.)
    frozen, _ = frozen_rollout_policy(restored, device='cpu')
    for policy in (restored.policy, standalone, frozen):
        for x, y in zip(outputs(policy, obs, masks, actions), expected):
            torch.testing.assert_close(x, y, rtol=0, atol=0)


@pytest.mark.parametrize('multiplier', [10., 30.])
def test_native_scheduler_and_helpers_assign_once_without_compounding(direct_model, multiplier):
    m = direct_model
    migrate_defense_roll_readout_learning_rate(m, multiplier=multiplier, evidence_source='schedule')
    class Logger:
        def record(self, *args): pass
    m._logger = Logger()
    m.lr_schedule = lambda progress: 1e-4*progress
    for progress in (1., .37, 0., .9):
        m._current_progress_remaining = progress
        for _ in range(3):
            m._update_learning_rate(m.policy.optimizer)
            m._update_learning_rate([m.policy.optimizer])
            apply_defense_roll_readout_lr_multipliers(m.policy, m.policy.optimizer)
            apply_semantic_actor_first_lr_multiplier(m.policy, m.policy.optimizer)
            assert_groups(m.policy, multiplier, 1e-4*progress)


def test_LR_migration_does_not_change_native_evaluate_action_gradients(direct_model):
    m = direct_model
    obs, masks, actions = cases(m)
    def gradients():
        m.policy.optimizer.zero_grad(set_to_none=True)
        value, logp, entropy = m.policy.evaluate_actions(obs, actions, action_masks=masks)
        (value.square().mean()-logp.mean()-.02*entropy.mean()).backward()
        return {n: None if p.grad is None else p.grad.clone() for n, p in m.policy.named_parameters()}
    before = gradients()
    m.policy.optimizer.zero_grad(set_to_none=True)
    migrate_defense_roll_readout_learning_rate(m, multiplier=10, evidence_source='gradient equivalence')
    after = gradients()
    for name in before:
        if before[name] is None: assert after[name] is None
        else: torch.testing.assert_close(before[name], after[name], rtol=0, atol=0)


@pytest.mark.parametrize('mutation', ['membership', 'multiplier', 'epsilon', 'role'])
def test_scheduler_rejects_corrupt_third_group(direct_model, mutation):
    m = direct_model
    migrate_defense_roll_readout_learning_rate(m, multiplier=10, evidence_source='guard')
    group = m.policy.optimizer.param_groups[2]
    if mutation == 'membership': group['params'].reverse()
    elif mutation == 'multiplier': group['lr_multiplier'] = 30
    elif mutation == 'epsilon': group['eps'] *= 2
    else: group['defense_roll_readout_role'] = 'other'
    with pytest.raises(ValueError):
        apply_defense_roll_readout_lr_multipliers(m.policy, m.policy.optimizer)


def test_invalid_migration_is_rejected_before_parameter_state_or_LR_changes(direct_model):
    m = direct_model
    before, adam = parameter_hashes(m), optimizer_state_hashes(m)
    for factor in (0, 1, 20, True, float('nan')):
        with pytest.raises(ValueError):
            migrate_defense_roll_readout_learning_rate(m, multiplier=factor, evidence_source='invalid')
    m.rollout_buffer.pos = 1
    with pytest.raises(ValueError):
        migrate_defense_roll_readout_learning_rate(m, multiplier=10, evidence_source='pending')
    m.rollout_buffer.pos = 0
    assert parameter_hashes(m) == before and optimizer_state_hashes(m) == adam
    migrate_defense_roll_readout_learning_rate(m, multiplier=10, evidence_source='valid')
    changed_adam = optimizer_state_hashes(m)
    with pytest.raises(ValueError):
        migrate_defense_roll_readout_learning_rate(m, multiplier=30, evidence_source='duplicate')
    assert parameter_hashes(m) == before and optimizer_state_hashes(m) == changed_adam


def test_constructor_requires_explicit_branch_semantic_groups_and_known_version(direct_model):
    options = direct_model.policy._get_constructor_parameters()
    for updates in (
        {'defense_roll_readout_lr_multiplier': 10},
        {'defense_roll_readout_optimizer_version': 'unknown', 'defense_roll_readout_lr_multiplier': 10},
        {'defense_roll_readout_optimizer_version': DEFENSE_ROLL_READOUT_LR_VERSION, 'defense_roll_readout_lr_multiplier': 20},
        {'defense_roll_readout_optimizer_version': DEFENSE_ROLL_READOUT_LR_VERSION, 'defense_roll_readout_lr_multiplier': 10, 'defense_roll_readout_version': None},
        {'defense_roll_readout_optimizer_version': DEFENSE_ROLL_READOUT_LR_VERSION, 'defense_roll_readout_lr_multiplier': 10, 'semantic_actor_first_optimizer_version': None},
    ):
        with pytest.raises(ValueError): FullTacticMaskablePolicy(**{**options, **updates})


@pytest.mark.parametrize('multiplier', [10., 30.])
def test_native_Adam_equal_gradient_moments_only_selected_parameter_step_is_scaled(multiplier):
    # Tiny independent scalar algebra, not an update to any policy/checkpoint.
    base = torch.nn.Parameter(torch.tensor(1., dtype=torch.float64))
    selected = torch.nn.Parameter(base.detach().clone())
    optimizer = torch.optim.Adam([{'params': [base], 'lr': 1e-4},
                                   {'params': [selected], 'lr': 1e-4*multiplier}], eps=1e-5)
    for p in (base, selected):
        optimizer.state[p] = dict(step=torch.tensor(88.), exp_avg=torch.full_like(p, 1e-4),
                                  exp_avg_sq=torch.full_like(p, 3e-7))
        p.grad = torch.full_like(p, 5e-4)
    optimizer.step()
    assert float((1-selected.detach())/(1-base.detach())) == pytest.approx(multiplier, abs=1e-9)
    for key in ('step', 'exp_avg', 'exp_avg_sq'):
        torch.testing.assert_close(optimizer.state[base][key], optimizer.state[selected][key], rtol=0, atol=0)
