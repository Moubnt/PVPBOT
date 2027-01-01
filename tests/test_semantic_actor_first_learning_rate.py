"""Explicit LR-only scope: synthetic models and no live control or PPO steps."""
from copy import deepcopy
import pickle

import numpy as np
import pytest
import torch

from pvpbot2.boundary_ppo import BoundaryMaskablePPO
from pvpbot2.checkpoint import capture_rng_state
from pvpbot2.full_tactic_policy import (
    FullTacticMaskablePolicy, HEAD_RANK1_VERSION, HEAD_OPTIMIZER_SCALE_VERSION,
    SEMANTIC_ACTOR_FIRST_LR_VERSION, SEMANTIC_ACTOR_FIRST_PARAMETERS,
    migrate_full_tactic_head_rank1, migrate_semantic_actor_first_learning_rate,
    apply_semantic_actor_first_lr_multiplier,
)
from pvpbot2.frozen_inference import frozen_rollout_policy
from pvpbot2.model_migration import optimizer_state_hashes, parameter_hashes
from test_full_tactic_head_input_scale import model, cases, outputs
from test_full_tactic_head_optimizer_scale import scaled_model
from test_full_tactic_head_rank1 import compensated_model


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)


@pytest.fixture
def rank1_model(compensated_model):
    migrate_full_tactic_head_rank1(compensated_model, evidence_source='synthetic semantic LR source')
    return compensated_model


def assert_groups(policy, base_lr):
    parameters = dict(policy.named_parameters())
    selected = [parameters[n] for n in SEMANTIC_ACTOR_FIRST_PARAMETERS]
    base = [p for n, p in parameters.items() if n not in SEMANTIC_ACTOR_FIRST_PARAMETERS]
    assert len(policy.optimizer.param_groups) == 2
    for group, wanted, role, multiplier in zip(policy.optimizer.param_groups, (base, selected),
            ('base', 'semantic_actor_first'), (1., .01)):
        assert len(group['params']) == len(wanted)
        assert all(a is b for a, b in zip(group['params'], wanted))
        assert group['semantic_actor_first_role'] == role
        assert group['lr_multiplier'] == multiplier
        assert group['lr'] == pytest.approx(base_lr * multiplier)
    assert policy.optimizer.param_groups[0]['eps'] == policy.optimizer.param_groups[1]['eps']
    assert all(p.requires_grad for p in parameters.values())


def test_migration_preserves_exact_forward_parameter_state_rng_and_save_load(rank1_model, tmp_path):
    m = rank1_model
    obs, masks, actions = cases(m)
    expected = outputs(m.policy, obs, masks, actions)
    parameters = dict(m.policy.named_parameters())
    before, adam = parameter_hashes(m), optimizer_state_hashes(m)
    optimizer = m.policy.optimizer
    original = deepcopy({k: v for k, v in optimizer.param_groups[0].items() if k != 'params'})
    states = {name: optimizer.state.get(p) for name, p in parameters.items()}
    state_values = {name: dict(state) for name, state in states.items() if state is not None}
    counters = (m.num_timesteps, m._n_updates, m._episode_num, m.boundary_policy_version)
    rng = capture_rng_state()
    report = migrate_semantic_actor_first_learning_rate(m, evidence_source='synthetic actor first LR audit')
    after_rng = capture_rng_state()
    assert report['schema'] == SEMANTIC_ACTOR_FIRST_LR_VERSION
    assert report['all_parameters_and_Adam_exact'] and report['forward_unchanged']
    assert not report['training_performed'] and not report['optimizer_trajectory_preserved']
    assert m.policy.optimizer is optimizer
    assert parameter_hashes(m) == before
    assert optimizer_state_hashes(m)['state'] == adam['state']
    assert counters == (m.num_timesteps, m._n_updates, m._episode_num, m.boundary_policy_version)
    assert rng['python'] == after_rng['python']
    assert pickle.dumps(rng['numpy']) == pickle.dumps(after_rng['numpy'])
    assert torch.equal(rng['torch_cpu'], after_rng['torch_cpu'])
    for name, p in m.policy.named_parameters():
        assert p is parameters[name]
        assert optimizer.state.get(p) is states[name]
        if states[name] is not None:
            assert all(optimizer.state[p][key] is value for key, value in state_values[name].items())
    assert_groups(m.policy, original['lr'])
    for group in optimizer.param_groups:
        for key, value in original.items():
            if key != 'lr': assert group[key] == value
    for current, old in zip(outputs(m.policy, obs, masks, actions), expected):
        torch.testing.assert_close(current, old, rtol=0, atol=0)
    assert m.policy.full_tactic_head_rank1_version == HEAD_RANK1_VERSION
    assert m.policy_kwargs['semantic_actor_first_optimizer_version'] == SEMANTIC_ACTOR_FIRST_LR_VERSION

    m.save(tmp_path/'slower_semantic')
    loaded = BoundaryMaskablePPO.load(tmp_path/'slower_semantic', device='cpu', env=None)
    assert loaded.semantic_actor_first_lr_migration == report
    assert parameter_hashes(loaded) == before
    assert optimizer_state_hashes(loaded) == optimizer_state_hashes(m)
    assert_groups(loaded.policy, original['lr'])
    loaded.policy.save(tmp_path/'standalone')
    standalone = FullTacticMaskablePolicy.load(tmp_path/'standalone', device='cpu')
    assert_groups(standalone, 0.)  # Native standalone inference uses a dummy LR.
    frozen, _ = frozen_rollout_policy(loaded, device='cpu')
    for policy in (loaded.policy, standalone, frozen):
        assert policy.semantic_actor_first_optimizer_version == SEMANTIC_ACTOR_FIRST_LR_VERSION
        for current, old in zip(outputs(policy, obs, masks, actions), expected):
            torch.testing.assert_close(current, old, rtol=0, atol=0)


def test_boundary_schedule_and_direct_helper_do_not_compound_multiplier(rank1_model):
    m = rank1_model
    migrate_semantic_actor_first_learning_rate(m, evidence_source='schedule fixture')
    class Logger:
        def record(self, *args, **kwargs): pass
    m._logger = Logger()
    m.lr_schedule = lambda progress: 3e-4 * progress
    for progress in (1., .37, 0., .9):
        m._current_progress_remaining = progress
        for _ in range(3):
            m._update_learning_rate(m.policy.optimizer)
            assert_groups(m.policy, 3e-4 * progress)
            m._update_learning_rate([m.policy.optimizer])
            assert_groups(m.policy, 3e-4 * progress)
            apply_semantic_actor_first_lr_multiplier(m.policy, m.policy.optimizer)
            assert_groups(m.policy, 3e-4 * progress)


def test_forward_and_all_unclipped_gradients_are_exact_and_first_layer_remains_reachable(rank1_model):
    m = rank1_model
    obs, masks, actions = cases(m)
    def gradients():
        value, lp, entropy = m.policy.evaluate_actions(obs, actions, action_masks=masks)
        objective = (lp * torch.tensor([0., 1., -.7, .2])).mean() + .5 * value.square().mean() - .02 * entropy.mean()
        return torch.autograd.grad(objective, tuple(m.policy.parameters()), allow_unused=True)
    before = gradients()
    migrate_semantic_actor_first_learning_rate(m, evidence_source='gradient path fixture')
    after = gradients()
    for (name, parameter), prior, current in zip(m.policy.named_parameters(), before, after):
        assert parameter.grad is None and parameter.requires_grad
        if prior is None:
            assert current is None
        else:
            torch.testing.assert_close(current, prior, rtol=0, atol=0)
            if name in SEMANTIC_ACTOR_FIRST_PARAMETERS:
                assert torch.isfinite(current).all() and torch.count_nonzero(current) > 0


def test_rejects_dirty_or_repeated_migrations_without_mutation(rank1_model, compensated_model):
    m = rank1_model
    before, adam = parameter_hashes(m), optimizer_state_hashes(m)
    for flag in ('_batch_ready', '_optimizer_tainted', '_architecture_migration_failed'):
        setattr(m, flag, True)
        with pytest.raises(ValueError): migrate_semantic_actor_first_learning_rate(m, evidence_source='dirty')
        setattr(m, flag, False)
    for field, value in (('pos', 1), ('full', True)):
        old = getattr(m.rollout_buffer, field)
        setattr(m.rollout_buffer, field, value)
        with pytest.raises(ValueError): migrate_semantic_actor_first_learning_rate(m, evidence_source='rollout')
        setattr(m.rollout_buffer, field, old)
    m.env = object()
    with pytest.raises(ValueError): migrate_semantic_actor_first_learning_rate(m, evidence_source='attached')
    m.env = None
    first = m.policy.mlp_extractor.semantic_policy[0].weight
    first.grad = torch.zeros_like(first)
    with pytest.raises(ValueError): migrate_semantic_actor_first_learning_rate(m, evidence_source='gradient')
    first.grad = None
    first.requires_grad_(False)
    with pytest.raises(ValueError): migrate_semantic_actor_first_learning_rate(m, evidence_source='frozen')
    first.requires_grad_(True)
    for evidence in ('', None):
        with pytest.raises(ValueError): migrate_semantic_actor_first_learning_rate(m, evidence_source=evidence)
    assert parameter_hashes(m) == before and optimizer_state_hashes(m) == adam
    migrate_semantic_actor_first_learning_rate(m, evidence_source='valid')
    after, adam_after = parameter_hashes(m), optimizer_state_hashes(m)
    with pytest.raises(ValueError): migrate_semantic_actor_first_learning_rate(m, evidence_source='repeat')
    assert parameter_hashes(m) == after and optimizer_state_hashes(m) == adam_after


def test_scale512_optimizer_and_unknown_constructor_versions_are_rejected(compensated_model):
    m = compensated_model
    before, adam = parameter_hashes(m), optimizer_state_hashes(m)
    with pytest.raises(ValueError): migrate_semantic_actor_first_learning_rate(m, evidence_source='scale512 rejected')
    assert parameter_hashes(m) == before and optimizer_state_hashes(m) == adam
    options = m.policy._get_constructor_parameters()
    for version in ('unknown', SEMANTIC_ACTOR_FIRST_LR_VERSION):
        options['semantic_actor_first_optimizer_version'] = version
        with pytest.raises(ValueError): FullTacticMaskablePolicy(**options)


@pytest.mark.parametrize('mutation', ['multiplier', 'epsilon', 'membership'])
def test_scheduler_rejects_altered_group_contract(rank1_model, mutation):
    m = rank1_model
    migrate_semantic_actor_first_learning_rate(m, evidence_source='contract guard')
    selected = m.policy.optimizer.param_groups[1]
    if mutation == 'multiplier': selected['lr_multiplier'] = .1
    elif mutation == 'epsilon': selected['eps'] *= 2
    else: selected['params'].reverse()
    with pytest.raises(ValueError): apply_semantic_actor_first_lr_multiplier(m.policy, m.policy.optimizer)


def test_native_adam_with_equal_moments_and_gradients_changes_only_step_scale():
    # Tiny independent algebra fixture, no PPO or checkpoint optimization.
    base = torch.nn.Parameter(torch.tensor(1., dtype=torch.float64))
    selected = torch.nn.Parameter(base.detach().clone())
    optimizer = torch.optim.Adam([{'params': [base], 'lr': 1e-4},
                                  {'params': [selected], 'lr': 1e-6}], eps=1e-5)
    for p in (base, selected):
        optimizer.state[p] = dict(step=torch.tensor(7.), exp_avg=torch.full_like(p, .125), exp_avg_sq=torch.full_like(p, .25))
        p.grad = torch.ones_like(p)
    optimizer.step()
    assert float((1 - selected.detach()) / (1 - base.detach())) == pytest.approx(.01, abs=1e-10)
    for key in ('step', 'exp_avg', 'exp_avg_sq'):
        torch.testing.assert_close(optimizer.state[base][key], optimizer.state[selected][key], rtol=0, atol=0)
