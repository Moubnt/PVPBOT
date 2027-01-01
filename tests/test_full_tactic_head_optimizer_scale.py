"""Adam coordinate compensation: synthetic-only tests, no real rollout/training."""
from copy import deepcopy
import pickle

import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO

from pvpbot2.boundary_ppo import BoundaryMaskablePPO
from pvpbot2.checkpoint import capture_rng_state
from pvpbot2.full_tactic_policy import (
    HEAD_OPTIMIZER_SCALE_VERSION, FullTacticMaskablePolicy,
    migrate_full_tactic_head_input_scale, migrate_full_tactic_head_optimizer_scale,
)
from pvpbot2.frozen_inference import frozen_rollout_policy
from pvpbot2.model_migration import optimizer_state_hashes, parameter_hashes
from test_full_tactic_head_input_scale import model, cases, outputs


HEAD_NAMES = ('action_net.weight', 'action_net.weight_extra')


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)


@pytest.fixture
def scaled_model(model, tmp_path):
    # Reuse the prior synthetic fixture, including its optimizer.step guard.
    # Boundary's scheduler is required for the new two-group contract.
    model.save(tmp_path/'native_fixture')
    result = BoundaryMaskablePPO.load(tmp_path/'native_fixture', device='cpu', env=None)
    migrate_full_tactic_head_input_scale(result, evidence_source='synthetic scale fixture')
    parameters = dict(result.policy.named_parameters())
    for name in HEAD_NAMES:
        p = parameters[name]
        # Model a head with already accumulated scaled-coordinate moments.
        # Optimizer compensation must preserve these, not reset them again.
        result.policy.optimizer.state[p] = dict(step=torch.tensor(11.),
            exp_avg=torch.full_like(p, .000125), exp_avg_sq=torch.full_like(p, .00025))
    return result


def assert_groups(policy, *, base_lr=None, base_eps=None):
    parameters = dict(policy.named_parameters())
    groups = policy.optimizer.param_groups
    assert len(groups) == 2
    expected = [[p for name, p in parameters.items() if name not in HEAD_NAMES],
                [parameters[name] for name in HEAD_NAMES]]
    for group, wanted in zip(groups, expected):
        assert len(group['params']) == len(wanted)
        assert all(a is b for a, b in zip(group['params'], wanted))
    assert groups[0]['lr_multiplier'] == 1.
    assert groups[1]['lr_multiplier'] == 512.
    assert groups[0]['head_coordinate_role'] == 'base'
    assert groups[1]['head_coordinate_role'] == 'scaled_head_weight'
    if base_lr is not None:
        assert groups[0]['lr'] == pytest.approx(base_lr)
        assert groups[1]['lr'] == pytest.approx(base_lr*512)
    if base_eps is not None:
        assert groups[0]['eps'] == base_eps
        assert groups[1]['eps'] == base_eps/512


def test_migration_preserves_parameters_moments_rng_and_serialization(scaled_model, tmp_path):
    model = scaled_model
    obs, masks, actions = cases(model)
    expected = outputs(model.policy, obs, masks, actions)
    old_parameters = dict(model.policy.named_parameters())
    hashes, adam = parameter_hashes(model), optimizer_state_hashes(model)
    optimizer = model.policy.optimizer
    old_group = deepcopy({k: v for k, v in optimizer.param_groups[0].items() if k != 'params'})
    counts = (model.num_timesteps, model._n_updates, model.boundary_policy_version)
    model.rollout_buffer.pos, model.rollout_buffer.full = 8, True
    model._last_obs = np.zeros((1, 8435), np.float32)
    rng = capture_rng_state()
    report = migrate_full_tactic_head_optimizer_scale(model, evidence_source='synthetic compensation fixture')
    after_rng = capture_rng_state()
    assert report['schema'] == HEAD_OPTIMIZER_SCALE_VERSION
    assert report['all_parameters_and_Adam_exact'] and report['forward_unchanged']
    assert not report['optimizer_trajectory_preserved'] and not report['training_performed']
    assert report['discarded_rollout'] == dict(pos=8, full=True, last_observation_present=True)
    assert model.rollout_buffer.pos == 0 and not model.rollout_buffer.full and model._last_obs is None
    assert model.policy.optimizer is optimizer
    assert parameter_hashes(model) == hashes
    assert optimizer_state_hashes(model)['state'] == adam['state']
    assert (model.num_timesteps, model._n_updates, model.boundary_policy_version) == counts
    assert rng['python'] == after_rng['python']
    assert pickle.dumps(rng['numpy']) == pickle.dumps(after_rng['numpy'])
    assert torch.equal(rng['torch_cpu'], after_rng['torch_cpu'])
    assert all(p is old_parameters[name] for name, p in model.policy.named_parameters())
    assert_groups(model.policy, base_lr=old_group['lr'], base_eps=old_group['eps'])
    for group in model.policy.optimizer.param_groups:
        for key, value in old_group.items():
            if key not in ('lr', 'eps', 'lr_multiplier'):
                assert group[key] == value
    assert model.policy_kwargs['full_tactic_head_optimizer_version'] == HEAD_OPTIMIZER_SCALE_VERSION
    assert model.policy.full_tactic_head_optimizer_version == HEAD_OPTIMIZER_SCALE_VERSION
    for new, old in zip(outputs(model.policy, obs, masks, actions), expected):
        torch.testing.assert_close(new, old, rtol=0, atol=0)

    model.save(tmp_path/'compensated')
    loaded = BoundaryMaskablePPO.load(tmp_path/'compensated', device='cpu', env=None)
    assert loaded.full_tactic_head_optimizer_scale_migration == report
    assert parameter_hashes(loaded) == hashes
    assert optimizer_state_hashes(loaded) == optimizer_state_hashes(model)
    assert_groups(loaded.policy, base_lr=old_group['lr'], base_eps=old_group['eps'])
    frozen, _ = frozen_rollout_policy(loaded, device='cpu')
    loaded.policy.save(tmp_path/'standalone_policy')
    standalone = FullTacticMaskablePolicy.load(tmp_path/'standalone_policy', device='cpu')
    assert_groups(standalone, base_eps=old_group['eps'])
    for policy in (loaded.policy, frozen, standalone):
        assert policy.full_tactic_head_optimizer_version == HEAD_OPTIMIZER_SCALE_VERSION
        for new, old in zip(outputs(policy, obs, masks, actions), expected):
            torch.testing.assert_close(new, old, rtol=0, atol=0)


def test_boundary_schedule_retains_multiplier_that_native_schedule_overwrites(scaled_model):
    model = scaled_model
    migrate_full_tactic_head_optimizer_scale(model, evidence_source='scheduler fixture')
    base_eps = model.policy.optimizer.param_groups[0]['eps']
    class Logger:
        def __init__(self): self.records = []
        def record(self, *args, **kwargs): self.records.append((args, kwargs))
    model._logger = Logger()
    model.lr_schedule = lambda progress: 3e-5*progress
    for progress in (1., .37, 0.):
        model._current_progress_remaining = progress
        # Demonstrate the exact upstream boundary that compensation must fix.
        MaskablePPO._update_learning_rate(model, model.policy.optimizer)
        assert all(group['lr'] == pytest.approx(3e-5*progress)
                   for group in model.policy.optimizer.param_groups)
        model._update_learning_rate(model.policy.optimizer)
        assert_groups(model.policy, base_lr=3e-5*progress, base_eps=base_eps)
        model._update_learning_rate([model.policy.optimizer])
        assert_groups(model.policy, base_lr=3e-5*progress, base_eps=base_eps)


def test_old_archives_remain_one_group_and_migration_rejects_invalid_boundaries(model, scaled_model, tmp_path):
    # Legacy native and scale-only archives still construct their original optimizer.
    assert len(model.policy.optimizer.param_groups) == 1
    assert model.policy.full_tactic_head_optimizer_version is None
    model.save(tmp_path/'old')
    old = BoundaryMaskablePPO.load(tmp_path/'old', device='cpu', env=None)
    assert old.policy.action_net.input_scale == 1.
    assert len(old.policy.optimizer.param_groups) == 1
    with pytest.raises(ValueError):
        migrate_full_tactic_head_optimizer_scale(old, evidence_source='must require scale512')
    scaled_model.save(tmp_path/'scale_only')
    native = MaskablePPO.load(tmp_path/'scale_only', device='cpu', env=None)
    assert len(native.policy.optimizer.param_groups) == 1
    assert native.policy.full_tactic_head_optimizer_version is None
    with pytest.raises(ValueError):
        migrate_full_tactic_head_optimizer_scale(native, evidence_source='native scheduler is insufficient')

    before, adam = parameter_hashes(scaled_model), optimizer_state_hashes(scaled_model)
    for evidence in ('', None):
        with pytest.raises(ValueError):
            migrate_full_tactic_head_optimizer_scale(scaled_model, evidence_source=evidence)
    for flag in ('_batch_ready', '_optimizer_tainted', '_architecture_migration_failed'):
        prior = getattr(scaled_model, flag, False)
        setattr(scaled_model, flag, True)
        with pytest.raises(ValueError):
            migrate_full_tactic_head_optimizer_scale(scaled_model, evidence_source='fixture')
        setattr(scaled_model, flag, prior)
    scaled_model.env = object()
    with pytest.raises(ValueError):
        migrate_full_tactic_head_optimizer_scale(scaled_model, evidence_source='attached environment')
    scaled_model.env = None
    parameter = next(scaled_model.policy.parameters())
    parameter.grad = torch.zeros_like(parameter)
    with pytest.raises(ValueError):
        migrate_full_tactic_head_optimizer_scale(scaled_model, evidence_source='pending gradient')
    parameter.grad = None
    for owner, key in ((scaled_model.policy.action_net, 'input_scale'),
                       (scaled_model.policy, 'full_tactic_head_input_scale')):
        setattr(owner, key, 1.)
        with pytest.raises(ValueError):
            migrate_full_tactic_head_optimizer_scale(scaled_model, evidence_source='inconsistent input scale')
        setattr(owner, key, 512.)
    scaled_model.policy_kwargs['full_tactic_head_input_scale'] = 1.
    with pytest.raises(ValueError):
        migrate_full_tactic_head_optimizer_scale(scaled_model, evidence_source='inconsistent saved scale')
    scaled_model.policy_kwargs['full_tactic_head_input_scale'] = 512.
    assert parameter_hashes(scaled_model) == before and optimizer_state_hashes(scaled_model) == adam
    migrate_full_tactic_head_optimizer_scale(scaled_model, evidence_source='fixture')
    before, adam = parameter_hashes(scaled_model), optimizer_state_hashes(scaled_model)
    with pytest.raises(ValueError):
        migrate_full_tactic_head_optimizer_scale(scaled_model, evidence_source='repeat')
    assert parameter_hashes(scaled_model) == before and optimizer_state_hashes(scaled_model) == adam


def test_constructor_rejects_unknown_coordinate_version_and_wrong_input_scale(model):
    options = model.policy._get_constructor_parameters()
    for scale, version in ((1., HEAD_OPTIMIZER_SCALE_VERSION), (512., 'unknown_coordinate_version')):
        options.update(full_tactic_head_input_scale=scale, full_tactic_head_optimizer_version=version)
        with pytest.raises(ValueError):
            FullTacticMaskablePolicy(**options)


def test_synthetic_adam_coordinate_updates_match_with_compensated_lr_epsilon_and_moments():
    """A tiny algebra fixture, not PPO or updates to any saved policy.

    Both coordinates receive the same chosen clipped effective gradients.
    This does not assume actual pre/post migration global clip histories match.
    """
    scale, lr, eps = 512., 3e-5, 1e-5
    w = torch.nn.Parameter(torch.tensor([.2, -.3, 1.], dtype=torch.float64))
    theta = torch.nn.Parameter(w.detach().clone()*scale)
    b = torch.nn.Parameter(torch.tensor([.7], dtype=torch.float64))
    b_new = torch.nn.Parameter(b.detach().clone())
    original = torch.optim.Adam([w, b], lr=lr, eps=eps)
    transformed = torch.optim.Adam([
        dict(params=[b_new], lr=lr, eps=eps, lr_multiplier=1.),
        dict(params=[theta], lr=lr*scale, eps=eps/scale, lr_multiplier=scale)])
    # Include existing moments, including epsilon-dominated coordinates.
    m = torch.tensor([1e-12, -.002, .01], dtype=torch.float64)
    v = torch.tensor([1e-24, .0003, .004], dtype=torch.float64)
    original.state[w] = dict(step=torch.tensor(9.), exp_avg=m.clone(), exp_avg_sq=v.clone())
    transformed.state[theta] = dict(step=torch.tensor(9.), exp_avg=m/scale, exp_avg_sq=v/(scale*scale))
    for index, clip in enumerate((.07, .3, 1., .01)):
        gradient = torch.tensor([1e-11, (-1.)**index*.02, .2-index*.07], dtype=torch.float64)*clip
        w.grad = gradient.clone()
        theta.grad = gradient/scale
        b.grad = torch.tensor([.03-index*.02], dtype=torch.float64)
        b_new.grad = b.grad.clone()
        original.step(); transformed.step()
        torch.testing.assert_close(theta/scale, w, rtol=0, atol=1e-15)
        torch.testing.assert_close(b_new, b, rtol=0, atol=0)
        torch.testing.assert_close(transformed.state[theta]['exp_avg']*scale,
                                   original.state[w]['exp_avg'], rtol=0, atol=0)
        torch.testing.assert_close(transformed.state[theta]['exp_avg_sq']*scale*scale,
                                   original.state[w]['exp_avg_sq'], rtol=0, atol=0)

    # Without compensation, even epsilon-negligible first-step effective motion
    # is smaller by512. This guards against a test that only checks zero updates.
    plain = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))
    slowed = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))
    opt_plain = torch.optim.Adam([plain], lr=lr, eps=1e-12)
    opt_slow = torch.optim.Adam([slowed], lr=lr, eps=1e-12)
    plain.grad = torch.ones_like(plain)
    slowed.grad = torch.ones_like(slowed)/scale
    opt_plain.step(); opt_slow.step()
    assert float((slowed/scale).abs()/plain.abs()) == pytest.approx(1/scale, rel=1e-8)
