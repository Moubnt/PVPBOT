"""Synthetic rank-one checks; only the independent tiny head takes an Adam step."""
from copy import deepcopy
import pickle

import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO

from pvpbot2.boundary_ppo import BoundaryMaskablePPO
from pvpbot2.checkpoint import capture_rng_state
from pvpbot2.full_tactic_policy import (
    HEAD_OPTIMIZER_SCALE_VERSION, HEAD_RANK1_VERSION, AppendTacticHead, FullTacticMaskablePolicy,
    migrate_full_tactic_head_optimizer_scale, migrate_full_tactic_head_rank1,
)
from pvpbot2.frozen_inference import frozen_rollout_policy
from pvpbot2.model_migration import optimizer_state_hashes, parameter_hashes
from test_full_tactic_head_input_scale import model, cases, outputs
from test_full_tactic_head_optimizer_scale import scaled_model, HEAD_NAMES


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch, request):
    torch.set_num_threads(1)
    # The independent tiny CUDA Adam test must use the real CUDA checks.
    parameters = getattr(getattr(request.node, 'callspec', None), 'params', {})
    if parameters.get('device') != 'cuda':
        monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)


@pytest.fixture
def compensated_model(scaled_model):
    migrate_full_tactic_head_optimizer_scale(scaled_model, evidence_source='rank1 synthetic source')
    return scaled_model


def principal_axis(model):
    matrix = model.policy.mlp_extractor.semantic_policy[-1].weight.detach().cpu().double()
    axis = torch.linalg.svd(matrix, full_matrices=False).U[:, 0]
    if axis[axis.abs().argmax()] < 0:
        axis = -axis
    return axis


def assert_rank1_configuration(policy, *, check_optimizer=True):
    assert policy.full_tactic_head_rank1_version == HEAD_RANK1_VERSION
    assert policy.full_tactic_head_input_scale == policy.action_net.input_scale == 1.
    assert policy.full_tactic_head_optimizer_version is None
    axis = policy.action_net.rank1_axis
    assert axis.dtype == torch.float64 and not axis.requires_grad
    assert dict(policy.action_net.named_buffers())['rank1_axis'] is axis
    assert float(axis.norm()) == pytest.approx(1., abs=1e-12)
    assert axis[axis.abs().argmax()] > 0
    assert policy.action_net.weight.dtype == policy.action_net.weight_extra.dtype == torch.float64
    assert policy.action_net.bias.dtype == policy.action_net.bias_extra.dtype == torch.float32
    if not check_optimizer:
        assert policy.optimizer is None
        return
    assert type(policy.optimizer) is torch.optim.Adam
    assert len(policy.optimizer.param_groups) == 1
    group = policy.optimizer.param_groups[0]
    assert 'lr_multiplier' not in group and 'head_coordinate_role' not in group
    assert len(group['params']) == len(list(policy.parameters()))
    assert all(a is b for a, b in zip(group['params'], policy.parameters()))


def test_rank1_migration_preserves_forward_other_parameters_state_and_rng(compensated_model):
    model = compensated_model
    obs, masks, actions = cases(model)
    expected_outputs = outputs(model.policy, obs, masks, actions)
    axis = principal_axis(model)
    old_parameters = dict(model.policy.named_parameters())
    old_weights = {name: old_parameters[name].detach().double().clone() for name in HEAD_NAMES}
    old_states = {name: model.policy.optimizer.state[p] for name, p in old_parameters.items()}
    old_state_tensors = {name: dict(state) for name, state in old_states.items()}
    old_hashes, old_adam = parameter_hashes(model), optimizer_state_hashes(model)
    old_optimizer = model.policy.optimizer
    old_base_group = {k: v for k, v in old_optimizer.param_groups[0].items() if k != 'params'}
    counters = (model.num_timesteps, model._n_updates, model._episode_num, model.boundary_policy_version)
    model.rollout_buffer.pos, model.rollout_buffer.full = 8, True
    model._last_obs = np.zeros((1, 8435), np.float32)
    rng = capture_rng_state()
    report = migrate_full_tactic_head_rank1(model, evidence_source='synthetic rank1 precision and state')
    new_rng = capture_rng_state()
    assert report['schema'] == HEAD_RANK1_VERSION
    assert not report['training_performed'] and not report['optimizer_trajectory_preserved']
    assert rng['python'] == new_rng['python']
    assert pickle.dumps(rng['numpy']) == pickle.dumps(new_rng['numpy'])
    assert torch.equal(rng['torch_cpu'], new_rng['torch_cpu'])
    assert counters == (model.num_timesteps, model._n_updates, model._episode_num, model.boundary_policy_version)
    assert_rank1_configuration(model.policy)
    torch.testing.assert_close(model.policy.action_net.rank1_axis, axis, rtol=0, atol=0)
    assert model.policy.optimizer is old_optimizer
    group = model.policy.optimizer.param_groups[0]
    for key, value in old_base_group.items():
        if key not in ('lr_multiplier', 'head_coordinate_role'):
            assert group[key] == value
    new_hashes, new_adam = parameter_hashes(model), optimizer_state_hashes(model)
    for name, p in model.policy.named_parameters():
        if name in HEAD_NAMES:
            assert p is not old_parameters[name]
            weight = old_weights[name]
            expected_weight = weight/512. + (1.-1./512.)*(weight @ axis[:, None])*axis[None, :]
            torch.testing.assert_close(p, expected_weight, rtol=1e-14, atol=1e-14)
            assert p not in model.policy.optimizer.state
            assert old_parameters[name] not in model.policy.optimizer.state
        else:
            assert p is old_parameters[name] and new_hashes[name] == old_hashes[name]
            assert model.policy.optimizer.state[p] is old_states[name]
            assert all(model.policy.optimizer.state[p][key] is tensor
                       for key, tensor in old_state_tensors[name].items())
            assert new_adam['state'][name] == old_adam['state'][name]
    assert model.rollout_buffer.pos == 0 and not model.rollout_buffer.full and model._last_obs is None
    assert model.policy_kwargs['full_tactic_head_rank1_version'] == HEAD_RANK1_VERSION
    torch.testing.assert_close(torch.tensor(model.policy_kwargs['full_tactic_head_rank1_axis'],
                                           dtype=torch.float64), axis, rtol=0, atol=0)
    # Native source head used float32 GEMM. The new float64 projection rounds
    # once on its output, so cross-coordinate output equality has a tolerance.
    actual_outputs = outputs(model.policy, obs, masks, actions)
    for index, (actual, expected) in enumerate(zip(actual_outputs, expected_outputs)):
        torch.testing.assert_close(actual, expected, rtol=2e-6 if index != 1 else 0.,
                                   atol=3e-5 if index != 1 else 0.)
    # Separately establish the linear algebra in double precision; this bound
    # does not include the old float32 GEMM's rounding error.
    latent = model.policy.mlp_extractor.forward_actor(obs).detach().double()
    reference = torch.cat([torch.nn.functional.linear(latent, old_weights[name]/512.,
        old_parameters['action_net.bias' if name == HEAD_NAMES[0] else 'action_net.bias_extra'].double())
        for name in HEAD_NAMES], dim=-1)
    torch.testing.assert_close(model.policy.action_net(latent), reference, rtol=2e-11, atol=2e-10)


def test_rank1_roundtrip_frozen_and_native_schedule(compensated_model, tmp_path):
    model = compensated_model
    migrate_full_tactic_head_rank1(model, evidence_source='synthetic serialization')
    obs, masks, actions = cases(model)
    expected = outputs(model.policy, obs, masks, actions)
    hashes, adam = parameter_hashes(model), optimizer_state_hashes(model)
    model.save(tmp_path/'rank1')
    loaded = BoundaryMaskablePPO.load(tmp_path/'rank1', device='cpu', env=None)
    assert parameter_hashes(loaded) == hashes and optimizer_state_hashes(loaded) == adam
    assert loaded.full_tactic_head_rank1_migration == model.full_tactic_head_rank1_migration
    frozen, _ = frozen_rollout_policy(loaded, device='cpu')
    loaded.policy.save(tmp_path/'rank1_policy')
    standalone = FullTacticMaskablePolicy.load(tmp_path/'rank1_policy', device='cpu')
    for policy in (loaded.policy, frozen, standalone):
        assert_rank1_configuration(policy, check_optimizer=policy is not frozen)
        torch.testing.assert_close(policy.action_net.rank1_axis, model.policy.action_net.rank1_axis, rtol=0, atol=0)
        for actual, wanted in zip(outputs(policy, obs, masks, actions), expected):
            torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
    class Logger:
        def record(self, *args, **kwargs): pass
    loaded._logger = Logger()
    loaded.lr_schedule = lambda progress: 3e-5*progress
    loaded._current_progress_remaining = .4
    loaded._update_learning_rate(loaded.policy.optimizer)
    assert loaded.policy.optimizer.param_groups[0]['lr'] == pytest.approx(1.2e-5)


def test_rank1_head_gradient_scales_only_principal_axis(compensated_model):
    scalar_head = deepcopy(compensated_model.policy.action_net).double()
    migrate_full_tactic_head_rank1(compensated_model, evidence_source='synthetic directional gradient')
    head = compensated_model.policy.action_net
    axis = head.rank1_axis
    orthogonal = torch.zeros_like(axis)
    orthogonal[axis.abs().argmin()] = 1.
    orthogonal -= (orthogonal @ axis)*axis
    orthogonal /= orthogonal.norm()
    latent = (3.*axis + 7.*orthogonal)[None, :]
    coefficient = torch.arange(1., 28., dtype=torch.float64)
    rank_grad = torch.cat(torch.autograd.grad((head(latent)*coefficient).sum(),
                         (head.weight, head.weight_extra)), dim=0)
    scalar_grad = torch.cat(torch.autograd.grad((scalar_head(latent)*coefficient).sum(),
                           (scalar_head.weight, scalar_head.weight_extra)), dim=0)
    raw_grad = coefficient[:, None]*latent
    torch.testing.assert_close(rank_grad @ axis, (raw_grad @ axis)/512., rtol=2e-10, atol=2e-12)
    torch.testing.assert_close(rank_grad @ axis, scalar_grad @ axis, rtol=2e-10, atol=2e-12)
    torch.testing.assert_close(rank_grad @ orthogonal, raw_grad @ orthogonal, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(rank_grad @ orthogonal, 512.*(scalar_grad @ orthogonal), rtol=1e-12, atol=1e-12)
    # The represented function and latent gradient are preserved independently
    # of the changed parameter gradient/Adam trajectory.
    probe_old, probe_new = latent.clone().requires_grad_(), latent.clone().requires_grad_()
    old_latent_grad = torch.autograd.grad((scalar_head(probe_old)*coefficient).sum(), probe_old)[0]
    new_latent_grad = torch.autograd.grad((head(probe_new)*coefficient).sum(), probe_new)[0]
    torch.testing.assert_close(new_latent_grad, old_latent_grad, rtol=2e-10, atol=2e-10)


def test_rank1_rejects_invalid_or_dirty_source_without_mutation(model, compensated_model, tmp_path):
    # Old archives and scale-only archives preserve their original defaults.
    assert model.policy.full_tactic_head_rank1_version is None
    assert model.policy.action_net.weight.dtype == torch.float32
    with pytest.raises(ValueError):
        migrate_full_tactic_head_rank1(model, evidence_source='wrong source')
    source = compensated_model
    source.save(tmp_path/'native_compensated')
    native = MaskablePPO.load(tmp_path/'native_compensated', device='cpu', env=None)
    with pytest.raises(ValueError):
        migrate_full_tactic_head_rank1(native, evidence_source='requires boundary')
    before, adam = parameter_hashes(source), optimizer_state_hashes(source)
    for evidence in ('', None):
        with pytest.raises(ValueError):
            migrate_full_tactic_head_rank1(source, evidence_source=evidence)
    for flag in ('_batch_ready', '_optimizer_tainted', '_architecture_migration_failed', '_observation_migration_failed'):
        prior = getattr(source, flag, False)
        setattr(source, flag, True)
        with pytest.raises(ValueError):
            migrate_full_tactic_head_rank1(source, evidence_source='dirty source')
        setattr(source, flag, prior)
    source.env = object()
    with pytest.raises(ValueError):
        migrate_full_tactic_head_rank1(source, evidence_source='attached source')
    source.env = None
    p = source.policy.action_net.weight
    p.grad = torch.zeros_like(p)
    with pytest.raises(ValueError):
        migrate_full_tactic_head_rank1(source, evidence_source='pending gradient')
    p.grad = None
    for key, invalid in (('lr', 3.), ('eps', 2.), ('lr_multiplier', 1.),
                         ('head_coordinate_role', 'base')):
        group = source.policy.optimizer.param_groups[1]
        prior = group[key]
        group[key] = invalid
        with pytest.raises(ValueError):
            migrate_full_tactic_head_rank1(source, evidence_source='mismatched source optimizer')
        group[key] = prior
    semantic_weight = source.policy.mlp_extractor.semantic_policy[-1].weight
    saved_semantic_weight = semantic_weight.detach().clone()
    for value in (0., float('nan')):
        with torch.no_grad():
            semantic_weight.fill_(value)
        with pytest.raises(ValueError):
            migrate_full_tactic_head_rank1(source, evidence_source='invalid semantic axis source')
    with torch.no_grad():
        semantic_weight.copy_(saved_semantic_weight)
    assert parameter_hashes(source) == before and optimizer_state_hashes(source) == adam
    migrate_full_tactic_head_rank1(source, evidence_source='valid source')
    before, adam = parameter_hashes(source), optimizer_state_hashes(source)
    with pytest.raises(ValueError):
        migrate_full_tactic_head_rank1(source, evidence_source='repeat')
    assert parameter_hashes(source) == before and optimizer_state_hashes(source) == adam


def test_rank1_requires_coordinate_compensation_and_keeps_old_archive_compatible(scaled_model, tmp_path):
    scaled_model.save(tmp_path/'scale_only')
    loaded = BoundaryMaskablePPO.load(tmp_path/'scale_only', device='cpu', env=None)
    assert loaded.policy.full_tactic_head_rank1_version is None
    assert loaded.policy.full_tactic_head_optimizer_version is None
    assert loaded.policy.action_net.input_scale == 512.
    assert loaded.policy.action_net.weight.dtype == torch.float32
    before, adam = parameter_hashes(loaded), optimizer_state_hashes(loaded)
    with pytest.raises(ValueError):
        migrate_full_tactic_head_rank1(loaded, evidence_source='needs coordinate compensation')
    assert parameter_hashes(loaded) == before and optimizer_state_hashes(loaded) == adam


def test_rank1_constructor_rejects_incomplete_invalid_or_incompatible_axis(model):
    base = model.policy._get_constructor_parameters()
    axis = principal_axis(model).tolist()
    invalid = [
        dict(full_tactic_head_rank1_version='unknown', full_tactic_head_rank1_axis=axis),
        dict(full_tactic_head_rank1_version=HEAD_RANK1_VERSION, full_tactic_head_rank1_axis=None),
        dict(full_tactic_head_rank1_version=None, full_tactic_head_rank1_axis=axis),
        dict(full_tactic_head_rank1_version=HEAD_RANK1_VERSION, full_tactic_head_rank1_axis=[0.]*len(axis)),
        dict(full_tactic_head_rank1_version=HEAD_RANK1_VERSION, full_tactic_head_rank1_axis=[float('nan')]*len(axis)),
        dict(full_tactic_head_rank1_version=HEAD_RANK1_VERSION, full_tactic_head_rank1_axis=axis[:-1]),
        dict(full_tactic_head_rank1_version=HEAD_RANK1_VERSION, full_tactic_head_rank1_axis=axis,
             full_tactic_head_input_scale=512.),
        dict(full_tactic_head_rank1_version=HEAD_RANK1_VERSION, full_tactic_head_rank1_axis=axis,
             full_tactic_head_optimizer_version=HEAD_OPTIMIZER_SCALE_VERSION),
    ]
    for override in invalid:
        with pytest.raises(ValueError):
            FullTacticMaskablePolicy(**{**base, **override})


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))])
def test_synthetic_rank1_head_native_adam_step_supports_mixed_dtypes(device):
    """One tiny independent head update; no policy fixture or real rollout."""
    head = AppendTacticHead(torch.nn.Linear(4, 16, device=device), rank1_version=HEAD_RANK1_VERSION,
                            rank1_axis=[.5, .5, .5, .5])
    optimizer = torch.optim.Adam(head.parameters(), lr=3e-5, eps=1e-5)
    assert len(optimizer.param_groups) == 1
    before = {name: parameter.detach().clone() for name, parameter in head.named_parameters()}
    samples = torch.tensor([[1., 2., -1., .5], [.3, -.7, 1., -2.]], dtype=torch.float32, device=device)
    output = head(samples)
    assert output.dtype == torch.float32 and torch.isfinite(output).all()
    (output.square().mean()).backward()
    for parameter in head.parameters():
        assert parameter.grad.dtype == parameter.dtype and torch.isfinite(parameter.grad).all()
    optimizer.step()
    for name, parameter in head.named_parameters():
        wanted_dtype = torch.float64 if name in ('weight', 'weight_extra') else torch.float32
        assert parameter.dtype == wanted_dtype and torch.isfinite(parameter).all()
        assert not torch.equal(parameter, before[name])
        state = optimizer.state[parameter]
        assert float(state['step']) == 1.
        for key in ('exp_avg', 'exp_avg_sq'):
            assert state[key].dtype == wanted_dtype and torch.isfinite(state[key]).all()
    assert torch.isfinite(head(samples)).all()
