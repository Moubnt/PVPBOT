"""Restore source training scope after tiny synthetic BC or an injected fault."""
from copy import deepcopy

import numpy as np
import pytest
import torch

from pvpbot2.checkpoint import load_checkpoint, save_checkpoint
from pvpbot2.full_tactic_policy import (
    HEAD_RANK1_VERSION, migrate_full_tactic_head_input_scale,
    migrate_full_tactic_head_optimizer_scale, migrate_full_tactic_head_rank1,
)
from pvpbot2.model_migration import optimizer_state_hashes, parameter_hashes
from pvpbot2.policy_training_scope import FRAME_TIMING_FEATURE_FREEZE, apply_saved_training_scope
from test_full_tactic_policy import source
from test_full_tactic_head_clock import clock_source
from test_full_tactic_demo_initialization import initializer
from test_tactic_only_residual import bc_fixture


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)


@pytest.fixture
def scoped_source(clock_source, tmp_path, request):
    model, initial_path, data, _, _, _ = bc_fixture(clock_source, tmp_path)
    if getattr(request, 'param', 'native') == 'rank1':
        model, _, _ = load_checkpoint(initial_path, env=None, device='cpu',
            model_class=initializer.BoundaryMaskablePPO, generators={'scenario': np.random.default_rng(0)})
        # The untrained clock fixture has an exactly zero semantic output;
        # supply a deterministic nonzero synthetic direction for SVD.
        with torch.no_grad():
            model.policy.mlp_extractor.semantic_policy[-1].weight.fill_(.125)
        migrate_full_tactic_head_input_scale(model, evidence_source='synthetic BC scope fixture')
        migrate_full_tactic_head_optimizer_scale(model, evidence_source='synthetic BC scope fixture')
        migrate_full_tactic_head_rank1(model, evidence_source='synthetic BC scope fixture')
    model.frozen_policy_parameter_names = FRAME_TIMING_FEATURE_FREEZE
    scope = apply_saved_training_scope(model)
    normalization = dict(kind='fixed_observable_scaling', stage='D_pvp',
                         action_dimensions=[9, 3, 15], schema=model.policy.full_tactic_schema)
    path = save_checkpoint(model, tmp_path/'scoped-source',
        manifest={'policy_version': model.boundary_policy_version, 'policy_training_scope': scope},
        fixed_normalization=normalization)
    return model, path, data


def flags(model):
    return {name: p.requires_grad for name, p in model.policy.named_parameters()}


def capture_source_load(monkeypatch, source_path):
    captured = {}
    original = initializer.load_checkpoint
    def load(path, *args, **kwargs):
        result = original(path, *args, **kwargs)
        if str(path) == str(source_path.resolve()):
            model = result[0]
            captured.update(model=model, flags=flags(model),
                scope=deepcopy(model.frozen_policy_parameter_names),
                parameters=parameter_hashes(model), adam=optimizer_state_hashes(model),
                lrs=[group['lr'] for group in model.policy.optimizer.param_groups])
        return result
    monkeypatch.setattr(initializer, 'load_checkpoint', load)
    return captured


def assert_source_scope_restored(model, expected_flags):
    assert flags(model) == expected_flags
    assert tuple(model.frozen_policy_parameter_names) == FRAME_TIMING_FEATURE_FREEZE
    assert all(not dict(model.policy.named_parameters())[name].requires_grad
               for name in FRAME_TIMING_FEATURE_FREEZE)
    assert all(parameter.grad is None for parameter in model.policy.parameters())


@pytest.mark.parametrize('scoped_source', ['native', 'rank1'], indirect=True)
def test_synthetic_tactic_BC_preserves_source_freeze_and_manifest_roundtrip(scoped_source, tmp_path, monkeypatch):
    source_model, path, data = scoped_source
    captured = capture_source_load(monkeypatch, path)
    source_files = initializer.files(path)
    before, adam = parameter_hashes(source_model), optimizer_state_hashes(source_model)
    expected_flags = flags(source_model)
    output = tmp_path/'scoped-fit'
    is_rank1 = getattr(source_model.policy, 'full_tactic_head_rank1_version', None) == HEAD_RANK1_VERSION
    result = initializer.initialize(path, data, output, epochs=1 if is_rank1 else 2, batch_size=8,
        learning_rate=.02, device='cpu', train_tactic_only_residual=True)
    fitted = captured['model']
    assert_source_scope_restored(fitted, expected_flags)
    assert [g['lr'] for g in fitted.policy.optimizer.param_groups] == captured['lrs']
    restored, metadata, _ = load_checkpoint(output, env=None, device='cpu',
        model_class=initializer.BoundaryMaskablePPO, generators={'scenario': np.random.default_rng(0)})
    assert_source_scope_restored(restored, expected_flags)
    assert parameter_hashes(restored) == parameter_hashes(fitted)
    assert optimizer_state_hashes(restored) == optimizer_state_hashes(fitted)
    if is_rank1:
        assert restored.policy.full_tactic_head_rank1_version == HEAD_RANK1_VERSION
        for name in ('weight', 'weight_extra'):
            actual, expected = getattr(restored.policy.action_net, name), getattr(source_model.policy.action_net, name)
            assert actual.dtype == torch.float64
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(restored.policy.action_net.rank1_axis,
                                   source_model.policy.action_net.rank1_axis, rtol=0, atol=0)
    assert initializer.files(path) == source_files
    after, new_adam = parameter_hashes(restored), optimizer_state_hashes(restored)
    trained = {name for name in expected_flags if name.startswith('tactic_only_residual.')}
    assert any(after[name] != before[name] for name in trained)
    assert all(after[name] == value for name, value in before.items() if name not in trained)
    assert all(new_adam['state'].get(name) == value
               for name, value in adam['state'].items() if name not in trained)
    assert new_adam['groups'] == adam['groups']
    assert (restored.num_timesteps, restored._n_updates, restored._episode_num) == (
        source_model.num_timesteps, source_model._n_updates, source_model._episode_num)
    report = metadata['manifest']['full_tactic_demonstration_initialization']
    assert report['training_parameters'] == [name for name in expected_flags if name in trained]
    assert report['source_frozen_parameter_scope_preserved'] and report['source_requires_grad_restored']
    scope = metadata['manifest']['policy_training_scope']
    assert scope['enabled'] and tuple(scope['frozen_policy_parameter_names']) == FRAME_TIMING_FEATURE_FREEZE
    assert not scope.get('source_scope_explicitly_removed')
    assert report['saved_policy_training_scope'] == scope
    assert restored.full_tactic_demonstration_initialization['saved_policy_training_scope'] == scope
    assert result['verification']['training_scope_and_requires_grad_roundtrip_exact']


@pytest.mark.parametrize('fault', ['initial_measure', 'optimizer_step', 'final_measure'])
def test_tactic_BC_fault_restores_flags_scope_lr_and_protected_state(scoped_source, tmp_path, monkeypatch, fault):
    _, path, data = scoped_source
    source_files = initializer.files(path)
    captured = capture_source_load(monkeypatch, path)
    calls = 0
    original_measure = initializer._measure
    def measure(*args, **kwargs):
        nonlocal calls
        calls += 1
        if (fault == 'initial_measure' and calls == 1) or (fault == 'final_measure' and calls == 2):
            raise RuntimeError('synthetic injected '+fault)
        return original_measure(*args, **kwargs)
    monkeypatch.setattr(initializer, '_measure', measure)
    if fault == 'optimizer_step':
        def step(*args, **kwargs):
            raise RuntimeError('synthetic injected optimizer_step')
        monkeypatch.setattr(torch.optim.Adam, 'step', step)
    output = tmp_path/'rejected-fit'
    with pytest.raises(RuntimeError, match='synthetic injected '+fault):
        initializer.initialize(path, data, output, epochs=1, batch_size=8,
            learning_rate=.02, device='cpu', train_tactic_only_residual=True)
    model = captured['model']
    assert_source_scope_restored(model, captured['flags'])
    assert model.frozen_policy_parameter_names == captured['scope']
    assert [group['lr'] for group in model.policy.optimizer.param_groups] == captured['lrs']
    after, adam = parameter_hashes(model), optimizer_state_hashes(model)
    for name, digest in captured['parameters'].items():
        if fault != 'final_measure' or not name.startswith('tactic_only_residual.'):
            assert after[name] == digest
    for name, state in captured['adam']['state'].items():
        if not name.startswith('tactic_only_residual.'):
            assert adam['state'][name] == state
    assert adam['groups'] == captured['adam']['groups']
    assert initializer.files(path) == source_files and not output.exists()
