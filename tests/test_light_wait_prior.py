"""CPU-only real-checkpoint verification; never calls learn/reset or live I/O."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch

from pvpbot2.boundary_ppo import BoundaryMaskablePPO
from pvpbot2.checkpoint import capture_rng_state, load_checkpoint, save_checkpoint
from pvpbot2.light_wait_prior import (NONE_INDEX, WAIT_INDEX,
    migrate_explicit_light_wait)
from pvpbot2.model_migration import parameter_hashes


SOURCE = Path("runs/live/symmetric_light_wait_gpu_001/candidates/0003_interrupted_0002")


def rng_fingerprint():
    value = capture_rng_state(); digest = hashlib.sha256()
    digest.update(repr(value["python"]).encode())
    numpy_state = value["numpy"]
    digest.update(repr((numpy_state[0], numpy_state[2:])).encode()); digest.update(numpy_state[1].tobytes())
    digest.update(value["torch_cpu"].numpy().tobytes())
    digest.update(repr(value["generators"]).encode())
    return digest.hexdigest()


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    torch.set_num_threads(1)


def loaded():
    assert SOURCE.is_dir(), "required trusted v146 fixture is missing"
    return load_checkpoint(SOURCE, env=None, model_class=BoundaryMaskablePPO,
                           device="cpu", restore_rng=False)


def distributions(model, obs, mask):
    model.policy.set_training_mode(False)
    with torch.no_grad():
        return [part.probs.clone() for part in
                model.policy.get_distribution(torch.as_tensor(obs), action_masks=mask).distributions]


def test_real_interrupted_checkpoint_is_clean_and_migration_round_trips(tmp_path):
    model, metadata, extra = loaded()
    assert not model._optimizer_tainted and not model._batch_ready
    assert model.rollout_buffer.pos == 0 and not model.rollout_buffer.full and model._last_obs is None
    assert extra["optimizer_tainted"] is False and metadata["normalization"]["config"]["schema"]["flat_shape"] == [7930]
    before_params = parameter_hashes(model)
    before_rng = rng_fingerprint()
    counters = (model.num_timesteps, model._n_updates, model._episode_num, model.boundary_policy_version)
    optimizer = model.policy.optimizer
    weight, bias = model.policy.action_net.weight, model.policy.action_net.bias
    before_weight, before_bias = weight.detach().clone(), bias.detach().clone()
    before_states = {parameter: {name: value.detach().clone() for name, value in state.items()}
                     for parameter, state in optimizer.state.items()}
    obs = np.stack((np.zeros(7930, np.float32), np.linspace(-.2, .2, 7930, dtype=np.float32)))
    masked = np.zeros((2, 16), bool); masked[:, [0, 9, 12, 14]] = True
    old_masked = distributions(model, obs, masked)

    manifest = migrate_explicit_light_wait(model, wait_to_none_odds=.25,
        evidence_source="runs/analysis/symmetric_combat_001/light_wait_first_update_review/REPORT.md")
    for actual, expected in zip(distributions(model, obs, masked), old_masked):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    opened = masked.copy(); opened[:, WAIT_INDEX] = True
    probs = distributions(model, obs, opened)[2]
    torch.testing.assert_close(probs[:, 3] / probs[:, 0], torch.full((2,), .25), rtol=2e-6, atol=1e-7)
    torch.testing.assert_close(weight[WAIT_INDEX], weight[NONE_INDEX], rtol=0, atol=0)
    torch.testing.assert_close(bias[WAIT_INDEX], bias[NONE_INDEX] + np.log(.25), rtol=2e-6, atol=1e-7)
    assert model.policy.optimizer is optimizer
    assert (model.num_timesteps, model._n_updates, model._episode_num, model.boundary_policy_version) == counters
    assert rng_fingerprint() == before_rng
    after_params = parameter_hashes(model)
    assert {name for name in before_params if before_params[name] != after_params[name]} == {"action_net.weight", "action_net.bias"}
    torch.testing.assert_close(weight[NONE_INDEX], before_weight[NONE_INDEX], rtol=0, atol=0)
    torch.testing.assert_close(weight[:WAIT_INDEX], before_weight[:WAIT_INDEX], rtol=0, atol=0)
    torch.testing.assert_close(bias[NONE_INDEX], before_bias[NONE_INDEX], rtol=0, atol=0)
    for parameter, old_state in before_states.items():
        state = optimizer.state[parameter]
        for name, old in old_state.items():
            if (parameter is weight or parameter is bias) and name in ("exp_avg", "exp_avg_sq"):
                assert torch.count_nonzero(state[name][WAIT_INDEX]) == 0
                torch.testing.assert_close(state[name][:WAIT_INDEX], old[:WAIT_INDEX], rtol=0, atol=0)
            else:
                torch.testing.assert_close(state[name], old, rtol=0, atol=0)
    assert manifest is model.light_wait_prior_manifest
    assert manifest["none_bias_shift"] == 0 and not manifest["none_bias_changed"]
    assert model.light_wait_action_contract["mode"] == "explicit" and model.light_wait_action_contract["slot"] == 3
    with pytest.raises(ValueError, match="already recorded"):
        migrate_explicit_light_wait(model, evidence_source="repeat")

    target = save_checkpoint(model, tmp_path / "candidate", manifest={"light_wait_prior": manifest},
        fixed_normalization=metadata["normalization"]["config"])
    restored, saved, _ = load_checkpoint(target, env=None, model_class=BoundaryMaskablePPO,
                                         device="cpu", restore_rng=False)
    assert restored.light_wait_action_contract == model.light_wait_action_contract
    assert restored.light_wait_prior_manifest == manifest
    assert saved["manifest"]["light_wait_prior"] == manifest
    torch.testing.assert_close(restored.policy.action_net.weight, weight, rtol=0, atol=0)
    torch.testing.assert_close(restored.policy.action_net.bias, bias, rtol=0, atol=0)
    restored_state = restored.policy.optimizer.state
    for name, parameter in restored.policy.named_parameters():
        original = dict(model.policy.named_parameters())[name]
        for key, value in optimizer.state[original].items():
            torch.testing.assert_close(restored_state[parameter][key], value, rtol=0, atol=0)


@pytest.mark.parametrize("odds", [0, -1, float("nan"), float("inf"), True])
def test_invalid_odds_rejected_without_mutation(odds):
    model, _, _ = loaded(); before = parameter_hashes(model); rng = rng_fingerprint()
    with pytest.raises(ValueError, match="wait_to_none_odds"):
        migrate_explicit_light_wait(model, wait_to_none_odds=odds, evidence_source="fixture")
    assert parameter_hashes(model) == before and rng_fingerprint() == rng


def test_pending_batch_is_rejected_without_relaxing_guard():
    model, _, _ = loaded(); model._batch_ready = True; before = parameter_hashes(model)
    with pytest.raises(ValueError, match="pending batch"):
        migrate_explicit_light_wait(model, evidence_source="fixture")
    assert parameter_hashes(model) == before


def test_nonzero_none_shift_preserves_none_weight_and_adam_but_changes_declared_bias_and_round_trips(tmp_path):
    model, metadata, _ = loaded(); optimizer = model.policy.optimizer
    weight, bias = model.policy.action_net.weight, model.policy.action_net.bias
    before_weight, before_bias = weight.detach().clone(), bias.detach().clone()
    before_none_state = {key: value.detach().clone() for key, value in optimizer.state[bias].items()}
    before_other = {name: parameter.detach().clone() for name, parameter in model.policy.named_parameters()
                    if name not in ("action_net.weight", "action_net.bias")}
    rng = rng_fingerprint(); counters = (model.num_timesteps, model._n_updates, model.boundary_policy_version)
    manifest = migrate_explicit_light_wait(model, wait_to_none_odds=.05, none_bias_shift=1.125,
        evidence_source="trusted-prefix offline calibration fixture")
    torch.testing.assert_close(weight[NONE_INDEX], before_weight[NONE_INDEX], rtol=0, atol=0)
    torch.testing.assert_close(bias[NONE_INDEX], before_bias[NONE_INDEX] + 1.125, rtol=2e-6, atol=1e-7)
    torch.testing.assert_close(weight[WAIT_INDEX], weight[NONE_INDEX], rtol=0, atol=0)
    torch.testing.assert_close(bias[WAIT_INDEX], bias[NONE_INDEX] + np.log(.05), rtol=2e-6, atol=1e-7)
    keep = torch.ones(16, dtype=torch.bool); keep[[NONE_INDEX, WAIT_INDEX]] = False
    torch.testing.assert_close(bias[keep], before_bias[keep], rtol=0, atol=0)
    for name, parameter in model.policy.named_parameters():
        if name in before_other:
            torch.testing.assert_close(parameter, before_other[name], rtol=0, atol=0)
    for key, old in before_none_state.items():
        # Bias Adam is one tensor: the None row, shared step and every non-Wait
        # row stay byte-identical even though the None parameter value changed.
        if key in ("exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(optimizer.state[bias][key][:WAIT_INDEX], old[:WAIT_INDEX], rtol=0, atol=0)
            assert torch.count_nonzero(optimizer.state[bias][key][WAIT_INDEX]) == 0
        else:
            torch.testing.assert_close(optimizer.state[bias][key], old, rtol=0, atol=0)
    assert rng_fingerprint() == rng
    assert (model.num_timesteps, model._n_updates, model.boundary_policy_version) == counters
    assert manifest["none_bias_shift"] == 1.125 and manifest["none_bias_changed"]
    obs = np.zeros((1, 7930), np.float32); mask = np.zeros((1, 16), bool); mask[:, [0, 9, 12, 15]] = True
    probs = distributions(model, obs, mask)[2]
    torch.testing.assert_close(probs[:, 3] / probs[:, 0], torch.tensor([.05]), rtol=2e-6, atol=1e-7)
    target = save_checkpoint(model, tmp_path / "shifted", manifest={"light_wait_prior": manifest},
        fixed_normalization=metadata["normalization"]["config"])
    restored, saved, _ = load_checkpoint(target, env=None, model_class=BoundaryMaskablePPO,
                                         device="cpu", restore_rng=False)
    torch.testing.assert_close(restored.policy.action_net.weight, weight, rtol=0, atol=0)
    torch.testing.assert_close(restored.policy.action_net.bias, bias, rtol=0, atol=0)
    restored_state = restored.policy.optimizer.state
    restored_parameters = dict(restored.policy.named_parameters())
    for name, parameter in model.policy.named_parameters():
        for key, value in optimizer.state[parameter].items():
            torch.testing.assert_close(restored_state[restored_parameters[name]][key], value,
                                       rtol=0, atol=0)
    assert restored.light_wait_prior_manifest == manifest
    assert saved["manifest"]["light_wait_prior"]["none_bias_shift"] == 1.125


@pytest.mark.parametrize("shift", [float("nan"), float("inf"), -float("inf"), True, "1.0"])
def test_invalid_none_shift_rejected_without_mutation(shift):
    model, _, _ = loaded(); before = parameter_hashes(model); rng = rng_fingerprint()
    with pytest.raises(ValueError, match="none_bias_shift"):
        migrate_explicit_light_wait(model, none_bias_shift=shift, evidence_source="fixture")
    assert parameter_hashes(model) == before and rng_fingerprint() == rng
