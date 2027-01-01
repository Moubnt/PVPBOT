import hashlib
import json
import random

import numpy as np
import pytest
import torch
from stable_baselines3.common.callbacks import BaseCallback

from pvpbot2.boundary_ppo import BoundaryMaskablePPO, DeferredBoundaryVecEnv
from pvpbot2.rollout_diagnostics import export_rollout_diagnostics, CompleteBatchDiagnosticCallback
from scripts.verify_boundary_timeline import TimelineBackend


class Continue(BaseCallback):
    def _on_step(self):
        return True


@pytest.fixture
def ready_model(tmp_path):
    torch.set_num_threads(1)
    backend = TimelineBackend(length=4)
    env = DeferredBoundaryVecEnv(backend, clock=lambda: backend.now)
    model = BoundaryMaskablePPO(
        "MlpPolicy", env, n_steps=3, batch_size=4, n_epochs=1, seed=14,
        device="cpu", interruption_dir=tmp_path / "interruptions",
    )
    _, callback = model._setup_learn(3, callback=Continue())
    assert model.collect_rollouts(model.env, callback, model.rollout_buffer, 3)
    yield model
    env.close()


def _metadata():
    return {"source_checkpoint": "candidate-002/model.zip", "source_config": "config-v3-sha256:abc"}


def _rng_state():
    return random.getstate(), np.random.get_state(), torch.get_rng_state().clone()


def _assert_rng_unchanged(before):
    python, numpy, torch_cpu = before
    assert random.getstate() == python
    current_numpy = np.random.get_state()
    assert current_numpy[0] == numpy[0] and current_numpy[2:] == numpy[2:]
    np.testing.assert_array_equal(current_numpy[1], numpy[1])
    assert torch.equal(torch.get_rng_state(), torch_cpu)


def test_exports_ready_boundary_arrays_manifest_and_preserves_state(ready_model, tmp_path):
    model = ready_model
    before_rng = _rng_state()
    before_flags = (model._batch_ready, model._optimizer_tainted, model.rollout_buffer.generator_ready)
    before_counters = (model.num_timesteps, model._n_updates, model._episode_num)
    before_optimizer = model.policy.optimizer.state_dict()
    output = export_rollout_diagnostics(model, tmp_path / "diagnostic", metadata=_metadata())
    _assert_rng_unchanged(before_rng)
    assert output == (tmp_path / "diagnostic").resolve()
    assert (model._batch_ready, model._optimizer_tainted, model.rollout_buffer.generator_ready) == before_flags
    assert (model.num_timesteps, model._n_updates, model._episode_num) == before_counters
    assert model.policy.optimizer.state_dict() == before_optimizer
    with np.load(output / "rollout.npz", allow_pickle=False) as saved:
        for saved_name, source_name in {
            "observations": "observations", "actions": "actions", "action_masks": "action_masks",
            "old_logprobs": "log_probs", "values": "values", "rewards": "rewards",
            "returns": "returns", "advantages": "advantages", "episode_starts": "episode_starts",
        }.items():
            source = getattr(model.rollout_buffer, source_name)
            assert saved[saved_name].dtype == source.dtype and saved[saved_name].shape == source.shape
            np.testing.assert_array_equal(saved[saved_name], source)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["policy_version"] == model.boundary_policy_version
    assert manifest["native_counters"] == {
        "num_timesteps": model.num_timesteps,
        "n_updates": model._n_updates,
        "episode_num": model._episode_num,
    }
    assert manifest["caller_metadata"] == _metadata()
    assert manifest["training_disposition"] == "diagnostic_only_complete_batch_not_a_replay_source"
    assert manifest["native_gae"] == "already_computed_before_export_no_bootstrap_recalculation"
    assert manifest["files"]["rollout.npz"] == hashlib.sha256((output / "rollout.npz").read_bytes()).hexdigest()


def test_refuses_active_updating_notready_notfull_and_tainted_states(ready_model, tmp_path):
    model = ready_model
    for mutation in ("active", "updating", "notready", "notfull", "tainted"):
        previous = (model.env.waiting_for_begin, model.env.updating, model._batch_ready,
                    model.rollout_buffer.full, model._optimizer_tainted)
        if mutation == "active":
            model.env.waiting_for_begin = False
        elif mutation == "updating":
            model.env.updating = True
        elif mutation == "notready":
            model._batch_ready = False
        elif mutation == "notfull":
            model.rollout_buffer.full = False
        else:
            model._optimizer_tainted = True
        try:
            with pytest.raises(RuntimeError):
                export_rollout_diagnostics(model, tmp_path / mutation, metadata=_metadata())
            assert not (tmp_path / mutation).exists()
        finally:
            (model.env.waiting_for_begin, model.env.updating, model._batch_ready,
             model.rollout_buffer.full, model._optimizer_tainted) = previous


def test_refuses_existing_destination_and_requires_source_identifiers(ready_model, tmp_path):
    destination = tmp_path / "diagnostic"
    export_rollout_diagnostics(ready_model, destination, metadata=_metadata())
    with pytest.raises(FileExistsError):
        export_rollout_diagnostics(ready_model, destination, metadata=_metadata())
    with pytest.raises(ValueError, match="source_checkpoint"):
        export_rollout_diagnostics(ready_model, tmp_path / "missing", metadata={"source_config": "x"})


def test_native_callback_exports_before_update_without_changing_training(tmp_path):
    from contextlib import contextmanager
    torch.set_num_threads(1)
    results = []
    for enabled in (False, True):
        backend = TimelineBackend(length=4)
        env = DeferredBoundaryVecEnv(backend, clock=lambda: backend.now)
        model = BoundaryMaskablePPO("MlpPolicy", env, n_steps=3, batch_size=4,
            n_epochs=1, seed=14, device="cpu", interruption_dir=tmp_path/str(enabled))
        entered = []

        @contextmanager
        def pump():
            assert env.waiting_for_begin and not env.updating and model._batch_ready
            assert model.last_rollout_audit["optimizer_completed"] is False
            entered.append(model.boundary_policy_version)
            yield

        for batch in range(3):
            callback = CompleteBatchDiagnosticCallback(tmp_path/f'callback_{batch}', metadata=_metadata(), paused_pump=pump) if enabled else Continue()
            model.learn(3, reset_num_timesteps=False, callback=callback)
            if enabled:
                assert len(entered) == batch + 1 and callback.exported == (tmp_path/f'callback_{batch}').resolve()
                assert json.loads((callback.exported/'manifest.json').read_text())['policy_version'] == model.boundary_policy_version-1
        results.append({name: value.detach().clone() for name, value in model.policy.state_dict().items()})
        assert model.last_rollout_audit['optimizer_completed']
        env.close()
    for name in results[0]:
        torch.testing.assert_close(results[0][name], results[1][name], rtol=0, atol=0)
