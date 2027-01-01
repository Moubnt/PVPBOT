"""Frozen CPU behavior batches with native GPU PPO; synthetic backend only."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from stable_baselines3.common.callbacks import BaseCallback

from pvpbot2.boundary_ppo import BoundaryMaskablePPO, DeferredBoundaryVecEnv
from pvpbot2.checkpoint import capture_rng_state, load_checkpoint, save_checkpoint
from pvpbot2.frozen_inference import frozen_rollout_policy
from pvpbot2.model_migration import parameter_hashes, optimizer_state_hashes
from scripts.train_live import parser
from scripts.verify_boundary_timeline import TimelineBackend


class Continue(BaseCallback):
    def _on_step(self):
        return True


def make_model(tmp_path, backend):
    torch.set_num_threads(1)
    env = DeferredBoundaryVecEnv(backend, clock=lambda: backend.now)
    return BoundaryMaskablePPO("MlpPolicy", env, device="cuda", seed=14,
        n_steps=3, batch_size=4, n_epochs=1, rollout_inference_device="cpu",
        interruption_dir=tmp_path / "interruptions")


def test_default_and_invalid_device_do_not_silently_switch():
    assert parser().parse_args([]).rollout_inference_device == "model"
    model = SimpleNamespace(policy=object(), device="cuda")
    assert frozen_rollout_policy(model) == (model.policy, "cuda")
    with pytest.raises(ValueError, match="model or cpu"):
        frozen_rollout_policy(model, device="auto")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Native training test requires GPU")
def test_cpu_behavior_probabilities_timeout_bootstrap_and_next_batch_sync(tmp_path, monkeypatch):
    backend = TimelineBackend(time_limit=True)
    model = make_model(tmp_path, backend)
    _, callback = model._setup_learn(3, callback=Continue())
    snapshots = []

    def capture(model, **kwargs):
        assert model.env.waiting_for_begin and not backend.active and not model.env.updating
        rng = capture_rng_state()
        policy, device = frozen_rollout_policy(model, **kwargs)
        after = capture_rng_state()
        assert torch.equal(rng["torch_cpu"], after["torch_cpu"])
        assert all(torch.equal(a,b) for a,b in zip(rng["torch_cuda"], after["torch_cuda"]))
        snapshots.append(policy)
        return policy, device

    monkeypatch.setattr("pvpbot2.frozen_inference.frozen_rollout_policy", capture)
    original, optimizer = parameter_hashes(model), optimizer_state_hashes(model)
    assert model.collect_rollouts(model.env, callback, model.rollout_buffer, 3)
    snapshot = snapshots[0]
    assert snapshot.optimizer is None and all(p.device.type == "cpu" for p in snapshot.parameters())
    assert parameter_hashes(model) == original and optimizer_state_hashes(model) == optimizer
    buffer = model.rollout_buffer
    x = torch.as_tensor(buffer.observations[:, 0])
    actions = torch.as_tensor(buffer.actions[:, 0])
    masks = buffer.action_masks[:, 0]
    with torch.no_grad():
        cpu_values, cpu_logs, _ = snapshot.evaluate_actions(x, actions, action_masks=masks)
        gpu_values, gpu_logs, _ = model.policy.evaluate_actions(x.cuda(), actions.cuda(), action_masks=masks)
        terminal_value = snapshot.predict_values(torch.as_tensor(backend._frame().observation[None]))[0].item()
    np.testing.assert_allclose(buffer.log_probs[:, 0], cpu_logs.numpy(), atol=1e-6)
    np.testing.assert_allclose(buffer.values[:, 0], cpu_values.numpy().reshape(-1), atol=1e-6)
    torch.testing.assert_close(gpu_logs.cpu(), cpu_logs, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(gpu_values.cpu(), cpu_values, atol=1e-6, rtol=1e-5)
    assert float(torch.exp(gpu_logs.cpu()-cpu_logs).sub(1).abs().max()) < 2e-6
    assert buffer.rewards[-1, 0] == pytest.approx(2 + model.gamma*terminal_value, abs=1e-6)
    np.testing.assert_array_equal(buffer.actions[:, 0], [s["action"] for s in backend.policy_samples])
    np.testing.assert_array_equal(buffer.action_masks[:, 0], [s["mask"] for s in backend.policy_samples])
    np.testing.assert_array_equal(buffer.log_probs[:, 0], [s["log_probability"] for s in backend.policy_samples])
    old_copy = parameter_hashes(SimpleNamespace(policy=snapshot))
    model.train()  # Unmodified native GPU PPO/GAE/Adam on the just-collected batch.
    assert model._n_updates == 1 and model.boundary_policy_version == 1
    assert parameter_hashes(model) != original and optimizer_state_hashes(model) != optimizer
    assert all(p.device.type == "cuda" for p in model.policy.parameters())
    assert all(state["exp_avg"].device.type == "cuda" for state in model.policy.optimizer.state.values())
    assert parameter_hashes(SimpleNamespace(policy=snapshot)) == old_copy
    assert model.collect_rollouts(model.env, callback, model.rollout_buffer, 3)
    assert len(snapshots) == 2 and snapshots[1] is not snapshot
    assert parameter_hashes(SimpleNamespace(policy=snapshots[1])) == parameter_hashes(model)
    assert model.last_rollout_audit["rollout_inference"]["policy_version"] == 1
    model.env.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Checkpoint source policy is on GPU")
def test_full_checkpoint_restores_cpu_sampling_rng(tmp_path):
    model = make_model(tmp_path, TimelineBackend())
    checkpoint = save_checkpoint(model, tmp_path / "checkpoint", manifest={"synthetic_only": True})
    x = torch.tensor([[1., 1., 1.]])
    masks = np.ones((1, 6), dtype=bool)
    policy, _ = frozen_rollout_policy(model, device="cpu")
    with torch.no_grad():
        expected = [policy(x, action_masks=masks)[0].clone() for _ in range(24)]
    expected_rng = torch.get_rng_state().clone()
    loaded, _, _ = load_checkpoint(checkpoint, env=None, model_class=BoundaryMaskablePPO, device="cuda")
    assert loaded.rollout_inference_device == "cpu"
    restored, _ = frozen_rollout_policy(loaded, device="cpu")
    with torch.no_grad():
        actual = [restored(x, action_masks=masks)[0] for _ in range(24)]
    assert all(torch.equal(a,b) for a,b in zip(expected,actual))
    assert torch.equal(expected_rng, torch.get_rng_state())
    assert all(p.device.type == "cuda" for p in loaded.policy.parameters())
    model.env.close()
