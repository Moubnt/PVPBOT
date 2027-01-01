import json

import numpy as np
import pytest
import torch
from stable_baselines3.common.callbacks import BaseCallback

from pvpbot2.boundary_ppo import BoundaryMaskablePPO, DeferredBoundaryVecEnv, ExternalInterruption
from scripts.verify_boundary_timeline import TimelineBackend, run_timeline

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="User requested GPU for subsequent training")


class Continue(BaseCallback):
    def _on_step(self):
        return True


def make_model(backend, tmp_path, **kwargs):
    torch.set_num_threads(1)
    env = DeferredBoundaryVecEnv(backend, clock=lambda: backend.now)
    return BoundaryMaskablePPO("MlpPolicy", env, n_steps=3, batch_size=4, n_epochs=1,
                               seed=14, device="cuda", interruption_dir=tmp_path / "interruptions", **kwargs)


def test_delayed_tail_update_pause_fresh_observation_and_saved_masks(tmp_path):
    result = run_timeline(tmp_path / "timeline")
    assert result["passed"] and result["total_steps"] == 10
    updates = [e for e in result["collector_events"] if e["event"] == "native_optimizer_begin"]
    assert all(e["effective_batch_size"] == 3 for e in updates)  # 5 % 4 == 1 avoided.
    completed = [e for e in result["collector_events"] if e["event"] == "native_optimizer_end"]
    assert completed and all(e["native_optimizer_step_calls"] > 0 for e in completed)


def test_time_limit_bootstraps_real_terminal_observation(tmp_path):
    backend = TimelineBackend(length=5, time_limit=True)
    model = make_model(backend, tmp_path)
    _, callback = model._setup_learn(3, callback=Continue())
    model.policy.predict_values = lambda obs: obs[:, :1]
    assert model.collect_rollouts(model.env, callback, model.rollout_buffer, 3)
    np.testing.assert_allclose(model.rollout_buffer.rewards[-1, 0], 2 + .99 * 9, rtol=1e-6)
    assert model.last_rollout_audit["raw_reward_sum"] == 2
    assert model.env.waiting_for_begin and not backend.active
    model.env.close()


def test_short_episodes_share_frozen_policy_without_cross_episode_returns(tmp_path):
    backend = TimelineBackend(length=2)
    model = make_model(backend, tmp_path, gae_lambda=1.)
    _, callback = model._setup_learn(3, callback=Continue())
    assert model.collect_rollouts(model.env, callback, model.rollout_buffer, 3)
    assert model.rollout_buffer.buffer_size == 4 and model._n_updates == 0
    begins = [e for e in backend.events if e["event"] == "actual_begin"]
    assert [e["policy_version"] for e in begins] == [0, 0]
    np.testing.assert_allclose(model.rollout_buffer.returns[:, 0], [9.9, 10, 9.9, 10], rtol=1e-6)
    np.testing.assert_array_equal(model.rollout_buffer.episode_starts[:, 0], [1, 0, 1, 0])
    model.env.close()


def test_external_interruption_saves_prefix_without_fake_transition_or_optimizer(tmp_path):
    backend = TimelineBackend(length=6, interrupt_at=4)
    model = make_model(backend, tmp_path)
    model.learn(3)
    assert model.num_timesteps == 3 and model._n_updates == 0
    assert model.last_stop_reason == "synthetic_read_failure" and model._last_obs is None
    report = next((tmp_path / "interruptions").glob("*/interruption.json"))
    saved = json.loads(report.read_text(encoding="utf-8"))
    assert saved["trusted_transitions"] == 3 and saved["untrusted_transition_discarded"]
    prefix = np.load(report.with_name("trusted_prefix.npz"))
    assert len(prefix["reward"]) == 3 and prefix["reward"].sum() == 0
    assert not backend.active
    # Recovery uses fresh on-policy data from a new episode, never this prefix.
    backend.interrupt_at = None
    model.learn(3, reset_num_timesteps=False)
    assert model.num_timesteps == 9 and model._n_updates == 1 and backend.episode == 2
    assert model.last_rollout_audit["actual_steps"] == 6
    assert model.last_rollout_audit["native_optimizer_step_calls"] == 2
    assert not model.policy.optimizer._optimizer_step_post_hooks
    model.env.close()


def test_stale_first_observation_rejected_before_policy_step(tmp_path):
    backend = TimelineBackend(stale_begin=True)
    model = make_model(backend, tmp_path)
    model.learn(3)
    assert model.num_timesteps == 0 and model._n_updates == 0
    assert not any(event["event"] == "step" for event in backend.events)
    assert model.last_stop_reason == "first_observation_predates_begin"
    model.env.close()


def test_tail_bound_is_external_stop_and_does_not_forge_terminal(tmp_path):
    backend = TimelineBackend(length=20)
    model = make_model(backend, tmp_path, max_tail_steps=2)
    model.learn(3)
    assert model.num_timesteps == 5 and model._n_updates == 0
    assert model.last_stop_reason == "boundary_tail_limit_exceeded"
    assert not any(event["event"] == "both_stopped_boundary" for event in backend.events)
    model.env.close()


def test_callback_stop_saves_latest_reliable_transition_without_update(tmp_path):
    class StopAfterTwo(BaseCallback):
        def _on_step(self):
            return self.n_calls < 2

    backend = TimelineBackend(length=6)
    model = make_model(backend, tmp_path)
    model.learn(3, callback=StopAfterTwo())
    assert model.num_timesteps == 2 and model._n_updates == 0 and not backend.active
    report = next((tmp_path / "interruptions").glob("*/interruption.json"))
    saved = json.loads(report.read_text(encoding="utf-8"))
    assert saved["trusted_transitions"] == 2 and not saved["untrusted_transition_discarded"]
    assert model.last_stop_reason == "callback_requested_stop"
    model.env.close()


def test_inference_or_logging_delay_stops_before_sending_action(tmp_path):
    class DelayedLoggingBackend(TimelineBackend):
        def record_policy_sample(self, *args, **kwargs):
            super().record_policy_sample(*args, **kwargs)
            self.now += .11

    backend = DelayedLoggingBackend()
    model = make_model(backend, tmp_path)
    model.learn(3)
    assert model.num_timesteps == 0 and model.last_stop_reason == "stale_observation"
    diagnostic = next(e for e in model.env.events if e["event"] == "stale_observation_rejected")
    assert diagnostic["age_s"] > diagnostic["age_limit_s"]
    assert diagnostic["validation_at"] - diagnostic["source_at"] == diagnostic["age_s"]
    assert diagnostic["sample_id"] and diagnostic["frame_build_timing"] is None
    assert not any(event["event"] == "step" for event in backend.events)
    assert not backend.active
    model.env.close()


def test_partial_adam_failure_locks_sampling_until_checkpoint_restore(tmp_path, monkeypatch):
    backend = TimelineBackend()
    model = make_model(backend, tmp_path)
    original_step = model.policy.optimizer.step

    def fail_after_real_adam_update(*args, **kwargs):
        original_step(*args, **kwargs)
        raise RuntimeError("synthetic_failure_after_adam")

    monkeypatch.setattr(model.policy.optimizer, "step", fail_after_real_adam_update)
    with pytest.raises(RuntimeError, match="synthetic_failure_after_adam"):
        model.learn(3)
    assert model.policy.optimizer.state_dict()["state"]
    assert model._optimizer_tainted and model.boundary_policy_version == 0
    assert model.last_stop_reason == "optimizer_failure" and not backend.active
    with pytest.raises(RuntimeError, match="load a verified complete checkpoint"):
        model.learn(3)
    assert backend.episode == 1
    model.env.close()


@pytest.mark.parametrize("reason", ["Partner observation_external_interruption", "user_stop"])
def test_post_update_monitor_failure_keeps_complete_update_and_stops(tmp_path, monkeypatch, reason):
    backend = TimelineBackend()
    model = make_model(backend, tmp_path)
    original_end = backend.on_update_end

    def monitor_failure(version):
        raise ExternalInterruption(reason)

    monkeypatch.setattr(backend, "on_update_end", monitor_failure)
    model.learn(3)
    assert not backend.active and backend.episode == 1
    assert model.boundary_policy_version == 1 and model._n_updates == 1
    assert not model._optimizer_tainted
    assert model.last_rollout_audit["optimizer_completed"] is True
    assert model.last_rollout_audit["native_optimizer_step_calls"] > 0
    assert model.last_stop_reason == f"post_update_environment_interruption: {reason}"
    assert not model.policy.optimizer._optimizer_step_post_hooks
    assert len([e for e in model.boundary_events if e["event"] == "native_optimizer_end"]) == 1
    # An explicit later learn call starts a fresh episode, never replaying the
    # completed batch. Production still applies user-stop/recovery checks.
    monkeypatch.setattr(backend, "on_update_end", original_end)
    model.learn(3, reset_num_timesteps=False)
    assert model.boundary_policy_version == 2 and backend.episode == 2
    model.env.close()
