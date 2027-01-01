"""Offline boundary timeline; never reads or controls a game."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gymnasium as gym
import numpy as np
import torch

from pvpbot2.boundary_ppo import BoundaryFrame, BoundaryMaskablePPO, BoundaryStep, DeferredBoundaryVecEnv, ExternalInterruption


class TimelineBackend:
    observation_space = gym.spaces.Box(-1000, 1000, shape=(3,), dtype=np.float32)
    action_space = gym.spaces.MultiDiscrete([2, 2, 2])

    def __init__(self, *, length=5, time_limit=False, interrupt_at=None, stale_begin=False):
        self.now = 100.
        self.length, self.time_limit, self.interrupt_at, self.stale_begin = length, time_limit, interrupt_at, stale_begin
        self.episode, self.tick, self.policy_version = 0, 0, 0
        self.active, self.updating = False, False
        self.events = []
        self.policy_samples = []

    def _frame(self):
        # Feature zero has a distinct terminal value, to test timeout bootstrap.
        obs = np.array([9. if self.tick == self.length else self.tick + 1., self.policy_version + 1., self.episode], dtype=np.float32)
        return BoundaryFrame(obs, f"{self.episode}:{self.tick}", f"episode_{self.episode}", self.now)

    def begin_next_episode(self, policy_version, *, seed=None):
        assert not self.active and not self.updating
        self.now += .05
        self.episode += 1
        self.tick = 0
        self.policy_version = policy_version
        self.active = True
        self.events.append({"event": "actual_begin", "at": self.now, "episode": self.episode, "policy_version": policy_version})
        frame = self._frame()
        return BoundaryFrame(frame.observation, frame.sample_id, frame.episode_id, self.now - 1) if self.stale_begin else frame

    def action_masks(self):
        assert self.active and not self.updating
        return np.array([True, False, True, False, True, self.tick == 0])

    def record_policy_sample(self, action, log_probability, value_estimate, mask, policy_version, sampled_at):
        assert self.active and not self.updating
        self.policy_samples.append({"action": np.asarray(action).tolist(), "log_probability": log_probability,
                                    "value_estimate": value_estimate, "mask": mask.tolist(),
                                    "policy_version": policy_version, "sampled_at": sampled_at,
                                    "episode": self.episode, "tick_before_step": self.tick})

    def step(self, action):
        assert self.active and not self.updating
        self.tick += 1
        self.now += .05
        if self.interrupt_at == self.tick:
            self.events.append({"event": "read_failed", "at": self.now, "episode": self.episode})
            raise ExternalInterruption("synthetic_read_failure")
        done = self.tick == self.length
        reward = (2. if self.time_limit else 10.) if done else 0.
        self.events.append({"event": "step", "at": self.now, "episode": self.episode, "tick": self.tick,
                            "reward": reward, "action": np.asarray(action).tolist()})
        if done:
            self.active = False
            self.events.append({"event": "both_stopped_boundary", "at": self.now, "episode": self.episode})
        return BoundaryStep(self._frame(), reward, terminated=done and not self.time_limit,
                            truncated=done and self.time_limit, boundary_closed=done,
                            info={"boundary_kind": "time_limit" if self.time_limit else "trial_complete"})

    def on_update_start(self):
        assert not self.active and not self.updating
        self.updating = True
        self.events.append({"event": "update_start", "at": self.now})

    def on_update_end(self, policy_version):
        assert not self.active and self.updating
        self.now += .3  # Logical simulation time; no sleep or real game activity.
        self.updating = False
        self.events.append({"event": "update_end", "at": self.now, "policy_version": policy_version})

    def stop(self, reason):
        self.active = self.updating = False
        self.events.append({"event": "stop", "at": self.now, "reason": reason})
        return {"paired_inputs_released": True, "synthetic_only": True}

    def close(self):
        pass


def run_timeline(output: Path):
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("GPU training was requested; wait for the CUDA runtime before running this experiment")
    output.mkdir(parents=True, exist_ok=False)
    backend = TimelineBackend()
    env = DeferredBoundaryVecEnv(backend, clock=lambda: backend.now)
    model = BoundaryMaskablePPO("MlpPolicy", env, n_steps=3, batch_size=4, n_epochs=2, seed=14,
                                device="cuda", interruption_dir=output / "interruptions")
    model.learn(6)  # Two actual five-step batches, ending at real boundaries.
    closed = [event for event in model.boundary_events if event["event"] == "collection_closed_at_boundary"]
    assert len(closed) == 2 and all(event["actual_steps"] == 5 and event["raw_reward_sum"] == 10 for event in closed)
    np.testing.assert_array_equal(model.rollout_buffer.rewards[:, 0], [0, 0, 0, 0, 10])
    masks = model.rollout_buffer.action_masks.reshape(5, 6)
    np.testing.assert_array_equal(masks[:, -1], [1, 0, 0, 0, 0])
    last_samples = backend.policy_samples[-5:]
    np.testing.assert_array_equal(model.rollout_buffer.actions.reshape(5, 3), [s["action"] for s in last_samples])
    np.testing.assert_array_equal(model.rollout_buffer.log_probs.reshape(5), [s["log_probability"] for s in last_samples])
    np.testing.assert_array_equal(model.rollout_buffer.values.reshape(5), [s["value_estimate"] for s in last_samples])
    np.testing.assert_array_equal(masks, [s["mask"] for s in last_samples])
    assert all(torch.isfinite(value).all() for value in model.policy.state_dict().values())
    begins = [event for event in backend.events if event["event"] == "actual_begin"]
    updates = [event for event in backend.events if event["event"] == "update_end"]
    assert begins[1]["at"] > updates[0]["at"] and begins[1]["policy_version"] == 1
    assert not backend.active and env.waiting_for_begin
    result = {"scope": "offline synthetic scheduling only; no live game proof", "passed": True,
              "device": str(model.device), "gpu": torch.cuda.get_device_name(0),
              "nominal_target_steps": 3, "actual_steps_per_batch": 5, "total_steps": model.num_timesteps,
              "late_damage_in_training": True, "all_masks_saved": True, "no_battle_during_updates": True,
              "policy_sample_hook_matches_buffer": True, "policy_samples": backend.policy_samples,
              "fresh_observation_after_update": True, "native_ppo_n_updates": model._n_updates,
              "optimizer_calls": len(updates),
              "backend_events": backend.events, "environment_events": env.events,
              "collector_events": model.boundary_events,
              "final_buffer_rewards": model.rollout_buffer.rewards[:, 0].tolist(),
              "final_buffer_returns": model.rollout_buffer.returns.reshape(-1).tolist(),
              "final_buffer_masks": masks.tolist()}
    (output / "timeline.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    env.close()
    return result


if __name__ == "__main__":
    path = Path("runs/boundary_ppo") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    result = run_timeline(path)
    print(json.dumps({"output": str(path.resolve()), "passed": result["passed"], "total_steps": result["total_steps"]}))
