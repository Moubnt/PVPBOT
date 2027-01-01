import numpy as np
import gymnasium as gym
import torch
from stable_baselines3.common.callbacks import BaseCallback

from pvpbot2.boundary_ppo import (BoundaryFrame, BoundaryMaskablePPO, BoundaryStep,
                                  DeferredBoundaryVecEnv)


class Continue(BaseCallback):
    def _on_step(self):
        return True


class MaintenanceNoneBackend:
    observation_space = gym.spaces.Box(-10., 10., shape=(2,), dtype=np.float32)
    action_space = gym.spaces.MultiDiscrete([2, 2, 2])

    def __init__(self):
        self.now, self.tick, self.active, self.updating = 0., 0, False, False
        self.policy_samples, self.proofs, self.executions = [], [], []

    def begin_next_episode(self, policy_version, *, seed=None):
        self.now += .05
        self.active = True
        return self._frame()

    def _frame(self):
        return BoundaryFrame(np.array([self.tick, 0.], dtype=np.float32), f"e:{self.tick}", "e", self.now)

    def action_masks(self):
        return np.array([True, False, True, False, True, False])

    def prepare_forced_none_sampling(self, mask, *, decision_committed_at):
        assert np.array_equal(mask, self.action_masks())
        return dict(source_sample_id=f"e:{self.tick}", decision_committed_at=decision_committed_at,
                    mask=tuple(bool(value) for value in mask))

    def verify_forced_none_sampling(self, token, *, action, log_probability, mask, inference_completed_at):
        assert tuple(int(value) for value in action) == (0, 0, 0)
        assert abs(log_probability) <= 1e-6
        assert tuple(bool(value) for value in mask) == token["mask"]
        assert inference_completed_at >= token["decision_committed_at"]
        self.proofs.append(dict(token, inference_completed_at=inference_completed_at))

    def emit_forced_none_sampling(self, token, *, inference_completed_at):
        self.proofs[-1]["emitted"] = inference_completed_at

    def record_policy_sample(self, **values):
        self.policy_samples.append(values)

    def step(self, action):
        # The next independent source row occurred at +33ms.  The old
        # post-forward stamp (+35ms) would fail this assertion; no ledger
        # bound or gap rule is changed by the collector patch.
        assert self.policy_samples[-1]["sampled_at"] <= self.now - .002
        assert tuple(int(value) for value in action) == (0, 0, 0)
        self.executions.append(tuple(int(value) for value in action))
        self.tick += 1
        self.now += .05
        done = self.tick == 2
        if done:
            self.active = False
        return BoundaryStep(self._frame(), 0., terminated=done, boundary_closed=done)

    def on_update_start(self):
        self.updating = True

    def on_update_end(self, policy_version):
        self.updating = False

    def stop(self, reason):
        self.active = self.updating = False

    def close(self):
        pass


def test_native_collector_commits_maintenance_none_before_delayed_frozen_forward(monkeypatch, tmp_path):
    backend = MaintenanceNoneBackend()
    env = DeferredBoundaryVecEnv(backend, clock=lambda: backend.now)
    model = BoundaryMaskablePPO("MlpPolicy", env, n_steps=2, batch_size=2, n_epochs=1,
                               device="cuda", seed=4, interruption_dir=tmp_path / "interruptions")
    _, callback = model._setup_learn(2, callback=Continue())
    from pvpbot2 import frozen_inference
    original = frozen_inference.frozen_rollout_policy

    def delayed_factory(*args, **kwargs):
        policy, device = original(*args, **kwargs)
        def delayed(*call_args, **call_kwargs):
            result = policy(*call_args, **call_kwargs)
            backend.now += .035
            return result
        return delayed, device

    monkeypatch.setattr(frozen_inference, "frozen_rollout_policy", delayed_factory)
    assert model.collect_rollouts(env, callback, model.rollout_buffer, 2)
    assert backend.executions == [(0, 0, 0), (0, 0, 0)]
    assert all(sample["sampled_at"] < proof["inference_completed_at"]
               for sample, proof in zip(backend.policy_samples, backend.proofs))
    assert all(abs(float(logp)) <= 1e-6 for logp in model.rollout_buffer.log_probs[:, 0])
    env.close()
