"""Offline D ledger/native collector/GAE replay; no game, CUDA or optimization.

Uses a fixed numerical CPU policy and the installed native masked categorical
distribution. The production collector and native rollout buffer execute
unchanged; no neural network or optimizer is constructed. All data are fixtures.
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gymnasium as gym
import numpy as np
import torch
from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer
from sb3_contrib.common.maskable.distributions import MaskableMultiCategoricalDistribution

from pvpbot2.boundary_ppo import BoundaryFrame, BoundaryMaskablePPO, BoundaryStep, DeferredBoundaryVecEnv
from pvpbot2.hp_micro import HPHistory
from pvpbot2.trajectory import CombatFrame, DeathBoundaryConfig, DrainProof, RewardConfig, SampledAction, TrajectoryRecorder


VALUES = np.asarray([.2, .3, -.1, .15, -.25, .4], dtype=np.float32)
REWARDS = np.asarray([0., .6, -.2, -.8, 0., -.5], dtype=np.float32)
COVERAGE = "fixture_light_roll_walk_tail"
EPISODE = "offline_D_native_ledger_fixture"


class NumericalPolicy(torch.nn.Module):
    """Real native categorical sampling; known values; deliberately no weights."""
    def __init__(self):
        super().__init__()
        self.forward_calls = []
        self.terminal_value_sentinel = 123.
        self.predict_value_calls = 0

    def set_training_mode(self, mode):
        if mode:
            raise AssertionError("Numerical replay must never train")
        self.train(False)

    def forward(self, observations, deterministic=False, action_masks=None):
        assert observations.device.type == "cpu" and not torch.is_grad_enabled()
        assert observations.shape == (1, 7) and observations[0, 6].item() == 1., "placeholder reached policy"
        index = int(observations[0, 0].item())
        assert 0 <= index < len(VALUES), "closed terminal reached policy"
        logits = torch.zeros((1, 16), dtype=torch.float32, device="cpu")
        logits[0, 14] = 4.  # Light has positive probability; None is also legal before first death.
        distribution = MaskableMultiCategoricalDistribution([9, 3, 4]).proba_distribution(logits)
        distribution.apply_masking(action_masks)
        actions = distribution.get_actions(deterministic=deterministic)
        log_probs = distribution.log_prob(actions)
        values = torch.as_tensor([[VALUES[index]]], dtype=torch.float32)
        self.forward_calls.append({"observation_index": index, "action": actions[0].tolist(),
                                   "log_probability": log_probs[0].item(), "value": values[0, 0].item(),
                                   "mask": np.asarray(action_masks[0], dtype=bool).tolist()})
        return actions, values, log_probs

    def predict_values(self, observations):
        self.predict_value_calls += 1
        raise AssertionError("A true D death must not request a TimeLimit terminal value")


class DrainTimelineBackend:
    action_space = gym.spaces.MultiDiscrete([9, 3, 4])
    observation_space = gym.spaces.Box(-200, 200, shape=(7,), dtype=np.float32)

    def __init__(self, output):
        self.output = Path(output)
        self.now = 0.
        self.active = False
        self.started_count = 0
        self.update_calls = 0
        self.stopped_reason = None
        self.pending_sample = None
        self.samples = []
        self.steps = []
        self.index = 0
        self.ledger = TrajectoryRecorder(output=self.output / "fixture_transitions.jsonl", max_gap_s=.075,
            reward=RewardConfig(win_bonus=3., loss_bonus=-3., simultaneous_death_bonus=-.5),
            death_boundary=DeathBoundaryConfig(mode="drain_original_lives", threat_coverage_id=COVERAGE))
        micro = HPHistory()
        hp = (100, 60)
        changes = {15: (100, 0), 16: (100, 100), 25: (80, 70),
                   35: (0, 0), 36: (100, 100), 45: (90, 85)}
        for sequence in range(66):
            at = sequence * .005
            hp = changes.get(sequence, hp)
            micro.append({"sequence": sequence, "at": at, "slots": [
                {"identity": 11 + actor, "hp": hp[actor], "max_hp": 100, "valid": True, "read_at": at - .0001}
                for actor in (0, 1)]})
        self.frames = []
        for index in range(7):
            through, previous = .011 + index * .05, None if index == 0 else .011 + (index - 1) * .05
            window = micro.interval(previous, through)
            slots = [{"local_id": 11 + number, "hp": window["end"][actor]["hp"], "max_hp": 100,
                      "valid": True, "sample_ended": through - .001, "animation_a": 10000000,
                      "animation_b": 10000000, "animation_clock_observed": False}
                     for number, actor in enumerate(("self", "enemy"))]
            self.frames.append(CombatFrame.from_sample({"sequence": index, "read_ended": through,
                                                       "slots": slots, "hp_micro": window}, episode_id=EPISODE, mode="combat"))

    def boundary_frame(self):
        current = self.frames[self.index]
        observation = np.asarray([self.index, current.self_hp / 100, current.enemy_hp / 100,
                                  *self.ledger.dead_latched, float(self.ledger.draining), 1.], dtype=np.float32)
        return BoundaryFrame(observation, current.sample_id, current.episode_id, current.sampled_at)

    def begin_next_episode(self, policy_version, *, seed=None):
        assert not self.active and self.started_count == 0, "collector must not autoreset during tail"
        self.policy_version = policy_version
        self.started_count += 1
        self.active = True
        self.now = self.frames[0].sampled_at
        self.ledger.begin_episode(self.frames[0], policy_version=policy_version)
        return self.boundary_frame()

    def action_masks(self):
        assert self.active
        mask = np.zeros(16, dtype=bool)
        mask[[0, 9, 12]] = True
        if not self.ledger.draining:
            mask[14] = True
        return mask

    def record_policy_sample(self, action, log_probability, value_estimate, mask, policy_version, sampled_at):
        assert self.pending_sample is None and self.active
        self.pending_sample = SampledAction(f"fixture_action_{self.index}", self.frames[self.index].sample_id,
            sampled_at, tuple(int(value) for value in action), log_probability, tuple(bool(value) for value in mask),
            policy_version, value_estimate=value_estimate)
        self.samples.append(self.pending_sample)

    def step(self, action):
        assert self.active and self.pending_sample is not None
        assert tuple(int(value) for value in action) == self.pending_sample.sampled_action
        self.index += 1
        after = self.frames[self.index]
        self.now = after.sampled_at
        proof = None
        if self.index == 6:
            proof = DrainProof("fixture_final_quiet_boundary", EPISODE, after.sampled_at,
                {"learner": "fixture_host_input_release", "partner": "fixture_peer_input_release"},
                {"self": "fixture_self_death_instance_end", "enemy": "fixture_enemy_death_instance_end"},
                COVERAGE, "fixture_no_remaining_original_life_threats", sample_id=after.sample_id)
        transition = self.ledger.record(self.pending_sample, after, drain_proof=proof)
        self.pending_sample = None
        assert transition.trainable, transition.interruption_reason
        done = transition.terminated or transition.truncated
        self.steps.append({"index": self.index, "reward": transition.reward, "done": done,
                           "newly_dead": list(transition.newly_dead), "dead_latched": list(transition.dead_latched),
                           "boundary_pending": transition.boundary_pending, "outcome": transition.outcome,
                           "effective_original_life_hp": list(transition.effective_original_life_hp)})
        if done:
            self.active = False
        return BoundaryStep(self.boundary_frame(), float(transition.reward), terminated=transition.terminated,
                            truncated=transition.truncated, boundary_closed=done,
                            info={"boundary_kind": transition.boundary_kind, "dead_latched": list(transition.dead_latched)})

    def on_update_start(self):
        self.update_calls += 1
        raise AssertionError("No optimization authorized in this replay")

    def on_update_end(self, policy_version):
        raise AssertionError("No optimization authorized in this replay")

    def stop(self, reason):
        self.active = False
        self.stopped_reason = reason

    def close(self):
        self.active = False


class ReplayCallback:
    def __init__(self):
        self.starts = self.ends = 0
        self.calls = []

    def on_rollout_start(self):
        self.starts += 1

    def update_locals(self, data):
        self.latest = data

    def on_step(self):
        self.calls.append({"done": bool(self.latest["dones"][0]),
                           "TimeLimit.truncated": self.latest["infos"][0]["TimeLimit.truncated"],
                           "reward": float(self.latest["rewards"][0])})
        return True

    def on_rollout_end(self):
        self.ends += 1


def numerical_collector(env, output, gamma, gae_lambda):
    # Bypass model construction entirely: the exact production collection
    # method only needs these numerical fields. No MLP/Adam/CUDA is created.
    model = object.__new__(BoundaryMaskablePPO)
    model.env, model.device, model.policy = env, torch.device("cpu"), NumericalPolicy()
    model.rollout_inference_device = "model"
    model.observation_space, model.action_space = env.observation_space, env.action_space
    model.n_envs, model.num_timesteps, model._n_updates = 1, 0, 0
    model.gamma, model.gae_lambda, model.rollout_buffer_kwargs = gamma, gae_lambda, {}
    model.max_tail_steps, model.boundary_policy_version = 10, 17
    model.boundary_events, model.last_rollout_audit = [], {}
    model._optimizer_tainted, model._batch_ready, model.last_stop_reason = False, False, None
    model.ep_info_buffer, model.ep_success_buffer = deque(maxlen=10), deque(maxlen=10)
    model.interruption_dir = str(Path(output) / "unexpected_interruption")
    return model


def closed_form_advantages(rewards, values, gamma, gae_lambda):
    """Independent finite sum of discounted TD residuals, not native recurrence."""
    rewards, values = np.asarray(rewards, dtype=np.float64), np.asarray(values, dtype=np.float64)
    residuals = rewards + gamma * np.r_[values[1:], 0.] - values
    row, column = np.indices((len(values), len(values)))
    weights = np.where(column >= row, (gamma * gae_lambda) ** np.maximum(0, column - row), 0.)
    return weights @ residuals


def run_replay(output, *, gamma=.9, gae_lambda=.8):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(1409)
    backend = DrainTimelineBackend(output)
    env = DeferredBoundaryVecEnv(backend, clock=lambda: backend.now, max_step_gap_s=.075)
    model = numerical_collector(env, output, gamma, gae_lambda)
    callback, gae_calls = ReplayCallback(), []
    native_gae = MaskableRolloutBuffer.compute_returns_and_advantage

    def inspect_native_gae(buffer, last_values, dones):
        gae_calls.append({"last_values": last_values.detach().cpu().tolist(), "dones": np.asarray(dones).tolist(),
                          "implementation": native_gae.__module__ + "." + native_gae.__qualname__})
        return native_gae(buffer, last_values, dones)

    try:
        env.reset()  # Deliberately leave a placeholder; production collector must ignore it.
        with patch.object(MaskableRolloutBuffer, "compute_returns_and_advantage", inspect_native_gae):
            assert model.collect_rollouts(env, callback, None, n_rollout_steps=2)
        buffer = model.rollout_buffer
        expected_adv = closed_form_advantages(REWARDS, VALUES, gamma, gae_lambda)
        expected_return = expected_adv + VALUES
        np.testing.assert_allclose(buffer.rewards[:, 0], REWARDS, atol=1e-7)
        np.testing.assert_allclose(buffer.values[:, 0], VALUES, atol=1e-7)
        np.testing.assert_allclose(buffer.advantages[:, 0], expected_adv, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(buffer.returns[:, 0], expected_return, rtol=1e-6, atol=1e-7)
        np.testing.assert_array_equal(buffer.episode_starts[:, 0], [1, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(buffer.action_masks, np.asarray([sample.actual_mask for sample in backend.samples])[:, None, :])
        np.testing.assert_array_equal(buffer.actions[:, 0], [sample.sampled_action for sample in backend.samples])
        np.testing.assert_allclose(buffer.log_probs[:, 0], [sample.log_probability for sample in backend.samples], atol=1e-7)
        assert [step["done"] for step in backend.steps] == [False] * 5 + [True]
        assert [step["newly_dead"] for step in backend.steps] == [[False, False], [False, True], [False, False],
                                                                 [True, False], [False, False], [False, False]]
        assert [sample.sampled_action for sample in backend.samples[:2]] == [(0, 0, 2)] * 2
        assert all(sample.sampled_action == (0, 0, 0) and abs(sample.log_probability) < 1e-7 for sample in backend.samples[2:])
        assert {sample.policy_version for sample in backend.samples} == {17}
        assert len(gae_calls) == 1 and gae_calls[0]["last_values"] == [0.] and gae_calls[0]["dones"] == [True]
        assert model.policy.predict_value_calls == 0 and all(not call["TimeLimit.truncated"] for call in callback.calls)
        assert backend.steps[-1]["outcome"] == "simultaneous_death" and all(step["outcome"] is None for step in backend.steps[:-1])
        assert model.num_timesteps == 6 and model._n_updates == 0 and backend.update_calls == 0
        assert model.last_rollout_audit["actual_steps"] == 6 and model.last_rollout_audit["tail_steps"] == 4
        assert model.last_rollout_audit["optimizer_completed"] is False
        target_event = next(event for event in model.boundary_events if event["event"] == "sample_target_reached")
        assert target_event["num_timesteps"] == 2 and target_event["boundary_closed"] is False
        assert env.waiting_for_begin and backend.started_count == 1 and not backend.active
        assert not list(model.policy.parameters()) and not hasattr(model.policy, "optimizer")
        event_totals = {"combat": {"self": 0., "enemy": 0.}, "post_terminal": {"self": 0., "enemy": 0.}}
        for transition in backend.ledger.transitions:
            for event in transition.hp_events:
                if event.kind == "damage":
                    event_totals[event.scope][event.actor] += event.amount
        assert event_totals == {"combat": {"self": 100., "enemy": 60.}, "post_terminal": {"self": 10., "enemy": 115.}}
        np.savez_compressed(output / "native_buffer.npz", observation=buffer.observations, action=buffer.actions,
            mask=buffer.action_masks, log_probability=buffer.log_probs, value=buffer.values, reward=buffer.rewards,
            episode_start=buffer.episode_starts, advantage=buffer.advantages, returns=buffer.returns,
            expected_advantage=expected_adv, expected_return=expected_return)
        premature = closed_form_advantages(REWARDS[:2], VALUES[:2], gamma, gae_lambda)
        report = {"kind": "offline_fixture_native_collector_and_GAE_no_training", "passed": True,
            "actual_game_samples": 0, "effective_PPO_optimizer_samples": 0, "optimizer_steps": 0,
            "device": "cpu_numerical_tensors_only", "no_policy_weights_or_optimizer_constructed": True,
            "versions": {key: version(key) for key in ("stable-baselines3", "sb3-contrib", "torch")},
            "gamma": gamma, "gae_lambda": gae_lambda, "sample_target": 2, "actual_fixture_steps": 6,
            "native_gae_calls": gae_calls, "unused_terminal_value_sentinel": model.policy.terminal_value_sentinel,
            "timeline": backend.steps, "sampled_actions": [asdict(sample) for sample in backend.samples],
            "hp_damage_totals": event_totals, "raw_reward_sum": float(REWARDS.astype(np.float64).sum()),
            "native_advantages": buffer.advantages[:, 0].tolist(), "closed_form_advantages": expected_adv.tolist(),
            "native_returns": buffer.returns[:, 0].tolist(), "closed_form_returns": expected_return.tolist(),
            "first_death_advantage": float(buffer.advantages[1, 0]),
            "counterfactual_wrong_first_death_done_advantage": float(premature[1]),
            "collector_audit": model.last_rollout_audit, "collector_events": model.boundary_events,
            "callback": {"starts": callback.starts, "ends": callback.ends, "steps": callback.calls},
            "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                              for name in ("pvpbot2/trajectory.py", "pvpbot2/boundary_ppo.py", "scripts/verify_drain_gae.py")}}
        (output / "verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
        return report
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_replay(args.output)
    print(json.dumps({"passed": result["passed"], "output": str(args.output.resolve()),
                      "fixture_steps": result["actual_fixture_steps"], "optimizer_steps": 0,
                      "first_death_advantage": result["first_death_advantage"]}))


if __name__ == "__main__":
    main()
