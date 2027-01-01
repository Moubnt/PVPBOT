"""Diagnostic orchestration only: fake controllers, fixed critic, no CUDA."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from pvpbot2.boundary_ppo import DeferredBoundaryVecEnv, ExternalInterruption
from scripts.probe_drain_live import diagnose_episode, finish_run, script_action, summarize_episode
from scripts.verify_drain_gae import DrainTimelineBackend


class DrainLiveProbeTests(unittest.TestCase):
    def test_real_mask_and_local_clock_control_light_without_catchup_bursts(self):
        mask = np.zeros(16, dtype=bool)
        mask[[0, 9, 12, 14]] = True
        action, due = script_action("light_trade", mask, elapsed=.4, next_light_at=.7, period=.9, draining=False)
        self.assertEqual(action.tolist(), [0, 0, 0])
        self.assertEqual(due, .7)
        mask[14] = False
        action, due = script_action("light_trade", mask, elapsed=2., next_light_at=.7, period=.9, draining=False)
        self.assertEqual(action.tolist(), [0, 0, 0])
        mask[14] = True
        action, due = script_action("light_trade", mask, elapsed=2.05, next_light_at=due, period=.9, draining=False)
        self.assertEqual(action.tolist(), [0, 0, 2])
        self.assertAlmostEqual(due, 2.95)
        mask[14] = False
        action, _ = script_action("light_trade", mask, elapsed=9., next_light_at=due, period=.9, draining=True)
        self.assertEqual(action.tolist(), [0, 0, 0])
        mask[14] = True
        with self.assertRaises(ExternalInterruption):
            script_action("light_trade", mask, elapsed=9., next_light_at=due, period=.9, draining=True)

    def test_complete_cross_window_tail_logs_deterministic_actions_and_frozen_critic(self):
        with tempfile.TemporaryDirectory() as temporary:
            backend = DrainTimelineBackend(Path(temporary))
            env = DeferredBoundaryVecEnv(backend, clock=lambda: backend.now, max_step_gap_s=.075)
            env.reset()
            actions, critic_inputs = [], []
            def critic(observation):
                self.assertEqual(observation[0, -1], 1)  # No reset placeholder inference.
                critic_inputs.append(observation.copy())
                return .125
            result = diagnose_episode(env, backend, policy_version=7, kind="light_trade",
                initial_none_seconds=0., light_period=.01, predict_value=critic,
                log_action=actions.append, stop_requested=lambda: False)
            self.assertEqual(len(actions), 6)
            self.assertEqual([row["sampled_action"] for row in actions[:2]], [[0, 0, 2]] * 2)
            self.assertEqual([row["sampled_action"] for row in actions[2:]], [[0, 0, 0]] * 4)
            self.assertTrue(all(row["log_probability"] == 0 and row["frozen_value"] == .125 for row in actions))
            self.assertTrue(result["boundary_complete"] and result["formed_simultaneous_death"])
            self.assertEqual(result["death_timing_classification"], "cross_control_window_original_deaths")
            self.assertEqual(result["damage"]["tail_later_windows_observed_damage"], {"self": 100., "enemy": 0.})
            self.assertEqual(result["damage"]["post_terminal_excluded"], {"self": 10., "enemy": 115.})
            self.assertEqual(result["PPO_optimizer_samples"], 0)
            self.assertEqual(backend.update_calls, 0)
            self.assertEqual(backend.started_count, 1)
            self.assertTrue(env.waiting_for_begin)
            env.close()

    def test_stop_during_tail_preserves_unfinished_result_without_new_episode(self):
        with tempfile.TemporaryDirectory() as temporary:
            backend = DrainTimelineBackend(Path(temporary))
            env = DeferredBoundaryVecEnv(backend, clock=lambda: backend.now, max_step_gap_s=.075)
            env.reset()
            actions = []
            with self.assertRaises(ExternalInterruption):
                diagnose_episode(env, backend, policy_version=7, kind="noop", initial_none_seconds=0.,
                    light_period=.9, predict_value=lambda obs: .1, log_action=actions.append,
                    stop_requested=lambda: len(actions) == 3)
            saved = []
            errors = finish_run(env, lambda: saved.append(summarize_episode(backend.ledger.transitions,
                                                                          backend.frames[0].episode_id)))
            self.assertEqual(errors, [])
            self.assertFalse(saved[0]["boundary_complete"])
            self.assertIsNone(saved[0]["outcome"])
            self.assertEqual(backend.started_count, 1)
            self.assertFalse(backend.active)

    def test_close_failure_still_attempts_local_stop_and_full_save(self):
        events = []
        class Env:
            backend = SimpleNamespace(local=SimpleNamespace(stop=lambda reason: events.append("local_stop")))
            def stop(self, reason): events.append("stop")
            def close(self):
                events.append("close")
                raise RuntimeError("fixture close failure")
        errors = finish_run(Env(), lambda: events.append("save"))
        self.assertEqual(events, ["stop", "close", "local_stop", "save"])
        self.assertEqual(len(errors), 1)
        self.assertTrue(errors[0].startswith("close:"))

    def test_single_death_is_a_valid_result_not_a_forced_tie_failure(self):
        event = SimpleNamespace(actor="enemy", kind="damage", amount=14, scope="combat", source="hp_micro")
        transition = SimpleNamespace(before=SimpleNamespace(episode_id="fixture"), newly_dead=(False, True),
            after=SimpleNamespace(sample_id="fixture:1", sampled_at=1.), hp_events=[event], terminated=True,
            drain_proof_id="fixture_final_proof", outcome="win", reward=.64)
        result = summarize_episode([transition], "fixture", paired_receipt_complete=True)
        self.assertTrue(result["boundary_complete"])
        self.assertFalse(result["formed_simultaneous_death"])
        self.assertEqual(result["death_timing_classification"], "single_original_death")
        self.assertTrue(result["not_forming_simultaneous_death_is_not_a_test_failure"])
        missing_receipt = summarize_episode([transition], "fixture")
        self.assertTrue(missing_receipt["ledger_terminal_complete"])
        self.assertFalse(missing_receipt["paired_receipt_complete"] or missing_receipt["boundary_complete"])
        self.assertIsNone(missing_receipt["outcome"])
        self.assertEqual(missing_receipt["ledger_outcome"], "win")


if __name__ == "__main__":
    unittest.main()
