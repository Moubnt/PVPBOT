from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

from pvpbot2.trajectory import CombatFrame, RewardConfig, SampledAction, TrajectoryError, TrajectoryRecorder


def frame(index, *, hp=100, enemy=100, mode="combat", episode="round1", **kwargs):
    return CombatFrame(f"{episode}:{index}", episode, index * .05, hp, enemy, 100, 100, mode=mode, **kwargs)


def action(before, *, chosen=(0, 0, 0), maintenance=False, version="p1", action_id=None):
    masks = (True,) * 16 if not maintenance else (True,) + (False,) * 8 + (True, False, False) + (True, False, False, False)
    return SampledAction(action_id or f"action:{before.sample_id}", before.sample_id, before.sampled_at + .001,
                         chosen, 0.0 if maintenance else -.7, masks, version,
                         key_log_refs=("input_events.jsonl:123",), value_estimate=.125)


class TrajectoryTests(unittest.TestCase):
    def start(self, first=None, **kwargs):
        recorder = TrajectoryRecorder(**kwargs)
        first = first or frame(0)
        recorder.begin_episode(first, policy_version="p1")
        return recorder

    def test_delayed_damage_recorded_once_on_observed_edge_without_relabelling(self):
        recorder = self.start()
        request = action(frame(0), chosen=(0, 0, 2))
        early = recorder.record(request, frame(1))
        waiting = recorder.record(action(frame(1)), frame(2))
        hit = recorder.record(action(frame(2)), frame(3, enemy=70))
        later = recorder.record(action(frame(3, enemy=70)), frame(4, enemy=70))
        self.assertEqual([t.reward for t in (early, waiting, hit, later)], [0, 0, .3, 0])
        self.assertEqual(hit.action.sampled_action, (0, 0, 0))
        self.assertEqual(early.action.sampled_action, (0, 0, 2))
        self.assertEqual(sum(event.amount for t in recorder.transitions for event in t.hp_events if event.kind == "damage"), 30)
        self.assertFalse(any(t.terminated or t.truncated for t in recorder.transitions))

    def test_terminal_last_damage_then_reset_healing_and_new_baseline(self):
        first = frame(0, enemy=7)
        recorder = self.start(first)
        terminal_action = action(first)
        final = recorder.record(terminal_action, frame(1, enemy=0))
        self.assertAlmostEqual(final.reward, .07)
        self.assertTrue(final.terminated)
        self.assertEqual(final.boundary_kind, "death")
        with self.assertRaises(TrajectoryError):
            recorder.record(terminal_action, frame(1, enemy=0))
        self.assertEqual(len(recorder.transitions), 1)
        reset = recorder.observe_reset(frame(2, mode="refresh"))
        self.assertIsNone(reset["reward"])
        self.assertEqual(reset["hp_events"][0]["kind"], "healing")
        self.assertEqual(reset["hp_events"][0]["scope"], "reset")
        fresh = frame(100, episode="round2")
        recorder.begin_episode(fresh, policy_version="p1")
        next_hit = recorder.record(action(fresh), frame(101, episode="round2", enemy=90))
        self.assertAlmostEqual(next_hit.reward, .1)

    def test_simultaneous_death_uses_both_final_losses(self):
        first = frame(0, hp=40, enemy=20)
        recorder = self.start(first)
        result = recorder.record(action(first), frame(1, hp=0, enemy=0))
        self.assertEqual(result.outcome, "simultaneous_death")
        self.assertAlmostEqual(result.reward, -.2)
        self.assertEqual(len(result.hp_events), 2)

    def test_confirmed_death_animation_with_hidden_hp_is_not_fabricated(self):
        first = frame(0, hp=5)
        recorder = self.start(first)
        result = recorder.record(action(first), frame(1, hp=100, self_death_animation=True))
        self.assertTrue(result.terminated)
        self.assertTrue(result.terminal_hp_incomplete)
        self.assertFalse(result.trainable)
        self.assertIsNone(result.reward)
        self.assertEqual(result.hp_events[0].kind, "healing")

    def test_reliable_maintenance_keeps_damage_and_none_mask(self):
        first = frame(0, mode="maintenance_live")
        recorder = self.start(first)
        result = recorder.record(action(first, maintenance=True), frame(1, hp=80, mode="maintenance_live"))
        self.assertAlmostEqual(result.reward, -.2)
        self.assertTrue(result.trainable)
        self.assertTrue(result.action.maintenance_none_only)
        self.assertEqual(result.action.key_log_refs, ("input_events.jsonl:123",))
        wrong = self.start(first).record(action(first), frame(1, hp=80, mode="maintenance_live"))
        self.assertFalse(wrong.trainable)
        self.assertEqual(wrong.interruption_reason, "maintenance_requires_saved_unique_none_mask")

    def test_gap_preserves_unassigned_endpoint_damage_and_requires_new_episode(self):
        recorder = self.start()
        result = recorder.record(action(frame(0)), frame(10, enemy=60))
        self.assertTrue(result.truncated)
        self.assertIsNone(result.reward)
        self.assertFalse(result.trainable)
        self.assertEqual(result.hp_events[0].scope, "unassigned_gap")
        self.assertEqual(result.hp_events[0].amount, 40)
        with self.assertRaises(TrajectoryError):
            recorder.record(action(frame(10)), frame(11))
        with self.assertRaises(TrajectoryError):
            recorder.begin_episode(frame(20), policy_version="p1")

    def test_pure_heal_to_full_is_not_damage_or_death(self):
        first = frame(0, hp=10, enemy=15)
        result = self.start(first).record(action(first), frame(1))
        self.assertEqual(result.reward, 0)
        self.assertTrue(all(event.kind == "healing" for event in result.hp_events))
        self.assertFalse(result.terminated or result.truncated)

    def test_reset_cannot_begin_before_final_combat_edge(self):
        recorder = self.start()
        with self.assertRaises(TrajectoryError):
            recorder.observe_reset(frame(1, mode="reset"))
        result = recorder.record(action(frame(0)), frame(1, mode="reset"))
        self.assertEqual(result.interruption_reason, "reset_started_before_combat_boundary")
        self.assertIsNone(result.reward)

    def test_time_limit_keeps_final_reward_and_distinct_boundary(self):
        result = self.start().record(action(frame(0)), frame(1, enemy=50), boundary="time_limit")
        self.assertEqual(result.reward, .5)
        self.assertTrue(result.truncated)
        self.assertFalse(result.terminated)
        self.assertTrue(result.trainable)
        self.assertEqual(result.boundary_kind, "time_limit")

    def test_invalid_frame_serializes_unknown_and_never_becomes_zero_reward(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trajectory.jsonl"
            recorder = self.start(output=path)
            result = recorder.record(action(frame(0)), frame(1, hp=float("nan"), valid=False))
            self.assertIsNone(result.reward)
            self.assertEqual(result.hp_events, ())
            self.assertEqual(result.interruption_reason, "invalid_observation")
            saved = json.loads(path.read_text().splitlines()[-1])
            self.assertIsNone(saved["after"]["self_hp"])
            self.assertFalse(saved["trainable"])

    def test_policy_or_configuration_change_cannot_cross_live_edge(self):
        wrong_policy = self.start().record(action(frame(0), version="p2"), frame(1))
        self.assertEqual(wrong_policy.interruption_reason, "policy_version_changed_inside_episode")
        wrong_max = self.start().record(action(frame(0)), replace(frame(1), enemy_max_hp=110))
        self.assertEqual(wrong_max.interruption_reason, "max_hp_configuration_changed")

    def test_original_sampling_evidence_is_copied_and_never_overwritten(self):
        choices, masks = [0, 1, 1], [True] * 16
        sampled = SampledAction("copy", "round1:0", .001, choices, -.3, masks, "p1")
        choices[1], masks[0] = 0, False
        result = self.start().record(sampled, frame(1))
        self.assertEqual(result.action.sampled_action, (0, 1, 1))
        self.assertTrue(result.action.actual_mask[0])
        self.assertEqual(result.action.log_probability, -.3)

    def test_raw_hp_reward_config_is_explicit(self):
        result = self.start(reward=RewardConfig(normalize_by_max_hp=False)).record(action(frame(0)), frame(1, hp=90, enemy=60))
        self.assertEqual(result.reward, 30)

    def test_float_action_labels_cannot_be_silently_rounded(self):
        with self.assertRaises(ValueError):
            SampledAction("bad", "round1:0", .001, (0, 0, 1.9), -.3, (True,) * 16, "p1")

    def test_b_slot_death_alone_is_not_confirmed(self):
        raw = dict(valid=True, hp=100, max_hp=100, sample_ended=1,
                   animation_a=10000000, animation_b=60502, animation_clock_observed=False)
        sample = {"read_ended": 1.001, "slots": [dict(raw), dict(raw)]}
        result = CombatFrame.from_sample(sample, episode_id="e", mode="combat")
        self.assertEqual(result.dead, (False, False))
        sample["slots"][0]["animation_a"] = 60502
        self.assertTrue(CombatFrame.from_sample(sample, episode_id="e", mode="combat").dead[0])
        with self.assertRaises(ValueError):
            CombatFrame.from_sample(sample, episode_id="e", mode="maintenance")


if __name__ == "__main__":
    unittest.main()
