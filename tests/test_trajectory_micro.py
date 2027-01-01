"""Producer/consumer HP-window checks; all snapshots are pure fixture data."""
from copy import deepcopy
from dataclasses import replace
import unittest

from pvpbot2.hp_micro import HPHistory
from pvpbot2.trajectory import CombatFrame, TrajectoryError, TrajectoryRecorder
from tests.test_trajectory import action


def history(changes=None, *, initial=(100, 100)):
    result = HPHistory()
    hp = list(initial)
    for sequence in range(35):
        hp = list((changes or {}).get(sequence, hp))
        at = sequence * .005
        result.append({"sequence": sequence, "at": at, "slots": [
            {"hp": hp[index], "max_hp": 100, "identity": 11 + index, "valid": True, "read_at": at - .0001}
            for index in (0, 1)]})
    return result


def sample(source, through=.061, previous=.011, *, raw_hp=None, death=None, number=1):
    micro = source.interval(previous, through)
    raw_hp = raw_hp or tuple(micro["end"][actor]["hp"] for actor in ("self", "enemy"))
    return {"sequence": number, "read_ended": through, "external_gap": False, "hp_micro": micro,
            "slots": [{"valid": True, "hp": raw_hp[index], "max_hp": 100, "local_id": 11 + index,
                       "sample_ended": through - .001, "animation_a": 60502 if index == death else 10000000,
                       "animation_b": 10000000, "animation_clock_observed": False} for index in (0, 1)]}


def frame(row):
    return CombatFrame.from_sample(row, episode_id="micro_round", mode="combat")


def begin(source):
    first = frame(sample(source, .011, None, number=0))
    recorder = TrajectoryRecorder(max_gap_s=.075)
    recorder.begin_episode(first, policy_version="p1")
    return first, recorder


class HPMicroTrajectoryTests(unittest.TestCase):
    def test_observed_last_zero_then_autoheal_terminates_and_pays_only_actual_damage(self):
        source = history({5: (100, 0), 6: (100, 100)}, initial=(100, 7))
        first, recorder = begin(source)
        after = frame(sample(source, raw_hp=(100, 100)))
        result = recorder.record(action(first), after)
        self.assertEqual(after.enemy_hp, 100)
        self.assertEqual(after.raw_full_hp, (100, 100))
        self.assertEqual(after.dead, (False, True))
        self.assertTrue(result.trainable and result.terminated)
        self.assertFalse(result.terminal_hp_incomplete)
        self.assertEqual(result.outcome, "win")
        self.assertAlmostEqual(result.reward, .07)
        self.assertEqual([(e.kind, e.amount, e.scope) for e in result.hp_events],
                         [("damage", 7, "combat"), ("healing", 100, "post_terminal")])

    def test_independent_full_read_may_differ_without_repairing_or_double_reward(self):
        source = history({5: (100, 80)})
        first, recorder = begin(source)
        after = frame(sample(source, raw_hp=(100, 90)))
        result = recorder.record(action(first), after)
        self.assertTrue(result.trainable)
        self.assertEqual(after.enemy_hp, 80)
        self.assertEqual(after.raw_full_hp[1], 90)
        self.assertAlmostEqual(result.reward, .2)
        self.assertEqual(len(result.hp_events), 1)

    def test_damage_and_heal_between_equal_endpoints_are_not_lost_or_declared_death(self):
        source = history({5: (100, 80), 6: (100, 100)})
        first, recorder = begin(source)
        result = recorder.record(action(first), frame(sample(source)))
        self.assertAlmostEqual(result.reward, .2)
        self.assertFalse(result.terminated or result.truncated)
        self.assertEqual([e.kind for e in result.hp_events], ["damage", "healing"])

    def test_new_life_damage_after_observed_zero_is_diagnostic_not_previous_round_reward(self):
        source = history({5: (100, 0), 6: (100, 100), 7: (100, 90)})
        first, recorder = begin(source)
        result = recorder.record(action(first), frame(sample(source)))
        self.assertEqual(result.reward, 1)
        self.assertEqual(result.hp_events[-1].amount, 10)
        self.assertEqual(result.hp_events[-1].scope, "post_terminal")
        self.assertTrue(result.terminated)

    def test_both_observed_zero_edges_prove_same_window_simultaneous_death(self):
        source = history({5: (0, 0), 6: (100, 100)}, initial=(40, 20))
        first, recorder = begin(source)
        after = frame(sample(source))
        result = recorder.record(action(first), after)
        self.assertEqual(after.dead, (True, True))
        self.assertEqual(result.outcome, "simultaneous_death")
        self.assertAlmostEqual(result.reward, -.2)

    def test_complete_sampling_without_a_zero_does_not_repair_hidden_terminal_hp(self):
        source = history({5: (100, 100)}, initial=(100, 7))
        first, recorder = begin(source)
        result = recorder.record(action(first), frame(sample(source, death=1)))
        self.assertTrue(result.terminated and result.terminal_hp_incomplete)
        self.assertFalse(result.trainable)
        self.assertIsNone(result.reward)
        self.assertEqual(result.interruption_reason, "terminal_hp_incomplete")

    def test_empty_complete_window_is_zero_but_incomplete_window_is_unknown(self):
        source = history()
        first, recorder = begin(source)
        self.assertEqual(recorder.record(action(first), frame(sample(source))).reward, 0)
        first, recorder = begin(source)
        row = sample(source)
        row["hp_micro"]["complete"] = False
        result = recorder.record(action(first), frame(row))
        self.assertFalse(result.trainable)
        self.assertIsNone(result.reward)
        self.assertEqual(result.interruption_reason, "hp_micro_incomplete_window")

    def test_wrong_window_identity_max_chain_duplicates_and_coverage_cannot_train(self):
        source = history({5: (100, 80)})
        mutations = {
            "window": lambda m: m.update(from_at=.012),
            "outside": lambda m: m["events"][0].update(at=m["from_at"]),
            "identity": lambda m: m["events"][0].update(identity=999),
            "maximum": lambda m: m["events"][0].update(max_hp=101),
            "chain": lambda m: m["events"][0].update(old=99),
            "duplicate": lambda m: m["events"].append(deepcopy(m["events"][0])),
            "endpoint": lambda m: m["end"]["enemy"].update(hp=70),
            "anchor": lambda m: m["start"]["enemy"].update(hp=99),
            "watermark": lambda m: m.update(watermark_at=m["through_at"]),
            "gap": lambda m: m.update(max_gap_s=.03),
            "stream": lambda m: m.update(stream_id="different"),
        }
        for label, mutate in mutations.items():
            with self.subTest(label=label):
                first, recorder = begin(source)
                row = sample(source)
                mutate(row["hp_micro"])
                result = recorder.record(action(first), frame(row))
                self.assertFalse(result.trainable)
                self.assertIsNone(result.reward)
                self.assertTrue(result.interruption_reason.startswith("hp_micro_"), result.interruption_reason)

    def test_reused_event_sequence_is_rejected_even_with_new_valid_window_and_chain(self):
        source = history({5: (100, 90), 15: (100, 80)})
        first, recorder = begin(source)
        second = frame(sample(source))
        recorder.record(action(first), second)
        row = sample(source, .111, .061, number=2)
        row["hp_micro"]["events"][0]["event_seq"] = 1
        result = recorder.record(action(second), frame(row))
        self.assertEqual(result.interruption_reason, "hp_micro_event_reused")
        self.assertIsNone(result.reward)

    def test_fresh_initial_anchor_can_begin_and_stale_initial_anchor_cannot(self):
        source = history()
        first, _recorder = begin(source)
        self.assertFalse(first.hp_micro["complete"])
        row = sample(source, .011, None, number=0)
        row["hp_micro"]["end"]["self"]["at"] = -.04
        with self.assertRaisesRegex(TrajectoryError, "stale"):
            TrajectoryRecorder().begin_episode(frame(row), policy_version="p1")

    def test_snapshot_copies_source_and_stream_cannot_disappear_mid_episode(self):
        source = history({5: (100, 80)})
        first, recorder = begin(source)
        row = sample(source)
        after = frame(row)
        row["hp_micro"]["events"][0]["new"] = 70
        self.assertAlmostEqual(recorder.record(action(first), after).reward, .2)
        first, recorder = begin(source)
        row = sample(source)
        row["hp_micro"] = None
        result = recorder.record(action(first), frame(row))
        self.assertEqual(result.interruption_reason, "hp_micro_stream_disappeared")


if __name__ == "__main__":
    unittest.main()
