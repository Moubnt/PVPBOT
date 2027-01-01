"""Verified-mod terminal measurement boundaries; no game or optimizer imports."""
from copy import deepcopy
from dataclasses import replace
import unittest

from pvpbot2.hp_micro import HPHistory
from pvpbot2.trajectory import CombatFrame, RewardConfig, TrajectoryError, TrajectoryRecorder
from tests.test_trajectory import action


MECHANISM = "fixture_verified_pool_mod"


def fixture(*, changes=None, initial=(2470, 14), include_later=False):
    source = HPHistory()
    hp = initial
    for sequence in range(35):
        hp = (changes or {6: (2470, 2375)}).get(sequence, hp)
        at = sequence * .005
        source.append({"sequence": sequence, "at": at, "slots": [
            {"hp": hp[index], "max_hp": (2470, 2375)[index], "identity": 11 + index,
             "valid": True, "read_at": at - .0001} for index in (0, 1)]})

    def row(through, previous, number):
        micro = source.interval(previous, through)
        slots = [{"valid": True, "local_id": 11 + index, "hp": micro["end"][actor]["hp"],
                  "max_hp": (2470, 2375)[index], "sample_ended": through - .001,
                  "animation_a": 5103, "animation_b": 5103, "animation_clock_observed": True,
                  "animation_clock_status": "observed", "animation_clock_source": "fixture_internal_clock",
                  "animation_internal_id": 5103, "animation_elapsed_seconds": .9,
                  "animation_duration_seconds": 1.1333333, "animation_speed": 1.0}
                 for index, actor in enumerate(("self", "enemy"))]
        if number:
            slots[1].update(animation_internal_id=60502, animation_elapsed_seconds=.0333332,
                            animation_duration_seconds=6.0)
        return {"sequence": number, "read_ended": through, "external_gap": False, "slots": slots, "hp_micro": micro}
    rows = (row(.011, None, 0), row(.061, .011, 1))
    return rows + (row(.111, .061, 2),) if include_later else rows


def record(before_row, after_row, *, enabled=True, mode="combat"):
    frames = [CombatFrame.from_sample(row, episode_id="terminal_measurement", mode=mode)
              for row in (before_row, after_row)]
    recorder = TrajectoryRecorder(reward=RewardConfig(verified_mod_terminal_settlement=enabled,
                                                     mechanism_id=MECHANISM if enabled else None))
    recorder.begin_episode(frames[0], policy_version="p1")
    chosen = action(frames[0])
    if mode == "maintenance_live":
        chosen = replace(chosen, sampled_action=(0, 0, 0),
                         actual_mask=tuple(index == 0 for size in chosen.action_dimensions for index in range(size)))
    return recorder.record(chosen, frames[1]), recorder


class TerminalSettlementTests(unittest.TestCase):
    def test_explicit_flag_requires_mechanism_metadata(self):
        self.assertFalse(RewardConfig().verified_mod_terminal_settlement)
        for kwargs in ({"verified_mod_terminal_settlement": True},
                       {"verified_mod_terminal_settlement": True, "mechanism_id": " "},
                       {"verified_mod_terminal_settlement": "true", "mechanism_id": MECHANISM}):
            with self.assertRaises(ValueError):
                RewardConfig(**kwargs)

    def test_14_to_2375_with_new_internal_death_settles_only_remaining_life(self):
        before, after = fixture()
        original = deepcopy(after)
        result, recorder = record(before, after)
        self.assertTrue(result.trainable and result.terminated)
        self.assertEqual(result.outcome, "win")
        self.assertAlmostEqual(result.reward, 14 / 2375)
        self.assertEqual(result.after.dead, (False, True))
        self.assertEqual(result.after.enemy_hp, 2375)
        self.assertEqual(result.after.raw_full_hp[1], 2375)
        self.assertEqual(after, original)
        damage, healing = result.hp_events
        self.assertEqual((damage.amount, damage.source, damage.scope), (14, "terminal_settlement", "combat"))
        self.assertEqual((healing.amount, healing.source, healing.scope),
                         (2375, "terminal_reset_settlement", "post_terminal"))
        self.assertEqual(-damage.amount + healing.amount, 2375 - 14)
        self.assertFalse(damage.proof["observed_zero"])
        self.assertEqual(damage.proof["mechanism_id"], MECHANISM)
        self.assertEqual(damage.proof["raw_micro_event"], original["hp_micro"]["events"][0])
        self.assertEqual((damage.proof["logical_old"], damage.proof["logical_new"]), (14, 0))
        self.assertEqual((healing.proof["logical_old"], healing.proof["logical_new"]), (0, 2375))
        with self.assertRaises(TrajectoryError):
            recorder.record(result.action, result.after)

    def test_default_still_reports_incomplete_and_internal_death_does_not_wait_for_ab(self):
        result, _ = record(*fixture(), enabled=False)
        self.assertEqual(result.after.dead, (False, True))
        self.assertTrue(result.terminal_hp_incomplete and result.terminated)
        self.assertIsNone(result.reward)
        self.assertEqual([(event.kind, event.amount, event.source) for event in result.hp_events],
                         [("healing", 2361, "hp_micro")])

    def test_real_zero_is_authoritative_and_never_settled_twice(self):
        result, _ = record(*fixture(changes={5: (2470, 0), 6: (2470, 2375)}))
        self.assertTrue(result.trainable and result.terminated)
        self.assertAlmostEqual(result.reward, 14 / 2375)
        self.assertEqual([event.source for event in result.hp_events], ["hp_micro", "hp_micro"])
        self.assertEqual([event.amount for event in result.hp_events], [14, 2375])

    def test_new_death_with_observed_loss_to_one_settles_only_residual_one(self):
        before, after = fixture(initial=(2470, 278), changes={6: (2470, 1)})
        after["slots"][1]["animation_elapsed_seconds"] = 0
        result, _ = record(before, after)
        self.assertTrue(result.trainable and result.terminated)
        self.assertEqual(result.outcome, "win")
        self.assertAlmostEqual(result.reward, 278 / 2375)
        self.assertEqual(result.after.enemy_hp, 1)
        self.assertEqual(result.after.raw_full_hp[1], 1)
        self.assertEqual([(event.amount, event.source) for event in result.hp_events],
                         [(277, "hp_micro"), (1, "terminal_settlement")])
        self.assertEqual(result.hp_events[1].proof["variant"], "death_floor_one")
        self.assertFalse(result.hp_events[1].proof["observed_zero"])
        disabled, _ = record(before, after, enabled=False)
        self.assertTrue(disabled.terminal_hp_incomplete)
        self.assertIsNone(disabled.reward)

    def test_new_public_a_can_lead_internal_clock_for_same_window_floor_one(self):
        before, after = fixture(initial=(2470, 79), changes={6: (2470, 1)})
        after["slots"][1].update(animation_a=60502, animation_internal_id=5103, animation_elapsed_seconds=.95,
                                 animation_duration_seconds=1.1333333, hp=2375)
        result, _ = record(before, after)
        self.assertTrue(result.trainable and result.terminated)
        self.assertAlmostEqual(result.reward, 79 / 2375)
        self.assertEqual([(event.amount, event.source) for event in result.hp_events],
                         [(78, "hp_micro"), (1, "terminal_settlement")])
        proof = result.hp_events[1].proof
        self.assertEqual(proof["death_onset_evidence"], "public_animation_a_edge")
        self.assertEqual(proof["after_clock"]["internal_id"], 5103)
        self.assertEqual(proof["after_clock"]["elapsed_s"], .95)
        self.assertIsNone(proof["onset_estimate_at"])
        self.assertEqual(result.after.raw_full_hp[1], 2375)
        self.assertEqual(result.after.enemy_hp, 1)
        disabled, _ = record(before, after, enabled=False)
        self.assertTrue(disabled.terminal_hp_incomplete)

    def test_new_public_a_also_supports_same_window_full_refill_without_inventing_phase(self):
        before, after = fixture()
        after["slots"][1].update(animation_a=60502, animation_internal_id=5103, animation_elapsed_seconds=.95,
                                 animation_duration_seconds=1.1333333)
        result, _ = record(before, after)
        self.assertTrue(result.trainable and result.terminated)
        self.assertAlmostEqual(result.reward, 14 / 2375)
        self.assertEqual([(event.amount, event.source) for event in result.hp_events],
                         [(14, "terminal_settlement"), (2375, "terminal_reset_settlement")])
        self.assertEqual(result.hp_events[0].proof["death_onset_evidence"], "public_animation_a_edge")
        self.assertIsNone(result.hp_events[0].proof["onset_estimate_at"])

    def test_public_a_floor_requires_actual_new_a_and_current_damage_to_one(self):
        for variant in ("b_only", "no_damage", "a_read_error", "prior_a_unknown"):
            with self.subTest(variant=variant):
                before, after = fixture(initial=(2470, 1) if variant == "no_damage" else (2470, 79),
                                        changes={6: (2470, 1)})
                after["slots"][1].update(animation_a=60502, animation_internal_id=5103, animation_elapsed_seconds=.95,
                                         animation_duration_seconds=1.1333333)
                if variant == "b_only": after["slots"][1].update(animation_a=5103, animation_b=60502)
                if variant == "a_read_error": after["slots"][1]["read_errors"] = {"animation_a": "unreadable"}
                if variant == "prior_a_unknown": before["slots"][1].pop("animation_a")
                result, _ = record(before, after)
                self.assertFalse(any(event.source == "terminal_settlement" for event in result.hp_events))
                if variant != "b_only": self.assertTrue(result.terminal_hp_incomplete)

    def test_hp_one_without_new_death_or_same_window_damage_cannot_settle(self):
        before, after = fixture(initial=(2470, 278), changes={6: (2470, 1)})
        after["slots"][1].update(animation_internal_id=5103, animation_elapsed_seconds=.95)
        result, _ = record(before, after)
        self.assertFalse(result.terminated)
        self.assertAlmostEqual(result.reward, 277 / 2375)
        self.assertFalse(any(event.source == "terminal_settlement" for event in result.hp_events))
        before, after = fixture(initial=(2470, 1), changes={6: (2470, 1)})
        result, _ = record(before, after)
        self.assertTrue(result.terminal_hp_incomplete)
        self.assertIsNone(result.reward)

    def test_death_floor_greater_than_one_is_not_the_verified_mechanism(self):
        before, after = fixture(initial=(2470, 278), changes={6: (2470, 2)})
        result, _ = record(before, after)
        self.assertTrue(result.terminal_hp_incomplete)
        self.assertIsNone(result.reward)

    def test_prior_window_observed_loss_is_not_reissued_when_death_clock_arrives_next_window(self):
        first, middle, last = fixture(initial=(2470, 278), changes={6: (2470, 1)}, include_later=True)
        middle["slots"][1].update(animation_internal_id=5103, animation_elapsed_seconds=.95)
        first_result, recorder = record(first, middle)
        self.assertFalse(first_result.terminated)
        self.assertAlmostEqual(first_result.reward, 277 / 2375)
        last_frame = CombatFrame.from_sample(last, episode_id="terminal_measurement", mode="combat")
        terminal = recorder.record(action(first_result.after), last_frame)
        self.assertTrue(terminal.trainable and terminal.terminated)
        self.assertAlmostEqual(terminal.reward, 1 / 2375)
        self.assertAlmostEqual(first_result.reward + terminal.reward, 278 / 2375)
        self.assertEqual(len(terminal.hp_events), 1)
        self.assertEqual(terminal.hp_events[0].proof["variant"], "death_floor_one_previous_window")
        self.assertTrue(terminal.hp_events[0].proof["observed_damage_already_recorded"])
        self.assertEqual(terminal.hp_events[0].proof["previously_recorded_transition"], first_result.transition_id)

    def test_prior_window_floor_evidence_requires_consumed_same_episode_prefix(self):
        _first, middle, last = fixture(initial=(2470, 278), changes={6: (2470, 1)}, include_later=True)
        middle["slots"][1].update(animation_internal_id=5103, animation_elapsed_seconds=.95)
        result, _ = record(middle, last)
        self.assertTrue(result.terminal_hp_incomplete)
        self.assertIsNone(result.reward)

    def test_prior_window_floor_cannot_cross_intervening_heal_or_old_onset(self):
        variants = (({6: (2470, 1), 15: (2470, 2), 16: (2470, 1)}, .0333332),
                    ({3: (2470, 1)}, 0.))
        for changes, elapsed in variants:
            with self.subTest(changes=changes):
                first, middle, last = fixture(initial=(2470, 278), changes=changes, include_later=True)
                middle["slots"][1].update(animation_internal_id=5103, animation_elapsed_seconds=.95)
                last["slots"][1]["animation_elapsed_seconds"] = elapsed
                first_result, recorder = record(first, middle)
                last_frame = CombatFrame.from_sample(last, episode_id="terminal_measurement", mode="combat")
                terminal = recorder.record(action(first_result.after), last_frame)
                self.assertTrue(terminal.terminal_hp_incomplete)
                self.assertIsNone(terminal.reward)

    def test_normal_heal_without_death_never_becomes_damage(self):
        before, after = fixture()
        after["slots"][1].update(animation_internal_id=5103, animation_elapsed_seconds=.95)
        result, _ = record(before, after)
        self.assertTrue(result.trainable)
        self.assertFalse(result.terminated)
        self.assertEqual(result.reward, 0)
        self.assertEqual(result.hp_events[0].source, "hp_micro")

    def test_invalid_internal_clock_without_independent_public_a_cannot_settle(self):
        mutations = {
            "before_missing": lambda before, after: before["slots"][1].update(animation_clock_observed=False),
            "before_invalid_duration": lambda before, after: before["slots"][1].update(animation_duration_seconds=0),
            "current_missing": lambda before, after: after["slots"][1].update(animation_clock_observed=False, animation_a=60502),
            "current_clock_status": lambda before, after: after["slots"][1].update(animation_clock_status="unreliable", animation_a=60502),
            "old_phase": lambda before, after: after["slots"][1].update(animation_elapsed_seconds=.1),
            "phase_after_duration": lambda before, after: after["slots"][1].update(animation_elapsed_seconds=7, animation_a=60502),
            "negative_phase": lambda before, after: after["slots"][1].update(animation_elapsed_seconds=-1, animation_a=60502),
            "changed_speed": lambda before, after: after["slots"][1].update(animation_speed=2),
            "boolean_speed": lambda before, after: after["slots"][1].update(animation_speed=True),
            "unknown_speed": lambda before, after: before["slots"][1].update(animation_speed=None),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                before, after = fixture()
                mutate(before, after)
                if after["slots"][1].get("animation_a") == 60502:
                    # This test exercises internal-clock evidence only. A
                    # separately observed new public A now has its own proof.
                    after["slots"][1]["read_errors"] = {"animation_a": "fixture_no_independent_a_proof"}
                result, _ = record(before, after)
                self.assertTrue(result.terminal_hp_incomplete)
                self.assertIsNone(result.reward)
                self.assertFalse(any(event.source == "terminal_settlement" for event in result.hp_events))

    def test_noncombat_maintenance_cannot_use_mechanism(self):
        result, _ = record(*fixture(), mode="maintenance_live")
        self.assertTrue(result.terminal_hp_incomplete)
        self.assertFalse(result.trainable)

    def test_refill_before_current_window_does_not_authorize_later_death_settlement(self):
        result, _ = record(*fixture(changes={1: (2470, 2375)}))
        self.assertTrue(result.terminal_hp_incomplete)
        self.assertIsNone(result.reward)
        self.assertEqual(result.hp_events, ())

    def test_preexisting_death_is_not_a_living_episode_baseline(self):
        before, after = fixture()
        before["slots"][1].update(animation_internal_id=60502)
        with self.assertRaisesRegex(TrajectoryError, "living"):
            record(before, after)

    def test_death_onset_must_also_agree_with_refill_micro_edge(self):
        before, after = fixture()
        # Within 50ms + 1/30s, but too old for this specific 25-30ms refill.
        after["slots"][1]["animation_elapsed_seconds"] = .08
        result, _ = record(before, after)
        self.assertTrue(result.terminal_hp_incomplete)
        self.assertIsNone(result.reward)

    def test_two_independent_settlements_preserve_each_actor_and_simultaneous_outcome(self):
        before, after = fixture(initial=(10, 14), changes={6: (2470, 2375)})
        after["slots"][0].update(animation_internal_id=60502, animation_elapsed_seconds=.0333332,
                                 animation_duration_seconds=6.0)
        result, _ = record(before, after)
        self.assertTrue(result.trainable and result.terminated)
        self.assertEqual(result.outcome, "simultaneous_death")
        self.assertAlmostEqual(result.reward, 14 / 2375 - 10 / 2470)
        self.assertEqual([(event.actor, event.amount) for event in result.hp_events if event.source == "terminal_settlement"],
                         [("self", 10), ("enemy", 14)])

    def test_partial_or_multiple_heals_are_ambiguous_and_stay_incomplete(self):
        for changes in ({6: (2470, 2000)}, {5: (2470, 20), 6: (2470, 2375)}):
            with self.subTest(changes=changes):
                result, _ = record(*fixture(changes=changes))
                self.assertTrue(result.terminal_hp_incomplete)
                self.assertIsNone(result.reward)

    def test_new_life_damage_is_preserved_but_excluded_from_previous_terminal_reward(self):
        result, _ = record(*fixture(changes={6: (2470, 2375), 7: (2470, 2300)}))
        self.assertAlmostEqual(result.reward, 14 / 2375)
        self.assertEqual((result.hp_events[-1].amount, result.hp_events[-1].scope), (75, "post_terminal"))

    def test_actual_damage_before_refill_and_effective_remaining_damage_sum_once(self):
        result, _ = record(*fixture(initial=(2470, 100), changes={5: (2470, 14), 6: (2470, 2375)}))
        self.assertAlmostEqual(result.reward, 100 / 2375)
        self.assertEqual([(event.amount, event.source) for event in result.hp_events if event.kind == "damage"],
                         [(86, "hp_micro"), (14, "terminal_settlement")])

    def test_invalid_window_identity_or_gap_cannot_be_repaired(self):
        mutations = {
            "gap": lambda row: row["hp_micro"].update(max_gap_s=.03),
            "outside": lambda row: row["hp_micro"]["events"][0].update(at=.01),
            "identity": lambda row: row["hp_micro"]["events"][0].update(identity=99),
            "max_hp": lambda row: row["hp_micro"]["events"][0].update(max_hp=2400),
            "incomplete": lambda row: row["hp_micro"].update(complete=False),
            "window": lambda row: row["hp_micro"].update(from_at=.01),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                before, after = fixture()
                mutate(after)
                result, _ = record(before, after)
                self.assertFalse(result.trainable)
                self.assertIsNone(result.reward)
                self.assertTrue(result.interruption_reason.startswith("hp_micro_"))
                self.assertFalse(any(event.source == "terminal_settlement" for event in result.hp_events))


if __name__ == "__main__":
    unittest.main()
