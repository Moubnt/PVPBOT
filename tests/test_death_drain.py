"""Pure original-life accounting and controlled terminal boundaries for D."""
from copy import deepcopy
from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile
import unittest

from pvpbot2.trajectory import (CombatFrame, DeathBoundaryConfig, DrainProof, RewardConfig,
                               SampledAction, TrajectoryError, TrajectoryRecorder)
from tests.test_trajectory import action
from tests.test_trajectory_micro import history, sample, frame
from tests.test_terminal_settlement import fixture


COVERAGE = "fixture_verified_light_roll_walk"


def frames(changes=None, *, initial=(100, 100)):
    source = history(changes, initial=initial)
    return [frame(sample(source, through, previous, number=index))
            for index, (through, previous) in enumerate(((.011, None), (.061, .011), (.111, .061), (.161, .111)))]


def recorder(first, *, reward=None, max_tail_s=20., output=None):
    ledger = TrajectoryRecorder(reward=reward, max_gap_s=.075, output=output,
                               death_boundary=DeathBoundaryConfig(mode="drain_original_lives", max_tail_s=max_tail_s,
                                                                  threat_coverage_id=COVERAGE))
    ledger.begin_episode(first, policy_version="p1")
    return ledger


def proof(after, actors=("enemy",)):
    return DrainProof("fixture_boundary:" + after.sample_id, after.episode_id, after.sampled_at,
                      {"learner": "input_log:release:host", "partner": "input_log:release:peer"},
                      {actor: "sample_log:death_exit:" + actor for actor in actors},
                      COVERAGE, "sample_log:known_threats_clear", sample_id=after.sample_id)


class DeathDrainTests(unittest.TestCase):
    def test_d_mode_requires_explicit_coverage_and_has_finite_fault_bound(self):
        self.assertEqual(DeathBoundaryConfig().mode, "first_death")
        for kwargs in ({"mode": "drain_original_lives"}, {"mode": "unknown"},
                       {"max_tail_s": float("inf")}, {"max_tail_s": 0}, {"threat_coverage_id": " "}):
            with self.assertRaises(ValueError):
                DeathBoundaryConfig(**kwargs)

    def test_first_death_keeps_original_sample_and_waits_for_real_final_proof(self):
        rows = frames({5: (100, 0), 6: (100, 100)}, initial=(100, 14))
        ledger = recorder(rows[0], reward=RewardConfig(win_bonus=2))
        attack = action(rows[0], chosen=(0, 0, 2))
        first = ledger.record(attack, rows[1])
        self.assertIs(first.action, attack)
        self.assertEqual(first.action.log_probability, -.7)
        self.assertAlmostEqual(first.reward, .14)
        self.assertTrue(first.trainable and ledger.draining)
        self.assertFalse(first.terminated or first.truncated or ledger.closed)
        self.assertEqual(first.newly_dead, (False, True))
        self.assertEqual(first.dead_latched, (False, True))
        self.assertEqual(first.effective_original_life_hp, (100, 0))
        self.assertEqual(rows[1].enemy_hp, 100)
        self.assertEqual(first.boundary_pending, "death")
        self.assertEqual(first.round_phase, "death_draining")
        self.assertIsNone(first.outcome)
        tail = ledger.record(action(rows[1], maintenance=True), rows[2])
        self.assertEqual(tail.reward, 0)
        self.assertEqual(tail.newly_dead, (False, False))
        self.assertFalse(tail.terminated)
        final = ledger.record(action(rows[2], maintenance=True), rows[3], drain_proof=proof(rows[3]))
        self.assertTrue(final.trainable and final.terminated and ledger.closed)
        self.assertFalse(final.truncated or ledger.draining)
        self.assertEqual(final.reward, 2)
        self.assertEqual(final.outcome, "win")
        self.assertEqual(final.round_phase, "closed")
        self.assertIsNone(final.boundary_pending)
        self.assertEqual(final.drain_proof_id, proof(rows[3]).proof_id)
        self.assertEqual(ledger.original_life_active, (True, False))
        with self.assertRaises(TrajectoryError):
            ledger.record(action(rows[3], maintenance=True), rows[3], drain_proof=proof(rows[3]))

    def test_survivor_tail_damage_counts_but_refilled_enemy_new_life_damage_does_not(self):
        rows = frames({5: (100, 0), 6: (100, 100), 15: (60, 80), 25: (60, 70)}, initial=(100, 14))
        ledger = recorder(rows[0])
        first = ledger.record(action(rows[0]), rows[1])
        tail = ledger.record(action(rows[1], maintenance=True), rows[2])
        self.assertAlmostEqual(first.reward, .14)
        self.assertAlmostEqual(tail.reward, -.4)
        self.assertEqual([(event.actor, event.amount, event.scope) for event in tail.hp_events],
                         [("self", 40, "combat"), ("enemy", 20, "post_terminal")])
        final = ledger.record(action(rows[2], maintenance=True), rows[3], drain_proof=proof(rows[3]))
        self.assertEqual(final.reward, 0)
        self.assertEqual(final.hp_events[0].scope, "post_terminal")
        self.assertEqual(final.effective_original_life_hp, (60, 0))
        self.assertEqual(final.after.enemy_hp, 70)

    def test_delayed_second_death_is_one_final_simultaneous_outcome_and_bonus(self):
        rows = frames({5: (100, 0), 6: (100, 100), 15: (0, 90), 16: (100, 90), 25: (95, 0)}, initial=(100, 14))
        ledger = recorder(rows[0], reward=RewardConfig(win_bonus=20, loss_bonus=-20, simultaneous_death_bonus=-.3))
        first = ledger.record(action(rows[0]), rows[1])
        second = ledger.record(action(rows[1], maintenance=True), rows[2])
        final = ledger.record(action(rows[2], maintenance=True), rows[3], drain_proof=proof(rows[3], ("self", "enemy")))
        self.assertEqual([transition.terminated for transition in (first, second, final)], [False, False, True])
        self.assertEqual(second.newly_dead, (True, False))
        self.assertEqual(second.dead_latched, (True, True))
        self.assertAlmostEqual(second.reward, -1)
        self.assertIsNone(second.outcome)
        self.assertAlmostEqual(final.reward, -.3)
        self.assertEqual(final.outcome, "simultaneous_death")
        self.assertEqual(final.newly_dead, (False, False))
        self.assertTrue(all(event.scope == "post_terminal" for event in final.hp_events))

    def test_self_first_death_does_not_hide_surviving_enemys_later_damage(self):
        rows = frames({5: (0, 100), 6: (100, 100), 15: (90, 60)}, initial=(20, 100))
        ledger = recorder(rows[0])
        first = ledger.record(action(rows[0]), rows[1])
        tail = ledger.record(action(rows[1], maintenance=True), rows[2])
        self.assertAlmostEqual(first.reward, -.2)
        self.assertAlmostEqual(tail.reward, .4)
        final = ledger.record(action(rows[2], maintenance=True), rows[3], drain_proof=proof(rows[3], ("self",)))
        self.assertEqual(final.outcome, "loss")

    def test_survivor_healing_does_not_reward_or_end_life_but_later_loss_counts(self):
        rows = frames({5: (60, 0), 6: (60, 100), 15: (100, 100), 25: (50, 100)}, initial=(100, 14))
        ledger = recorder(rows[0])
        first = ledger.record(action(rows[0]), rows[1])
        healed = ledger.record(action(rows[1], maintenance=True), rows[2])
        final = ledger.record(action(rows[2], maintenance=True), rows[3], drain_proof=proof(rows[3]))
        self.assertAlmostEqual(first.reward, -.26)
        self.assertEqual(healed.reward, 0)
        self.assertAlmostEqual(final.reward, -.5)
        self.assertEqual(final.dead_latched, (False, True))

    def test_entire_tail_requires_saved_unique_none_and_cannot_relabel_none_indices(self):
        rows = frames({5: (100, 0), 6: (100, 100)})
        variants = [action(rows[1]), action(rows[1], chosen=(0, 0, 1)),
                    SampledAction("wrong_none", rows[1].sample_id, rows[1].sampled_at + .001,
                                  (0, 0, 1), 0., (True,) + (False,) * 8 + (True, False, False) + (False, True, False, False),
                                  "p1", none_indices=(0, 0, 1))]
        for chosen in variants:
            with self.subTest(action=chosen.action_id):
                ledger = recorder(rows[0])
                ledger.record(action(rows[0]), rows[1])
                result = ledger.record(chosen, rows[2])
                self.assertFalse(result.trainable)
                self.assertEqual(result.interruption_reason, "death_drain_requires_saved_unique_none_mask")
                self.assertIs(result.action, chosen)
                self.assertIsNone(result.reward)

    def test_gap_in_tail_interrupts_with_unresolved_death_and_no_terminal_bonus(self):
        rows = frames({5: (100, 0), 6: (100, 100), 15: (60, 100)})
        ledger = recorder(rows[0], reward=RewardConfig(win_bonus=2))
        ledger.record(action(rows[0]), rows[1])
        result = ledger.record(action(rows[1], maintenance=True), replace(rows[2], external_gap=True))
        self.assertFalse(result.trainable or result.terminated)
        self.assertTrue(result.truncated and ledger.closed)
        self.assertEqual(result.boundary_kind, "external_interrupt")
        self.assertIsNone(result.reward)
        self.assertIsNone(result.outcome)
        self.assertEqual(result.boundary_pending, "death")

    def test_unique_none_does_not_accept_an_incompatible_saved_probability(self):
        rows = frames({5: (100, 0), 6: (100, 100)})
        ledger = recorder(rows[0])
        ledger.record(action(rows[0]), rows[1])
        chosen = replace(action(rows[1], maintenance=True), log_probability=-.3)
        result = ledger.record(chosen, rows[2])
        self.assertFalse(result.trainable)
        self.assertEqual(result.interruption_reason, "death_drain_unique_none_probability_mismatch")
        self.assertEqual(result.action.log_probability, -.3)

    def test_dead_actor_raw_chain_identity_and_micro_gaps_are_still_checked(self):
        source = history({5: (100, 0), 6: (100, 100), 15: (100, 90)})
        first, dead = frame(sample(source, .011, None, number=0)), frame(sample(source))
        mutations = {
            "identity": lambda micro: micro["events"][0].update(identity=999),
            "chain": lambda micro: micro["events"][0].update(old=99),
            "gap": lambda micro: micro.update(max_gap_s=.03),
            "duplicate": lambda micro: micro["events"].append(deepcopy(micro["events"][0])),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                ledger = recorder(first)
                ledger.record(action(first), dead)
                row = sample(source, .111, .061, number=2)
                mutate(row["hp_micro"])
                result = ledger.record(action(dead, maintenance=True), frame(row))
                self.assertFalse(result.trainable)
                self.assertTrue(result.interruption_reason.startswith("hp_micro_"))

    def test_proof_must_match_current_episode_observation_pair_deaths_and_coverage(self):
        rows = frames({5: (100, 0), 6: (100, 100)})
        good = proof(rows[2])
        bad = [replace(good, episode_id="old_episode"), replace(good, sample_id=rows[1].sample_id),
               replace(good, observed_through=rows[1].sampled_at), replace(good, observed_through=rows[3].sampled_at),
               replace(good, input_quiet_proofs={"host": "only_one"}), replace(good, death_complete_proofs={}),
               replace(good, death_complete_proofs={"self": "wrong_death"}),
               replace(good, threat_coverage_id="unknown_effects"), replace(good, threat_clear_proof_id=""),
               replace(good, proof_id="")]
        for index, candidate in enumerate(bad):
            with self.subTest(index=index):
                ledger = recorder(rows[0])
                ledger.record(action(rows[0]), rows[1])
                result = ledger.record(action(rows[1], maintenance=True), rows[2], drain_proof=candidate)
                self.assertFalse(result.trainable or result.terminated)
                self.assertTrue(result.interruption_reason.startswith("drain_proof_"))
                self.assertIsNone(result.outcome)

    def test_proof_covering_only_first_death_cannot_close_same_step_second_death(self):
        rows = frames({5: (100, 0), 6: (100, 100), 15: (0, 100)})
        ledger = recorder(rows[0])
        ledger.record(action(rows[0]), rows[1])
        result = ledger.record(action(rows[1], maintenance=True), rows[2], drain_proof=proof(rows[2]))
        self.assertEqual(result.interruption_reason, "drain_proof_death_instances_incomplete")
        self.assertEqual(result.dead_latched, (True, True))
        self.assertIsNone(result.reward)

    def test_proof_is_not_a_way_to_end_an_undead_round_or_bypass_default_mode(self):
        rows = frames()
        result = recorder(rows[0]).record(action(rows[0]), rows[1], drain_proof=proof(rows[1]))
        self.assertEqual(result.interruption_reason, "drain_proof_without_observed_death")
        legacy = TrajectoryRecorder()
        legacy.begin_episode(rows[0], policy_version="p1")
        result = legacy.record(action(rows[0]), rows[1], drain_proof=proof(rows[1]))
        self.assertEqual(result.interruption_reason, "drain_proof_requires_drain_mode")

    def test_tail_deadline_is_a_fault_not_a_win_or_time_limit(self):
        rows = frames({5: (100, 0), 6: (100, 100)})
        ledger = recorder(rows[0], max_tail_s=.06)
        ledger.record(action(rows[0]), rows[1])
        self.assertTrue(ledger.record(action(rows[1], maintenance=True), rows[2]).trainable)
        result = ledger.record(action(rows[2], maintenance=True), rows[3], drain_proof=proof(rows[3]))
        self.assertEqual(result.interruption_reason, "death_drain_timeout")
        self.assertEqual(result.boundary_kind, "external_interrupt")
        self.assertFalse(result.terminated)
        self.assertIsNone(result.reward)

    def test_time_limit_during_death_drain_does_not_hide_second_death(self):
        rows = frames({5: (100, 0), 6: (100, 100), 15: (0, 100)})
        ledger = recorder(rows[0])
        first = ledger.record(action(rows[0]), rows[1], boundary="time_limit")
        self.assertFalse(first.terminated or first.truncated)
        second = ledger.record(action(rows[1], maintenance=True), rows[2], boundary="time_limit")
        self.assertFalse(second.terminated or second.truncated)
        final = ledger.record(action(rows[2], maintenance=True), rows[3], boundary="time_limit",
                              drain_proof=proof(rows[3], ("self", "enemy")))
        self.assertTrue(final.terminated)
        self.assertFalse(final.truncated)
        self.assertEqual(final.outcome, "simultaneous_death")

    def test_alive_time_limit_preserves_existing_explicit_boundary_contract(self):
        rows = frames({5: (100, 80)})
        result = recorder(rows[0]).record(action(rows[0]), rows[1], boundary="time_limit")
        self.assertTrue(result.trainable and result.truncated)
        self.assertFalse(result.terminated)
        self.assertAlmostEqual(result.reward, .2)
        self.assertIsNone(result.boundary_pending)

    def test_reset_and_maintenance_cannot_start_inside_death_tail(self):
        rows = frames({5: (100, 0), 6: (100, 100)})
        for mode in ("reset", "maintenance_live"):
            ledger = recorder(rows[0])
            ledger.record(action(rows[0]), rows[1])
            with self.assertRaises(TrajectoryError):
                ledger.observe_reset(replace(rows[2], mode="reset"))
            result = ledger.record(action(rows[1], maintenance=True), replace(rows[2], mode=mode))
            self.assertFalse(result.trainable)
            self.assertIsNone(result.reward)

    def test_verified_floor_and_refill_paths_are_reused_but_stale_death_is_not_incomplete_again(self):
        for changes in ({6: (2470, 2375)}, {6: (2470, 1), 15: (2470, 2375)}):
            with self.subTest(changes=changes):
                raw = fixture(changes=changes, include_later=True)
                rows = [CombatFrame.from_sample(row, episode_id="D_mod", mode="combat") for row in raw]
                ledger = recorder(rows[0], reward=RewardConfig(verified_mod_terminal_settlement=True, mechanism_id="fixture_mod"))
                first = ledger.record(action(rows[0]), rows[1])
                self.assertTrue(first.trainable)
                self.assertFalse(first.terminated)
                self.assertAlmostEqual(first.reward, 14 / 2375)
                final = ledger.record(action(rows[1], maintenance=True), rows[2], drain_proof=proof(rows[2]))
                self.assertTrue(final.trainable and final.terminated)
                self.assertFalse(final.terminal_hp_incomplete)
                self.assertEqual(final.reward, 0)
                self.assertFalse(any(event.source == "terminal_settlement" for event in final.hp_events))

    def test_missing_terminal_hp_in_d_is_unresolved_interrupt_not_a_win(self):
        source = history({5: (100, 100)}, initial=(100, 7))
        first = frame(sample(source, .011, None, number=0))
        ledger = recorder(first)
        result = ledger.record(action(first), frame(sample(source, death=1)))
        self.assertTrue(result.terminal_hp_incomplete)
        self.assertFalse(result.trainable or result.terminated)
        self.assertTrue(result.truncated)
        self.assertEqual(result.boundary_kind, "external_interrupt")
        self.assertIsNone(result.outcome)
        self.assertEqual(result.dead_latched, (False, True))

    def test_proof_maps_are_snapshotted_and_baseline_saves_explicit_mode(self):
        rows = frames({5: (100, 0), 6: (100, 100)})
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "ledger.jsonl"
            ledger = recorder(rows[0], output=output)
            ledger.record(action(rows[0]), rows[1])
            quiet = {"host": "release1", "peer": "release2"}
            final_proof = replace(proof(rows[2]), input_quiet_proofs=quiet)
            quiet.clear()
            result = ledger.record(action(rows[1], maintenance=True), rows[2], drain_proof=final_proof)
            final_proof.input_quiet_proofs.clear()
            saved = [json.loads(line) for line in output.read_text(encoding="utf8").splitlines()]
            self.assertEqual(saved[0]["death_boundary_config"]["mode"], "drain_original_lives")
            self.assertEqual(saved[-1]["drain_proof"]["input_quiet_proofs"], {"host": "release1", "peer": "release2"})
            self.assertEqual(result.drain_proof.input_quiet_proofs, {"host": "release1", "peer": "release2"})
            self.assertTrue(result.terminated)

    def test_only_new_episode_clears_original_life_latches_and_terminal_state(self):
        rows = frames({5: (100, 0), 6: (100, 100)})
        ledger = recorder(rows[0])
        ledger.record(action(rows[0]), rows[1])
        with self.assertRaises(TrajectoryError):
            ledger.begin_episode(replace(rows[2], episode_id="next_round"), policy_version="p2")
        ledger.record(action(rows[1], maintenance=True), rows[2], drain_proof=proof(rows[2]))
        ledger.observe_reset(replace(rows[3], mode="reset"))
        self.assertEqual(ledger.dead_latched, (False, True))
        new = replace(rows[3], episode_id="next_round", sample_id="next_round:baseline")
        ledger.begin_episode(new, policy_version="p2")
        self.assertEqual(ledger.dead_latched, (False, False))
        self.assertEqual(ledger.original_life_active, (True, True))
        self.assertIsNone(ledger.first_death_at)
        self.assertIsNone(ledger.first_death_sample_id)
        self.assertIsNone(ledger.boundary_pending)


if __name__ == "__main__":
    unittest.main()
