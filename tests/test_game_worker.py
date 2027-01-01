from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.game_worker import (COMMAND_SCHEMA, FrozenOpponent, StatusPublisher,
                                 StatusPublicationError, WorkerCore, atomic_json)


class FakeRuntime:
    def __init__(self):
        self.fault_reason = None
        self.calls = []

    def pause_policy(self, reason): self.calls.append(("pause", reason))
    def request_stop(self, reason): self.calls.append(("stop", reason))
    def resume_policy(self): self.calls.append(("resume",))
    def heartbeat(self): self.calls.append(("heartbeat",))
    def submit(self, action): self.calls.append(("submit", action))
    def snapshot(self): return {"pending": {}, "held": [], "fault_reason": self.fault_reason}


class WorkerCoreTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.runtime = FakeRuntime()
        self.events, self.launched, self.cancelled = [], [], []
        self.core = WorkerCore(run_id="run", node_id="peer", runtime=self.runtime,
                               launch_maintenance=lambda *args: self.launched.append(args),
                               cancel_maintenance=lambda: self.cancelled.append(True),
                               log=self.events.append, clock=lambda: self.now)
        self.seq = 0
        self.sample()

    def row(self, hp0=100, hp1=100, animation0=10000000, animation1=10000000):
        slots = [{"valid": True, "local_id": 11, "hp": hp0, "max_hp": 100,
                  "animation_a": animation0, "animation_b": animation0, "lock_target_handle": 22},
                 {"valid": True, "local_id": 22, "hp": hp1, "max_hp": 100,
                  "animation_a": animation1, "animation_b": animation1, "lock_target_handle": 11}]
        return {"sequence": self.seq, "read_ended": self.now, "interval_s": .05,
                "external_gap": False, "slots": slots}

    def sample(self, **kwargs):
        row = self.row(**kwargs)
        self.core.on_sample(row)
        self.seq += 1
        self.now += .05
        return row

    def command(self, seq, mode, round_id=0, **args):
        return {"schema": COMMAND_SCHEMA, "run_id": "run", "round_id": round_id,
                "command_seq": seq, "mode": mode, "args": args}

    def prepare(self, seq=1):
        self.core.handle_command(self.command(seq, "prepare"))
        self.core.maintenance_finished(seq, "prepare", {"success": True, "correct_lock": True,
                                                        "valid_pair": True, "death_animations_clear": True})

    def opponent(self):
        self.prepare()
        self.core.handle_command(self.command(2, "opponent", round_id=1, style="passive", duration_s=10))

    def test_duplicate_stale_and_wrong_run_commands_never_repeat_maintenance(self):
        command = self.command(1, "prepare")
        self.assertTrue(self.core.handle_command(command))
        self.assertFalse(self.core.handle_command(command))
        wrong = deepcopy(command)
        wrong.update(run_id="old", command_seq=20)
        self.assertFalse(self.core.handle_command(wrong))
        self.assertEqual(len(self.launched), 1)
        self.assertEqual(self.core.last_processed_seq, 1)

    def test_armed_opening_accepts_observed_mixed_hands_idle_and_rejects_other_idle(self):
        def armed_row(identity):
            row = self.row(animation0=identity, animation1=identity)
            for slot in row["slots"]:
                slot.update(sample_ended=self.now, animation_internal_id=identity,
                            animation_clock_observed=True, animation_elapsed_seconds=.1,
                            animation_duration_seconds=1.)
            row.update(input={"enabled": False, "held": [], "pending": {}},
                       hp_micro={"complete": True, "events": []})
            return row

        self.runtime.snapshot = lambda: {"enabled": False, "held": [], "pending": {}, "fault_reason": None}
        self.assertEqual(self.core._armed_observation_state(armed_row(2000000)), "idle")
        self.assertEqual(self.core._armed_observation_state(armed_row(12000000)), "idle")
        self.assertEqual(self.core._armed_observation_state(armed_row(12000001)), "invalid")
        self.assertEqual(self.core._armed_observation_state(armed_row(2000001)), "invalid")

    def test_final_quiet_accepts_observed_mixed_hands_idle_and_rejects_other_idle(self):
        row = self.row(animation0=2000000, animation1=2000000)
        for slot in row["slots"]:
            slot.update(animation_internal_id=2000000, animation_clock_observed=True,
                        animation_elapsed_seconds=.1, animation_duration_seconds=1.)
        self.core.latest = row
        self.assertEqual(self.core._close_observation_state(), "idle")
        for slot in self.core.latest["slots"]:
            slot.update(animation_a=12000000, animation_b=12000000, animation_internal_id=12000000)
        self.assertEqual(self.core._close_observation_state(), "idle")
        self.core.latest["slots"][1].update(animation_a=2000001, animation_b=2000001,
                                             animation_internal_id=2000001)
        self.assertEqual(self.core._close_observation_state(), "active")

    def test_reset_needs_actual_local_prepare_and_explicit_coordinator_barrier(self):
        self.core.handle_command(self.command(1, "reset", barrier_id="B0"))
        self.assertTrue(self.core.should_stop)
        self.assertEqual(self.launched, [])
        self.assertEqual(self.runtime.calls[-1][0], "stop")

    def test_successful_e3_cannot_be_reissued_in_same_round(self):
        self.prepare()
        command = self.command(2, "reset", barrier_id="B0")
        self.assertTrue(self.core.handle_command(command))
        self.core.maintenance_finished(2, "reset", {"success": True, "own_e3_cycle_complete": True,
                                                    "item_steps": ["E+1", "E+2", "E+3"],
                                                    "own_e3_animation_id": 50180})
        self.assertEqual(self.core.phase, "reset_ready")
        self.assertFalse(self.core.handle_command(command))
        self.core.handle_command(self.command(3, "reset", barrier_id="B0"))
        self.assertTrue(self.core.should_stop)
        self.assertEqual([call[0] for call in self.launched], ["prepare", "reset"])

    def test_terminal_damage_is_recorded_before_stopping_policy(self):
        self.opponent()
        self.sample(hp1=23)
        self.sample(hp1=0, animation1=60502)
        self.assertEqual(self.core.phase, "terminal")
        events = [event["event"] for event in self.events]
        self.assertEqual(events[-2:], ["combat_transition", "terminal_recorded"])
        self.assertEqual(self.events[-1]["terminal"]["enemy_damage"], 23)
        self.assertEqual(self.runtime.calls[-1][0], "pause")

    def test_hp_zero_before_death_animation_does_not_immediately_start_reset_preparation(self):
        self.opponent()
        self.sample(hp1=0)
        self.core.handle_command(self.command(3, "prepare", round_id=1))
        self.assertEqual(self.core.phase, "waiting_death")
        self.assertEqual(len(self.launched), 1)
        self.sample(hp1=100, animation1=60502)
        self.assertEqual(self.core.phase, "waiting_death")
        self.sample(hp1=100)
        self.assertEqual(self.core.phase, "preparing")
        self.assertEqual(len(self.launched), 2)

    def test_missing_sample_is_external_interruption_and_not_fictitious_short_transition(self):
        self.opponent()
        row = self.row(hp1=0)
        row["sequence"] += 2
        self.core.on_sample(row)
        self.assertEqual(self.core.phase, "external_interrupt")
        self.assertTrue(self.core.should_stop)
        self.assertFalse(any(e["event"] == "combat_transition" for e in self.events))
        self.assertEqual(self.events[-1]["last_trustworthy_sequence"], 0)

    def test_closed_maintenance_gap_is_logged_as_nontraining_without_stopping_refresh(self):
        self.core.handle_command(self.command(1, "prepare"))
        row = self.row()
        row.update(sequence=self.seq + 2, external_gap=True)
        self.core.on_sample(row)
        self.assertFalse(self.core.should_stop)
        self.assertEqual(self.core.phase, "preparing")
        self.assertEqual(self.events[-1]["event"], "noncombat_observation_gap")
        self.assertIs(self.events[-1]["trainable"], False)
        self.assertFalse(any(event["event"] == "combat_transition" for event in self.events))

    def test_status_never_contains_opponent_seed_or_future_attack_time(self):
        self.prepare()
        self.core.handle_command(self.command(2, "opponent", round_id=1, style="single_light",
                                              seed=93473, start_delay_range_s=[2, 3]))
        serialized = json.dumps(self.core.status([]))
        for forbidden in ("seed", "93473", "next_attack", "start_delay_range", "rng"):
            self.assertNotIn(forbidden, serialized)

    def test_stop_while_maintenance_active_retains_join_responsibility_in_main(self):
        self.core.handle_command(self.command(1, "prepare"))
        self.core.handle_command(self.command(2, "stop"))
        self.assertTrue(self.core.should_stop)
        self.assertEqual(self.core.phase, "stopping")
        self.assertEqual(self.runtime.calls[-1], ("stop", "coordinator_stop"))
        self.assertTrue(self.core.maintenance_active)

    def test_continuous_script_is_finite_and_blank_trial_has_no_actions(self):
        script = FrozenOpponent({"style": "continuous_light", "seed": 1,
                                 "start_delay_range_s": [0, 0], "interval_range_s": [.2, .2],
                                 "duration_s": 1, "tail_s": .5}, 0)
        self.assertTrue(script.step(0)[0])
        self.assertEqual(script.step(.5), (False, "draining"))
        self.assertEqual(script.step(1), (False, "complete"))
        blank = FrozenOpponent({"style": "single_light", "blank_probability": 1,
                                "start_delay_range_s": [0, 0]}, 0)
        self.assertFalse(blank.step(0)[0])
        self.assertFalse(blank.step(1)[0])

    def test_explicit_continuing_trial_retains_partial_hp_without_reset(self):
        self.prepare()
        self.sample(hp0=70, hp1=80)
        self.core.handle_command(self.command(2, "opponent", round_id=1, style="passive",
                                              duration_s=2.5, allow_partial_hp=True))
        self.assertEqual(self.core.phase, "opponent")
        self.assertEqual(self.core.round_id, 1)
        self.assertEqual(self.core.latest["slots"][0]["hp"], 70)
        self.assertFalse(any(call[0] == "reset" for call in self.launched))

    def test_partial_hp_flag_cannot_bypass_observed_death_reset(self):
        self.opponent()
        self.sample(hp1=0, animation1=60502)
        self.sample(hp0=80, hp1=100)
        self.core.handle_command(self.command(3, "prepare", round_id=1))
        self.core.maintenance_finished(3, "prepare", {"success": True, "correct_lock": True,
                                                     "valid_pair": True, "death_animations_clear": True})
        self.core.handle_command(self.command(4, "opponent", round_id=2, style="passive",
                                              allow_partial_hp=True))
        self.assertTrue(self.core.should_stop)
        self.assertEqual(self.core.error, "opponent_before_terminal_reset")

    def test_default_does_not_silently_enable_partial_hp_trials(self):
        self.prepare()
        self.sample(hp0=90)
        self.core.handle_command(self.command(2, "opponent", round_id=1, style="passive"))
        self.assertTrue(self.core.should_stop)
        self.assertEqual(self.core.error, "opponent_without_fresh_ready_baseline")

    def test_second_death_followup_is_latched_without_new_policy_action(self):
        self.opponent()
        self.sample(hp0=0, hp1=10, animation0=60502)
        before = len([c for c in self.runtime.calls if c[0] == "submit"])
        self.sample(hp0=0, hp1=0, animation0=60502, animation1=60502)
        self.assertEqual(self.core.terminal["dead_slots"], [0, 1])
        self.assertEqual(self.events[-1]["event"], "terminal_followup")
        self.assertEqual(self.events[-1]["enemy_damage"], 10)
        self.assertEqual(len([c for c in self.runtime.calls if c[0] == "submit"]), before)

    def test_idle_after_terminal_keeps_late_second_death_and_waits_for_its_animation(self):
        self.opponent()
        self.sample(hp0=0, hp1=10, animation0=60502)
        self.core.handle_command(self.command(3, "idle", round_id=1))
        self.assertEqual(self.core.phase, "terminal")
        self.sample(hp0=0, hp1=0)
        self.assertEqual(self.core.terminal["dead_slots"], [0, 1])
        self.assertEqual(self.events[-1]["event"], "terminal_followup")
        self.core.handle_command(self.command(4, "prepare", round_id=1))
        self.assertEqual(self.core.phase, "waiting_death")
        self.sample(hp0=0, hp1=0, animation1=60502)
        self.assertEqual(self.core.phase, "waiting_death")
        self.sample(hp0=0, hp1=0)
        self.assertEqual(self.core.phase, "preparing")


class StatusPublicationTests(unittest.TestCase):
    def test_busy_reader_preserves_old_status_and_next_tick_publishes_latest_without_sleep(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "status.json"
            atomic_json(path, {"sequence": 1})
            now = [0.0]
            events = []
            publisher = StatusPublisher(path, clock=lambda: now[0],
                                        event=lambda event, **data: events.append((event, data)))
            with patch("scripts.game_worker.os.replace", side_effect=PermissionError(13, "busy")) as replace:
                self.assertFalse(publisher.publish({"sequence": 2}))
                self.assertEqual(replace.call_count, 1)
            self.assertEqual(json.loads(path.read_text()), {"sequence": 1})
            self.assertEqual(list(Path(directory).glob("*.tmp")), [])
            now[0] = .05
            self.assertTrue(publisher.publish({"sequence": 3}))
            self.assertEqual(json.loads(path.read_text()), {"sequence": 3})
            self.assertEqual([e[0] for e in events], ["status_publication_deferred", "status_publication_recovered"])
            self.assertIsNone(publisher.failed_since)

    def test_persistent_busy_reader_fails_after_finite_budget(self):
        now = [0.0]
        calls = []
        def busy(path, payload):
            calls.append(payload)
            raise PermissionError(13, "busy")
        publisher = StatusPublisher(Path("status.json"), clock=lambda: now[0], write=busy)
        self.assertFalse(publisher.publish({"sequence": 1}))
        now[0] = .25
        self.assertFalse(publisher.publish({"sequence": 2}))
        now[0] = .301
        with self.assertRaisesRegex(StatusPublicationError, "status_publication_unavailable:.*attempts=3"):
            publisher.publish({"sequence": 3})
        self.assertEqual(len(calls), 3)

    def test_non_sharing_io_failure_is_not_silently_retried(self):
        def disk_full(path, payload):
            raise OSError(28, "disk full")
        publisher = StatusPublisher(Path("status.json"), write=disk_full)
        with self.assertRaisesRegex(OSError, "disk full"):
            publisher.publish({})


if __name__ == "__main__":
    unittest.main()
