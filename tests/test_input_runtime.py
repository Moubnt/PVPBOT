import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import unittest
import uuid

from pvpbot2.input_runtime import (ActionRequest, ControlBusyError, InputRuntime,
                                    ScriptKeyRequest, WindowsControlMutex)


class FakeLock:
    abandoned = False

    def __init__(self):
        self.acquired = False

    def acquire(self):
        if self.acquired:
            raise ControlBusyError("already acquired")
        self.acquired = True

    def close(self):
        self.acquired = False


class FakeBackend:
    def __init__(self):
        self._held = set()
        self.enabled = False
        self.events = []
        self.lock = threading.RLock()

    @property
    def held(self):
        with self.lock:
            return frozenset(self._held)

    def press(self, key):
        with self.lock:
            if not self.enabled:
                raise RuntimeError("disabled")
            self._held.add(key)
            self.events.append(("press", key, time.perf_counter()))

    def release(self, key):
        with self.lock:
            self._held.discard(key)
            self.events.append(("release", key, time.perf_counter()))

    def release_all(self):
        with self.lock:
            for key in tuple(self._held):
                self.release(key)

    def disable(self):
        with self.lock:
            self.enabled = False
            self.release_all()

    def enable(self):
        with self.lock:
            self.enabled = True


def until(predicate, timeout=1.0):
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if predicate():
            return
        time.sleep(0.002)
    raise AssertionError("condition did not become true")


class InputRuntimeTests(unittest.TestCase):
    def make_runtime(self, **kwargs):
        self.backend = FakeBackend()
        self.runtime = InputRuntime(self.backend, exclusive_lock=FakeLock(), **kwargs)
        self.runtime.start()
        self.addCleanup(self.runtime.close)
        return self.runtime

    def test_same_request_forward_diagonal_is_held_before_light_or_heavy_press(self):
        # User's A -> WA + attack case, plus changes which must release S/D.
        # Observe the backend at attack press, not merely the requested label.
        class PressSnapshotBackend(FakeBackend):
            def __init__(self):
                super().__init__()
                self.attack_press_holds = []

            def press(self, key):
                if key in ("light", "heavy"):
                    self.attack_press_holds.append((key, self.held))
                super().press(key)

        for initial, target, expected in ((2, 5, {"w", "a"}),
                                          (2, 1, {"w"}),
                                          (3, 8, {"w", "d"}),
                                          (7, 5, {"w", "a"})):
            for tactic in (2, 3, 4):
                with self.subTest(initial=initial, target=target, tactic=tactic):
                    backend = PressSnapshotBackend()
                    runtime = InputRuntime(backend, exclusive_lock=FakeLock(),
                                           full_tactics=True, heartbeat_timeout_s=1)
                    runtime.start()
                    try:
                        runtime.submit(ActionRequest("before", direction=initial, sprint=1))
                        until(lambda: "space" in backend.held)
                        runtime.submit(ActionRequest("attack", direction=target, sprint=0, tactic=tactic))
                        until(lambda: bool(backend.attack_press_holds))
                        key, held = backend.attack_press_holds[0]
                        self.assertEqual(key, "light" if tactic == 2 else "heavy")
                        self.assertEqual(set(held) & {"w", "a", "s", "d"}, expected)
                        self.assertIn("space", held)
                        audit = runtime.drain_audit()
                        press = next(e for e in audit if e["event"] == "key_event"
                                     and e["request_id"] == "attack"
                                     and e["operation"] == "press" and e["key"] == key)
                        self.assertEqual(set(press["held_after"]) & {"w", "a", "s", "d"}, expected)
                    finally:
                        runtime.close()

    def test_running_roll_releases_space_before_reversing_and_preserves_sample(self):
        runtime = self.make_runtime(heartbeat_timeout_s=1)
        runtime.submit(ActionRequest("run", direction=1, sprint=1))
        until(lambda: self.backend.held == {"w", "space"})
        roll = ActionRequest("roll", direction=3, sprint=1, tactic=1, sampled_log_prob=-1.23)
        before = time.perf_counter()
        runtime.submit(roll)
        self.assertLess(time.perf_counter() - before, 0.02)
        until(lambda: self.backend.held == {"s"} and not runtime.snapshot()["pending"])
        audit = runtime.drain_audit()
        keys = [e for e in audit if e["event"] == "key_event" and e["request_id"] == "roll"]
        self.assertEqual((keys[0]["operation"], keys[0]["key"]), ("release", "space"))
        self.assertEqual([(e["operation"], e["key"]) for e in keys[-2:]],
                         [("press", "space"), ("release", "space")])
        self.assertGreaterEqual(keys[-2]["monotonic"] - keys[0]["monotonic"], 0.009)
        sampled = [e["request"] for e in audit if e["event"] == "action_sampled" and e["request"]["request_id"] == "roll"]
        self.assertEqual(sampled[0]["sprint"], 1)
        self.assertEqual(sampled[0]["sampled_log_prob"], -1.23)
        self.assertTrue(any(e["event"] == "sprint_arbitrated" for e in audit))

    def test_stationary_new_hold_defers_but_existing_hold_and_release_survive(self):
        runtime = self.make_runtime(heartbeat_timeout_s=1)
        runtime.submit(ActionRequest("stationary", direction=0, sprint=1, sampled_log_prob=-.8))
        audit = []
        def dispatched():
            audit.extend(runtime.drain_audit())
            return any(e['event'] == 'action_dispatched' for e in audit)
        until(dispatched)
        self.assertFalse(self.backend.held)
        self.assertTrue(any(e.get("result") == "deferred_without_direction" for e in audit))
        sampled = next(e['request'] for e in audit if e['event'] == 'action_sampled')
        self.assertEqual((sampled['direction'], sampled['sprint'], sampled['sampled_log_prob']), (0, 1, -.8))
        runtime.submit(ActionRequest("moving", direction=1, sprint=1))
        until(lambda: self.backend.held == {"w", "space"})
        runtime.submit(ActionRequest("keep_existing", direction=0, sprint=1))
        until(lambda: self.backend.held == {"space"})
        runtime.submit(ActionRequest("release", direction=0, sprint=2))
        until(lambda: not self.backend.held)
        self.assertEqual(sum(op == "press" and key == "space" for op, key, _ in self.backend.events), 1)

    def test_none_direction_releases_wasd_and_none_tactic_submits_no_new_pulse(self):
        runtime = self.make_runtime(heartbeat_timeout_s=1)
        runtime.submit(ActionRequest("move", direction=5))
        until(lambda: self.backend.held == {"w", "a"})
        runtime.submit(ActionRequest("wait", direction=0, tactic=0))
        until(lambda: not self.backend.held)
        self.assertFalse(any(key in ("light", "heavy", "space") for _, key, _ in self.backend.events))

    def test_heartbeat_failure_cancels_future_press_and_releases_current_hold(self):
        runtime = self.make_runtime(heartbeat_timeout_s=0.05, retap_gap_s=0.15)
        runtime.submit(ActionRequest("run", direction=1, sprint=1))
        until(lambda: self.backend.held == {"w", "space"})
        runtime.submit(ActionRequest("roll", direction=3, tactic=1))
        until(lambda: runtime.snapshot()["fault_reason"] is not None)
        self.assertEqual(runtime.fault_reason, "input_heartbeat_expired")
        self.assertFalse(self.backend.held)
        time.sleep(0.16)
        self.assertFalse(self.backend.held)
        self.assertEqual(sum(op == "press" and key == "space" for op, key, _ in self.backend.events), 1)
        with self.assertRaises(RuntimeError):
            runtime.submit(ActionRequest("too-late", direction=1))

    def test_lease_revocation_stops_maintenance_owner_too(self):
        lease_valid = [True]
        maintenance_disabled = threading.Event()
        runtime = self.make_runtime(heartbeat_timeout_s=1,
                                    lease_status=lambda: (lease_valid[0], "revoked", 0),
                                    emergency_release=maintenance_disabled.set)
        maintenance_disabled.clear()  # startup also neutralizes maintenance keys
        runtime.pause_policy()
        lease_valid[0] = False
        until(maintenance_disabled.is_set)
        self.assertEqual(runtime.fault_reason, "control_lease_invalid:revoked")
        self.assertFalse(self.backend.enabled)

    def test_long_pulse_does_not_block_sampler_and_pause_cancels_it(self):
        runtime = self.make_runtime(tap_s=0.20, heartbeat_timeout_s=1)
        runtime.submit(ActionRequest("heavy", tactic=3))
        until(lambda: "heavy" in self.backend.held)
        started = time.perf_counter()
        runtime.submit(ActionRequest("move-during-heavy", direction=4))
        self.assertLess(time.perf_counter() - started, 0.02)
        until(lambda: "d" in self.backend.held)
        runtime.pause_policy()
        self.assertFalse(self.backend.held)
        self.assertTrue(runtime.exclusive_lock.acquired)
        with self.assertRaises(RuntimeError):
            runtime.submit(ActionRequest("paused", direction=1))
        runtime.resume_policy()
        runtime.submit(ActionRequest("new", direction=2))
        until(lambda: self.backend.held == {"a"})
        time.sleep(0.22)
        self.assertEqual(self.backend.held, {"a"})

    def test_close_without_acquiring_mutex_never_touches_physical_backend(self):
        backend = FakeBackend()
        backend.enable()
        backend.press("w")
        runtime = InputRuntime(backend, exclusive_lock=FakeLock())
        runtime.close()
        self.assertEqual(backend.held, {"w"})

    def test_request_stop_from_worker_releases_keys_but_retains_mutex_until_close(self):
        runtime = self.make_runtime(heartbeat_timeout_s=1)
        runtime.submit(ActionRequest("move", direction=1))
        until(lambda: self.backend.held == {"w"})
        stop_thread = threading.Thread(target=runtime.request_stop)
        stop_thread.start()
        stop_thread.join(timeout=1)
        self.assertFalse(stop_thread.is_alive())
        self.assertFalse(self.backend.held)
        self.assertTrue(runtime.exclusive_lock.acquired)
        runtime.close()
        self.assertFalse(runtime.exclusive_lock.acquired)

    def test_duplicate_pending_tactic_is_audited_without_relabeling(self):
        runtime = self.make_runtime(tap_s=0.08, heartbeat_timeout_s=1)
        runtime.submit(ActionRequest("light-1", tactic=2))
        until(lambda: "light" in self.backend.held)
        runtime.submit(ActionRequest("light-2", tactic=2, sampled_log_prob=-2))
        until(lambda: len([e for e in runtime._audit if e["event"] == "action_dispatched"]) == 2)
        until(lambda: not self.backend.held)
        audit = runtime.drain_audit()
        self.assertEqual(sum(op == "press" and key == "light" for op, key, _ in self.backend.events), 1)
        self.assertTrue(any(e["event"] == "tactic_not_resubmitted" and e["request_id"] == "light-2" for e in audit))

    def test_script_heavy_hold_uses_shared_scheduler_and_request_duration(self):
        runtime = self.make_runtime(tap_s=0.02, retap_gap_s=0.01, heartbeat_timeout_s=1)
        runtime.submit_script_key(ScriptKeyRequest("script-heavy", "heavy", duration_s=0.08))
        until(lambda: "heavy" in self.backend.held)
        started = time.perf_counter()
        runtime.submit(ActionRequest("policy-move", direction=4))
        self.assertLess(time.perf_counter() - started, 0.02)
        until(lambda: "d" in self.backend.held)
        until(lambda: "heavy" not in self.backend.held, timeout=.5)
        events = [row for row in self.backend.events if row[1] == "heavy"]
        self.assertEqual([event[:2] for event in events], [("press", "heavy"), ("release", "heavy")])
        self.assertGreaterEqual(events[1][2] - events[0][2], .06)
        audit = runtime.drain_audit()
        self.assertTrue(any(e["event"] == "script_key_submitted" and e["request"]["request_id"] == "script-heavy"
                            for e in audit))
        self.assertTrue(any(e["event"] == "script_key_dispatched" and e["key"] == "heavy" for e in audit))

    def test_script_jump_and_crouch_are_taps_and_validation_is_bounded(self):
        runtime = self.make_runtime(tap_s=0.02, heartbeat_timeout_s=1)
        runtime.submit_script_key(ScriptKeyRequest("jump", "jump"))
        until(lambda: [operation for operation, key, _ in self.backend.events if key == "jump"]
              == ["press", "release"])
        runtime.submit_script_key(ScriptKeyRequest("crouch", "crouch", duration_s=.01))
        until(lambda: [operation for operation, key, _ in self.backend.events if key == "crouch"]
              == ["press", "release"])
        for key in ("jump", "crouch"):
            operations = [operation for operation, event_key, _ in self.backend.events if event_key == key]
            self.assertEqual(operations, ["press", "release"])
        with self.assertRaises(ValueError):
            ScriptKeyRequest("too-long-heavy", "heavy", duration_s=2.01).validate(runtime.tap_s)
        with self.assertRaises(ValueError):
            ScriptKeyRequest("not-a-tap", "jump", duration_s=.03).validate(runtime.tap_s)
        with self.assertRaises(ValueError):
            ScriptKeyRequest("bad", "light").validate(runtime.tap_s)

    def test_script_guard_is_a_tap_and_releases_through_the_shared_scheduler(self):
        runtime = self.make_runtime(tap_s=0.02, heartbeat_timeout_s=1)
        runtime.submit_script_key(ScriptKeyRequest("left-hand", "guard"))
        until(lambda: [operation for operation, key, _ in self.backend.events if key == "guard"]
              == ["press", "release"])
        guard_events = [event for event in self.backend.events if event[1] == "guard"]
        self.assertEqual([event[0] for event in guard_events], ["press", "release"])
        with self.assertRaises(ValueError):
            ScriptKeyRequest("not-a-tap", "guard", duration_s=.03).validate(runtime.tap_s)

    def test_script_retap_preserves_its_own_hold_duration(self):
        runtime = self.make_runtime(tap_s=0.02, retap_gap_s=0.01, heartbeat_timeout_s=1)
        self.backend.press("heavy")
        before = len(self.backend.events)
        runtime.submit_script_key(ScriptKeyRequest("retap-heavy", "heavy", duration_s=.07))
        until(lambda: len([event for event in self.backend.events[before:] if event[1] == "heavy"]) == 3)
        events = [event for event in self.backend.events[before:] if event[1] == "heavy"]
        self.assertEqual([event[0] for event in events], ["release", "press", "release"])
        self.assertGreaterEqual(events[-1][2] - events[-2][2], .05)

    def test_script_hold_is_released_by_stop(self):
        runtime = self.make_runtime(heartbeat_timeout_s=1)
        runtime.submit_script_key(ScriptKeyRequest("stop-heavy", "heavy", duration_s=.5))
        until(lambda: "heavy" in self.backend.held)
        runtime.request_stop("script_stop")
        self.assertEqual(runtime.fault_reason, "script_stop")
        self.assertFalse(self.backend.held)
        time.sleep(.06)
        self.assertFalse(self.backend.held)

    def test_script_long_hold_is_released_by_pause_and_stale_request_fails_closed(self):
        runtime = self.make_runtime(tap_s=0.02, heartbeat_timeout_s=1, max_queue_age_s=.02)
        runtime.submit_script_key(ScriptKeyRequest("pause-heavy", "heavy", duration_s=.5))
        until(lambda: "heavy" in self.backend.held)
        runtime.pause_policy("script-test")
        self.assertFalse(self.backend.held)
        time.sleep(.06)
        self.assertFalse(self.backend.held)
        runtime.resume_policy()
        runtime.submit_script_key(ScriptKeyRequest("stale-first", "heavy", duration_s=.5))
        until(lambda: "heavy" in self.backend.held)
        with runtime._cv:
            runtime._queue.append((ScriptKeyRequest("stale", "jump"), time.perf_counter() - .1,
                                   runtime._tactic_epoch))
            runtime._cv.notify_all()
        until(lambda: runtime.fault_reason == "stale_input_queue")
        self.assertFalse(self.backend.held)
        self.assertFalse(runtime.snapshot()["pending"])
        self.assertFalse(any(op == "press" and key == "jump" for op, key, _ in self.backend.events))

    def test_two_hand_left_uses_one_scheduler_e_light_light_e_order_and_excludes_policy(self):
        runtime = self.make_runtime(tap_s=.02, heartbeat_timeout_s=1)
        runtime.submit_script_key(ScriptKeyRequest("two-hand", "two_hand_left", lead_s=.03))
        with self.assertRaisesRegex(RuntimeError, "exclusively"):
            runtime.submit(ActionRequest("policy-during-chord", direction=1))
        with self.assertRaisesRegex(RuntimeError, "exclusively"):
            runtime.submit_script_key(ScriptKeyRequest("script-during-chord", "heavy", duration_s=.01))
        until(lambda: [operation for operation, key, _ in self.backend.events if key in ("e", "light")]
              == ["press", "press", "release", "release"], timeout=.5)
        events = [event for event in self.backend.events if event[1] in ("e", "light")]
        self.assertEqual([(event[0], event[1]) for event in events],
                         [("press", "e"), ("press", "light"), ("release", "light"), ("release", "e")])
        self.assertGreaterEqual(events[1][2] - events[0][2], .02)
        self.assertGreaterEqual(events[2][2] - events[1][2], .01)
        self.assertGreaterEqual(events[3][2], events[2][2])
        self.assertFalse(self.backend.held)
        self.assertTrue(runtime.exclusive_lock.acquired)
        audit = runtime.drain_audit()
        self.assertTrue(any(row["event"] == "two_hand_left_submitted" and row["lead_s"] == .03 for row in audit))
        self.assertTrue(any(row["event"] == "two_hand_left_complete" for row in audit))

    def test_two_hand_left_stop_releases_e_before_light_and_during_light(self):
        before_light = self.make_runtime(tap_s=.20, heartbeat_timeout_s=1)
        before_light.submit_script_key(ScriptKeyRequest("stop-before-light", "two_hand_left", lead_s=.05))
        until(lambda: self.backend.held == {"e"})
        before_light.request_stop("stop_before_light")
        self.assertFalse(self.backend.held)
        self.assertFalse(any(op == "press" and key == "light" for op, key, _ in self.backend.events))

        during_light = self.make_runtime(tap_s=.20, heartbeat_timeout_s=1)
        during_light.submit_script_key(ScriptKeyRequest("stop-during-light", "two_hand_left", lead_s=.01))
        until(lambda: self.backend.held == {"e", "light"})
        during_light.request_stop("stop_during_light")
        self.assertFalse(self.backend.held)
        released = {(key, op) for op, key, _ in self.backend.events if op == "release"}
        self.assertIn(("e", "release"), released)
        self.assertIn(("light", "release"), released)
        time.sleep(.06)
        self.assertFalse(self.backend.held)

    def test_two_hand_left_lease_revocation_releases_chord_and_validation_is_bounded(self):
        valid = [True]
        runtime = self.make_runtime(tap_s=.20, heartbeat_timeout_s=1,
                                    lease_status=lambda: (valid[0], "revoked", 0))
        runtime.submit_script_key(ScriptKeyRequest("lease-chord", "two_hand_left", lead_s=.01))
        until(lambda: self.backend.held == {"e", "light"})
        valid[0] = False
        until(lambda: runtime.fault_reason == "control_lease_invalid:revoked")
        self.assertFalse(self.backend.held)
        self.assertFalse(runtime.snapshot()["pending"])
        with self.assertRaises(ValueError):
            ScriptKeyRequest("bad-duration", "two_hand_left", duration_s=.01).validate(runtime.tap_s)
        with self.assertRaises(ValueError):
            ScriptKeyRequest("bad-lead", "two_hand_left", lead_s=.051).validate(runtime.tap_s)
        with self.assertRaises(ValueError):
            ScriptKeyRequest("bad-lead-other", "heavy", lead_s=.01).validate(runtime.tap_s)


    def test_two_hand_right_uses_physical_rmb_guard_chord_and_excludes_policy(self):
        runtime = self.make_runtime(tap_s=.02, heartbeat_timeout_s=1)
        runtime.submit_script_key(ScriptKeyRequest("two-hand-right", "two_hand_right", lead_s=.03))
        with self.assertRaisesRegex(RuntimeError, "exclusively"):
            runtime.submit(ActionRequest("policy-during-right-chord", direction=1))
        until(lambda: [operation for operation, key, _ in self.backend.events if key in ("e", "guard")]
              == ["press", "press", "release", "release"], timeout=.5)
        events = [event for event in self.backend.events if event[1] in ("e", "guard")]
        self.assertEqual([(event[0], event[1]) for event in events],
                         [("press", "e"), ("press", "guard"), ("release", "guard"), ("release", "e")])
        self.assertFalse(any(key == "light" for _, key, _ in self.backend.events))
        self.assertFalse(self.backend.held)
        audit = runtime.drain_audit()
        self.assertTrue(any(row["event"] == "two_hand_right_submitted"
                            and row["physical_trigger"] == "mouse_right" for row in audit))
        self.assertTrue(any(row["event"] == "two_hand_right_complete" for row in audit))

    def test_two_hand_right_stop_releases_e_and_physical_rmb_guard(self):
        runtime = self.make_runtime(tap_s=.20, heartbeat_timeout_s=1)
        runtime.submit_script_key(ScriptKeyRequest("stop-right", "two_hand_right", lead_s=.01))
        until(lambda: self.backend.held == {"e", "guard"})
        runtime.request_stop("stop_right_chord")
        self.assertFalse(self.backend.held)
        released = {(key, op) for op, key, _ in self.backend.events if op == "release"}
        self.assertIn(("e", "release"), released)
        self.assertIn(("guard", "release"), released)
        with self.assertRaises(ValueError):
            ScriptKeyRequest("bad-right-duration", "two_hand_right", duration_s=.01).validate(runtime.tap_s)
        with self.assertRaises(ValueError):
            ScriptKeyRequest("bad-right-lead", "two_hand_right", lead_s=.051).validate(runtime.tap_s)


@unittest.skipUnless(os.name == "nt", "requires actual Windows named mutex")
class WindowsMutexTests(unittest.TestCase):
    def test_real_second_process_refused_then_allowed_after_release(self):
        name = "Global\\PVPBOT2_TEST_" + uuid.uuid4().hex
        lock = WindowsControlMutex(name)
        child = (
            "import sys\n"
            "from pvpbot2.input_runtime import WindowsControlMutex,ControlBusyError\n"
            "m=WindowsControlMutex(sys.argv[1])\n"
            "try:\n m.acquire()\nexcept ControlBusyError:\n print('busy')\n"
            "else:\n print('acquired'); m.close()\n"
        )
        lock.acquire()
        try:
            # Also reject a second runtime on the exact same Windows thread.
            with self.assertRaises(ControlBusyError):
                WindowsControlMutex(name).acquire()
            denied = subprocess.run([sys.executable, "-c", child, name], capture_output=True,
                                    text=True, timeout=5, cwd=Path(__file__).resolve().parents[1])
            self.assertEqual(denied.returncode, 0, denied.stderr)
            self.assertEqual(denied.stdout.strip(), "busy")
        finally:
            lock.close()
        allowed = subprocess.run([sys.executable, "-c", child, name], capture_output=True,
                                 text=True, timeout=5, cwd=Path(__file__).resolve().parents[1])
        self.assertEqual(allowed.returncode, 0, allowed.stderr)
        self.assertEqual(allowed.stdout.strip(), "acquired")


if __name__ == "__main__":
    unittest.main()

