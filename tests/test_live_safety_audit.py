"""Fake-only lifecycle concurrency checks; no game access, keys or optimization."""
from contextlib import ExitStack
from collections import defaultdict
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from pvpbot2.live_env import LiveBackend
from pvpbot2.local_game import LocalGame
from pvpbot2.input_runtime import InputRuntime
from pvpbot2.trajectory import CombatFrame, SampledAction, TrajectoryRecorder
from tests.test_input_runtime import FakeBackend, FakeLock


REAL_THREAD = threading.Thread


class FakeRuntime:
    def __init__(self, _backend, *, emergency_release, **_kwargs):
        self.emergency_release = emergency_release
        self.fault_reason = None

    def pause_policy(self):
        if self.fault_reason:
            raise RuntimeError("stopped")

    def request_stop(self, reason):
        self.fault_reason = reason
        self.emergency_release()

    def snapshot(self):
        return {"enabled": False, "fault_reason": self.fault_reason}

    def maintenance_call(self, callback):
        if self.fault_reason:
            raise RuntimeError("stopped")
        return callback()


class DormantMaintenanceThread:
    """Own no real worker: this test exercises only input ownership handoff."""
    def __init__(self, **_kwargs): pass
    def start(self): pass
    def is_alive(self): return False
    def join(self, timeout=None): pass


class StuckPump:
    def __init__(self): self.joined = False
    def join(self, timeout=None): self.joined = True
    def is_alive(self): return True


class LiveSafetyAuditTests(unittest.TestCase):
    def test_both_legacy_maintenance_entries_use_injected_focus_and_obey_disabled_gate(self):
        from pvpbot.control.hard_rules import HardRuleController

        class FocusProbe(RuntimeError): pass

        for operation in ("acquire_correct_lock", "use_reset_items"):
            with self.subTest(operation=operation):
                inputs = SimpleNamespace(inputs_permitted=True)
                guarded_focus = Mock(side_effect=FocusProbe("guard reached before any game IO"))
                with patch("pvpbot.control.hard_rules.HardRuleInput", return_value=inputs), \
                     patch("pvpbot.control.hard_rules.focus_game_window") as unguarded_focus:
                    control = HardRuleController(object(), focus_callback=guarded_focus)
                    with self.assertRaises(FocusProbe):
                        getattr(control, operation)()
                    guarded_focus.assert_called_once_with(move_cursor=True, settle_s=.05)
                    unguarded_focus.assert_not_called()
                    guarded_focus.reset_mock()
                    inputs.inputs_permitted = False
                    with self.assertRaisesRegex(RuntimeError, "inputs disabled"):
                        getattr(control, operation)()
                    guarded_focus.assert_not_called()
                    unguarded_focus.assert_not_called()

    def test_runtime_maintenance_enable_is_ordered_before_stop_release_and_cannot_repeat(self):
        events = []
        runtime = InputRuntime(FakeBackend(), exclusive_lock=FakeLock(), heartbeat_timeout_s=2,
                               emergency_release=lambda: events.append("maintenance_disabled"))
        runtime.start()
        self.addCleanup(runtime.close)
        runtime.pause_policy()
        entered, complete, stopped = threading.Event(), threading.Event(), threading.Event()

        def handoff():
            entered.set()
            if not complete.wait(1): raise RuntimeError("test callback timeout")
            events.append("maintenance_enabled")

        worker = REAL_THREAD(target=lambda: runtime.maintenance_call(handoff))
        worker.start()
        self.assertTrue(entered.wait(1))
        stopper = REAL_THREAD(target=lambda: (runtime.request_stop("test_stop"), stopped.set()))
        stopper.start()
        self.assertFalse(stopped.wait(.03))
        complete.set()
        worker.join(1)
        stopper.join(1)
        self.assertTrue(stopped.is_set())
        self.assertEqual(events[-2:], ["maintenance_enabled", "maintenance_disabled"])
        with self.assertRaises(RuntimeError):
            runtime.maintenance_call(lambda: events.append("unsafe_enable"))
        self.assertNotIn("unsafe_enable", events)

    def test_stop_cannot_be_followed_by_maintenance_reenable(self):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            events = []
            inputs = SimpleNamespace(
                disable_inputs=lambda: events.append("disable"),
                enable_inputs=lambda: events.append("enable"))
            reader = SimpleNamespace(close=lambda: None)
            stack.enter_context(patch("pvpbot.memory.elden_ring.EldenRingMemoryReader", return_value=reader))
            stack.enter_context(patch("pvpbot.control.hard_rules.HardRuleController", return_value=SimpleNamespace(input=inputs)))
            stack.enter_context(patch("pvpbot2.maintenance_input.MaintenanceInputAudit", return_value=Mock()))
            stack.enter_context(patch("pvpbot2.local_game.LegacyInputBackend.from_toml", return_value=object()))
            stack.enter_context(patch("pvpbot2.local_game.InputRuntime", FakeRuntime))
            stack.enter_context(patch("pvpbot2.local_game.LiveSampler", return_value=SimpleNamespace(mode="idle")))
            game = LocalGame(Path(directory), Path(directory) / "run", capture=False)
            game.owned = True
            paused, continue_transfer, stopped = threading.Event(), threading.Event(), threading.Event()
            errors = []
            original_pause = game.pause

            def suspended_pause():
                original_pause()
                paused.set()
                if not continue_transfer.wait(1): raise RuntimeError("test handoff timeout")

            game.pause = suspended_pause

            def start_maintenance():
                try: game.start_maintenance("focus")
                except BaseException as exc: errors.append(exc)

            def stop():
                game.stop("simulated_partner_failure")
                events.append("stop_returned")
                stopped.set()

            with patch("pvpbot2.local_game.threading.Thread", DormantMaintenanceThread):
                starter = REAL_THREAD(target=start_maintenance)
                starter.start()
                self.assertTrue(paused.wait(1))
                stopper = REAL_THREAD(target=stop)
                stopper.start()
                # Without a transfer lock, stop finishes at the unsafe gap.
                # With a lock it waits until ownership handoff is complete.
                stopped.wait(.03)
                continue_transfer.set()
                starter.join(1)
                stopper.join(1)
            game.events.close()
            self.assertFalse(starter.is_alive() or stopper.is_alive())
            self.assertTrue(stopped.is_set())
            self.assertTrue(all(isinstance(exc, RuntimeError) for exc in errors), errors)
            self.assertNotIn("enable", events[events.index("stop_returned") + 1:])

    def test_pump_join_timeout_keeps_reference_and_refuses_new_boundary(self):
        backend = LiveBackend.__new__(LiveBackend)
        backend.pump_thread = stuck = StuckPump()
        backend.pump_stop = threading.Event()
        backend.pump_error = None
        backend.local = SimpleNamespace(stop=Mock())
        with self.assertRaises(RuntimeError):
            backend._stop_pump()
        self.assertTrue(stuck.joined)
        self.assertTrue(backend.pump_stop.is_set())
        self.assertIs(backend.pump_thread, stuck)

    def test_final_hp_edge_is_persisted_before_paired_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            backend = LiveBackend.__new__(LiveBackend)
            backend.output = Path(directory)
            backend.active, backend.sample = True, None
            backend.stage, backend.policy_version, backend.episode_id = "P0_attack", 3, "episode"
            backend.step_count, backend.deadline = 0, 3
            backend.episodes, backend.dead_slots = [], set()
            backend.episode_stats = defaultdict(int, damage_dealt=0, damage_taken=0)
            backend.ledger = TrajectoryRecorder(output=Path(directory) / "transitions.jsonl")
            backend.ledger.begin_episode(CombatFrame("episode:0", "episode", 0, 100, 20, 100, 100), policy_version=3)
            mask = tuple(index in (0, 9, 12) for index in range(16))
            backend.sample = SampledAction("action", "episode:0", .01, (0, 0, 0), 0, mask, 3)
            row = {"sequence": 1, "read_ended": .05, "external_gap": False,
                   "slots": [{"valid": True, "hp": 100, "max_hp": 100, "sample_ended": .05,
                              "position_x": 0, "position_z": 0, "animation_a": 0},
                             {"valid": True, "hp": 0, "max_hp": 100, "sample_ended": .05,
                              "position_x": 1, "position_z": 0, "animation_a": 60502}]}
            calls = []

            def pause():
                persisted = (Path(directory) / "transitions.jsonl").read_text()
                self.assertIn('"reward": 0.2', persisted)
                self.assertIn('"terminated": true', persisted)
                calls.append("pause")

            backend.local = SimpleNamespace(runtime=SimpleNamespace(submit=lambda _request: calls.append("submit")), pause=pause)
            backend.partner = SimpleNamespace(command=lambda _mode: calls.append("remote_idle") or 1,
                                               reached=lambda *_args: True)
            backend._tick = lambda **_kwargs: row
            backend._frame = lambda _row: SimpleNamespace(sample_id="episode:1")
            backend._wait = lambda condition, _timeout: self.assertTrue(condition())
            backend._start_pump = lambda: None
            backend.emit = lambda *_args, **_kwargs: None
            result = backend.step((0, 0, 0))
            self.assertAlmostEqual(result.reward, .2)
            self.assertTrue(result.terminated and result.boundary_closed)
            self.assertTrue(backend.need_reset)
            self.assertEqual(backend.dead_slots, {1})
            self.assertEqual(calls, ["submit", "pause", "remote_idle"])


if __name__ == "__main__":
    unittest.main()
