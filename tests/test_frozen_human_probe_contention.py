"""Between-tick checks must not park the next human combat read behind a press."""
import threading
from types import SimpleNamespace

import pytest

from pvpbot2.input_runtime import InputRuntime
from pvpbot2.live_io import LiveSampler
from pvpbot2.local_game import LocalGame
from tests.test_input_runtime import FakeBackend, FakeLock


def _frozen_game():
    game = LocalGame.__new__(LocalGame)
    game.stopped = threading.Event()
    game.control_period_s = 1 / 30
    game.sampler = SimpleNamespace(mode="combat", track_human_dispatch=True, human_handoff=True)
    game.maintenance = SimpleNamespace(input=SimpleNamespace(inputs_permitted=False, held_snapshot={}))
    game._execution_probe_lock_skips = 0
    game.runtime = InputRuntime(FakeBackend(), exclusive_lock=FakeLock(), full_tactics=True)
    game.runtime._enabled = game.runtime.backend.enabled = True
    return game


def test_input_owner_busy_skips_probe_without_consuming_request():
    game = _frozen_game()
    runtime = game.runtime
    entered, resume = threading.Event(), threading.Event()
    runtime._guard_reset_execution.wait = {"request_id": "pending"}

    def dispatch():
        with runtime._state_lock:
            entered.set()
            resume.wait(3)
            runtime._key("press", "light", "offline")

    worker = threading.Thread(target=dispatch)
    worker.start()
    try:
        assert entered.wait(1)
        assert runtime.try_execution_pending() is None
        assert not game._guard_execution_pending()
        assert worker.is_alive()
    finally:
        resume.set()
        worker.join(3)
    assert not worker.is_alive()
    assert game._guard_execution_pending()
    snapshot = game._input_snapshot()
    assert snapshot["snapshot_timing"]["execution_probe_lock_skips"] == 1
    assert snapshot["held"] == ["light"]
    assert snapshot["guard_reset_light"] == {"request_id": "pending"}
    assert "execution_probe_lock_skips" not in game._input_snapshot()["snapshot_timing"]


@pytest.mark.parametrize("field", ["_guard_reset_execution", "_stop_light_execution"])
def test_probe_keeps_request_and_ownership_guards(field):
    game = _frozen_game()
    runtime = game.runtime
    assert not game._guard_execution_pending()
    getattr(runtime, field).wait = {}
    assert game._guard_execution_pending()
    game.maintenance.input.inputs_permitted = True
    assert not game._guard_execution_pending()
    game.maintenance.input.inputs_permitted = False
    runtime._enabled = False
    assert not game._guard_execution_pending()
    runtime._enabled = True
    runtime.fault_reason = "input_failure"
    assert not game._guard_execution_pending()
    runtime.fault_reason = None
    runtime._halt.set()
    assert not game._guard_execution_pending()
    runtime._halt.clear()
    game.sampler.mode = "maintenance"
    assert not game._guard_execution_pending()
    game.sampler.mode = "combat"
    game.stopped.set()
    assert not game._guard_execution_pending()


@pytest.mark.parametrize("flag", ["track_human_dispatch", "human_handoff"])
def test_nonhuman_and_nonhandoff_keep_full_snapshot(flag, monkeypatch):
    game = _frozen_game()
    setattr(game.sampler, flag, False)
    monkeypatch.setattr(game.runtime, "try_execution_pending", lambda: pytest.fail("frozen only"))
    game.runtime._stop_light_execution.wait = {"request_id": "pending"}
    assert game._guard_execution_pending()


def test_busy_poll_retries_same_cycle_without_primary_delay(tmp_path, monkeypatch):
    game = _frozen_game()
    now, proofs = [0.], []
    sampler = game.sampler = LiveSampler(tmp_path, hp_micro=False, period_s=1 / 30,
        input_snapshot=game._input_snapshot, execution_pending=game._guard_execution_pending,
        execution_observer=proofs.append)
    sampler.human_handoff = sampler.track_human_dispatch = True
    sampler.mode = "combat"
    sampler.latest = dict(sequence=8, read_ended=0., external_gap=False)
    sampler.execution_log_writer = SimpleNamespace(check=lambda: None, enqueue=lambda *a, **kw: None)
    game.runtime._stop_light_execution.wait = {"request_id": "light"}
    statuses = iter([None, True, False])
    monkeypatch.setattr(game.runtime, "try_execution_pending", lambda: next(statuses))
    monkeypatch.setattr(sampler, "_read_slots", lambda _: [{"valid": True}] * 2)

    def advance(dt):
        now[0] += dt

    sampler._wait_with_execution_proofs(None, .018, clock=lambda: now[0], sleeper=advance)
    assert now[0] == pytest.approx(.018)
    assert len(proofs) == 1 and proofs[0]["monotonic"] == pytest.approx(.010)
    assert proofs[0]["input"]["snapshot_timing"]["execution_probe_lock_skips"] == 1
    assert proofs[0]["execution_only"] and not proofs[0]["trainable"]
    assert sampler.latest["sequence"] == 8 and sampler.rows == 0
