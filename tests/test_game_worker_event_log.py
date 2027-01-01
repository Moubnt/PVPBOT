"""Worker event IO tests; fake combat/runtime and local temporary files only."""
import json
import subprocess
import sys
import time

import pytest

from pvpbot2.async_line_writer import LineWriterError
from scripts.game_worker import WorkerEventLog
from tests.test_async_line_writer import BlockedSink, Sink
from tests.test_game_worker_reactive import Harness


def test_blocked_event_disk_does_not_block_combat_submit_and_drains_in_order(tmp_path):
    sink = BlockedSink()
    log = WorkerEventLog(tmp_path / "events.jsonl", opener=lambda: sink, clock=lambda: 1.)
    log.writer.start()
    h = Harness()
    assert h.start("pressure")
    h.core.log = log
    first = dict(event="before_combat", monotonic=7., nested={"value": 1})
    log(first)
    try:
        assert sink.entered.wait(1)
        first["nested"]["value"] = 2
        began = time.perf_counter()
        h.tick(distance=1.2)
        assert time.perf_counter() - began < .2
        assert h.runtime.actions[-1].tactic == 2
        log(dict(event="after_combat", monotonic=0.))
        assert log.snapshot()["written"] == 0
    finally:
        sink.release.set()
    log.begin_shutdown()
    log.writer.close()
    rows = [json.loads(line) for line in sink.lines]
    assert [row["event"] for row in rows] == ["before_combat", "combat_transition", "after_combat"]
    assert rows[0] == dict(event="before_combat", monotonic=7., nested={"value": 1})
    assert rows[-1]["monotonic"] == 0.  # payload time is not the enqueue watermark
    final = log.snapshot()
    assert final["enqueued"] == final["written"] == final["flushed"] == 3
    assert final["drain_complete"] and final["rejected_events"] == 0


def test_overflow_stops_before_next_submit_and_does_not_block_shutdown(tmp_path):
    sink = BlockedSink()
    h = Harness()
    assert h.start("pressure")
    log = WorkerEventLog(tmp_path / "events.jsonl", opener=lambda: sink, max_records=2,
                         on_error=h.runtime.request_stop)
    log.writer.start()
    h.core.log = log
    log(dict(event="before_combat"))
    try:
        assert sink.entered.wait(1)
        h.tick(distance=1.2)
        submits = len(h.runtime.actions)
        with pytest.raises(LineWriterError, match="overflow"):
            h.tick(distance=1.2)
        assert len(h.runtime.actions) == submits
        assert h.runtime.snapshot()["enabled"] is False
        log.begin_shutdown()
        h.core.interrupt("event_writer_failed")
        h.core.finalize_stopped_maintenance(thread=None, controller=None, os_keys=[])
        assert h.core.should_stop and h.core.phase == "external_interrupt"
        assert h.runtime.snapshot()["held"] == [] and h.runtime.snapshot()["pending"] == {}
    finally:
        sink.release.set()
    with pytest.raises(LineWriterError, match="overflow"):
        log.writer.close()
    final = log.snapshot()
    assert final["enqueued"] == final["written"] == final["flushed"] == 2
    assert final["rejected_events"] == 3
    assert final["first_rejected_event"]["event"] == "combat_transition"
    assert final["last_rejected_event"]["event"] == "maintenance_shutdown_confirmed"
    assert [json.loads(line)["event"] for line in sink.lines] == ["before_combat", "combat_transition"]
    assert final["error"] == "bounded_writer_queue_overflow" and not final["drain_complete"]


def test_async_flush_error_is_visible_and_shutdown_logging_cannot_hide_release(tmp_path):
    class FailedFlush(Sink):
        def flush(self):
            raise OSError("fixture disk flush failed")

    sink = FailedFlush()
    h = Harness()
    log = WorkerEventLog(tmp_path / "events.jsonl", opener=lambda: sink, flush_each=True,
                         on_error=h.runtime.request_stop)
    log.writer.start()
    h.core.log = log
    h.core.event("combat_transition")
    assert log.writer.finished.wait(1)
    with pytest.raises(LineWriterError, match="fixture disk flush failed"):
        log.writer.check()
    log.begin_shutdown()
    h.core.interrupt("event_writer_failed")
    h.core.finalize_stopped_maintenance(thread=None, controller=None, os_keys=[])
    with pytest.raises(LineWriterError, match="fixture disk flush failed"):
        log.writer.close()
    final = log.snapshot()
    assert final["written"] == 1 and final["flushed"] == 0
    assert final["rejected_events"] == 2 and not final["drain_complete"]
    assert h.core.should_stop and h.runtime.snapshot()["enabled"] is False


def test_shutdown_timeout_preserves_unflushed_watermarks(tmp_path):
    sink = BlockedSink()
    log = WorkerEventLog(tmp_path / "events.jsonl", opener=lambda: sink)
    log.writer.start()
    log(dict(event="combat_transition"))
    assert sink.entered.wait(1)
    try:
        log.begin_shutdown()
        with pytest.raises(LineWriterError, match="close_timeout"):
            log.writer.close(timeout=.02)
        final = log.snapshot()
        assert final["enqueued"] == 1 and final["flushed"] == 0
        assert final["thread_alive"] and not final["drain_complete"]
    finally:
        sink.release.set()
        log.writer.thread.join(1)
    assert log.snapshot()["flushed"] == 1


def test_worker_help_still_constructs_without_game_io():
    code = """
import runpy, sys
sys.modules['win32api'] = None
sys.modules['pvpbot.memory.elden_ring'] = None
sys.argv = ['scripts/game_worker.py', '--help']
runpy.run_path('scripts/game_worker.py', run_name='__main__')
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert "--enable-reactive-opponents" in result.stdout
