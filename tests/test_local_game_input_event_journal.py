"""Local input-audit IO stays off the fixed control tick (no game devices)."""
import json
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from pvpbot2.async_line_writer import LineWriterError
from pvpbot2.input_event_journal import InputEventJournal
from pvpbot2.local_game import LocalGame
from tests.test_async_line_writer import BlockedSink


def test_blocked_input_event_flush_does_not_delay_local_tick_enqueue(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "win32api", SimpleNamespace(GetAsyncKeyState=lambda _key: 0))
    sink = BlockedSink()
    game = LocalGame.__new__(LocalGame)
    game.root = tmp_path
    game.row = {"sequence": 0}
    game.death_seen = set()
    game.stopped = threading.Event()
    game.input_event_writer_error = None
    game.stop_reason = None
    game.on_failure = lambda _reason: None
    game.runtime = SimpleNamespace(heartbeat=lambda: None, drain_audit=lambda: [
        {"event_seq": 9, "monotonic": 11.25, "event": "key_event", "key": "light"}], fault_reason=None)
    game.audit = SimpleNamespace(drain_audit=lambda: [])
    fresh_at = time.perf_counter()
    row = {"sequence": 1, "read_ended": fresh_at, "external_gap": False,
           "slots": [{"valid": True, "animation_a": 0, "animation_b": 0},
                     {"valid": True, "animation_a": 0, "animation_b": 0}]}
    game.sampler = SimpleNamespace(wait_next=lambda _sequence: row)
    game.events = InputEventJournal(tmp_path / "input_events.jsonl", opener=lambda: sink)
    game.events.start()
    try:
        began = time.perf_counter()
        assert game.tick() is row
        assert time.perf_counter() - began < .2
        assert sink.entered.wait(1)
        timing = game.last_tick_timing
        assert timing["wait_next_seconds"] >= 0 and timing["heartbeat_seconds"] >= 0
        assert timing["audit_records_enqueued"] == 1
        assert timing["input_event_writer_last_enqueue"]["mode"] == "async_enqueue"
        assert timing["input_event_writer"]["enqueued"] == 1
    finally:
        sink.release.set()
    close = game.events.close()
    assert close["drain_complete"] and close["enqueued"] == close["flushed"] == 1
    assert json.loads(sink.lines[0])["monotonic"] == 11.25  # payload timestamp was not rewritten


def test_overflow_calls_fail_closed_release_and_peer_notification_without_join(tmp_path):
    sink = BlockedSink()
    calls = []
    game = LocalGame.__new__(LocalGame)
    game.input_event_writer_error = None
    game.stop_reason = None
    game.stopped = threading.Event()
    game.runtime = SimpleNamespace(request_stop=lambda reason: calls.append(("release", reason)))
    game.on_failure = lambda reason: calls.append(("peer", reason))
    game._emergency_release = lambda: calls.append(("fallback_release",))
    game.events = InputEventJournal(tmp_path / "input_events.jsonl", on_error=game._input_event_writer_failed,
                                    opener=lambda: sink)
    game.events.start(max_records=2)
    game.events.write('{"event":"one","monotonic":1.}\n')
    assert sink.entered.wait(1)
    game.events.write('{"event":"two","monotonic":2.}\n')
    with pytest.raises(LineWriterError, match="overflow"):
        game.events.write('{"event":"three","monotonic":3.}\n')
    assert game.stopped.is_set()
    assert game.input_event_writer_error == "input_event_writer:bounded_writer_queue_overflow"
    assert calls == [("release", game.input_event_writer_error), ("peer", game.input_event_writer_error)]
    sink.release.set()
    with pytest.raises(LineWriterError, match="overflow"):
        game.events.close()
    snapshot = game.events.snapshot()
    assert snapshot["enqueued"] == snapshot["written"] == snapshot["flushed"] == 2


def test_close_reports_complete_writer_proof_after_all_accepted_events(tmp_path):
    journal = InputEventJournal(tmp_path / "input_events.jsonl")
    journal.start()
    journal.write('{"monotonic":7.1,"event":"press"}\n')
    journal.write('{"monotonic":7.2,"event":"release"}\n')
    close = journal.close()
    assert close["drain_complete"]
    assert close["enqueued"] == close["written"] == close["flushed"] == 2
    rows = [json.loads(line) for line in (tmp_path / "input_events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows == [{"monotonic": 7.1, "event": "press"}, {"monotonic": 7.2, "event": "release"}]
