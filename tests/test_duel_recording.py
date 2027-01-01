"""Recorder-only tests with local synthetic data. No OS keys or game client."""
import gzip
import json
import threading
import time
from types import SimpleNamespace

import pytest

from pvpbot2 import duel_recording as rec


def start(tmp_path, notices):
    stats = dict(session="localtest", version=2223, manifest="test", started=time.time(),
                 stopped="duel_not_locked", released=True, frames=0)
    return rec.LocalRecording(tmp_path, stats, notices.append), stats


def push(writer, stats, count):
    stamp = time.perf_counter()
    slot = dict(hp=2612, name="DO_NOT_LOG", local_id=777, lock_target_handle=781,
                read_errors={"fail": "DO_NOT_LOG"}, position_x=1.25,
                action_modifier_flags="DO_NOT_LOG", animation_a=27032000)
    for i in range(count):
        row = dict(sequence=i, monotonic=stamp, read_ended=stamp+.001,
                   slots=[slot, dict(slot, hp=432)], input={"held": ["w", "DO_NOT_LOG"]})
        act = SimpleNamespace(decision_id=f"DO_NOT_LOG:a{i}", sampled_action=(0, 1, 2),
                              actual_mask=(True, False), sampled_at=stamp+.002,
                              log_probability=-2.)
        writer.frame(row, act, stamp+.003, 2, i==6)
        stats["frames"] += 1


def test_local_only_and_no_free_text(tmp_path):
    notices = []
    writer, stats = start(tmp_path, notices)
    push(writer, stats, 30)
    writer.key(dict(key="light", operation="press", monotonic=writer.origin+.006,
                    key_started_at=writer.origin+.005, request_id="DO_NOT_LOG:a5:2"))
    writer.key(dict(key="DO_NOT_LOG", operation="press"))
    stats["stopped"] = "exception containing DO_NOT_LOG"
    result = writer.finish(stats, [2612, 0])
    assert result["status"] == "saved" and notices[-1].startswith("已保存")
    assert result["bytes"] == writer.path.stat().st_size
    text = gzip.decompress(writer.path.read_bytes()).decode()
    assert not any(k in text for k in ["name", "handle", "local_id", "DO_NOT_LOG"])
    rows = [json.loads(line) for line in text.splitlines()]
    assert rows[1]["self"]["hp"] == 2612 and rows[1]["target"]["hp"] == 432
    assert rows[1]["slot"] == 2 and rows[7]["reset"] and rows[1]["held"] == ["w"]
    assert rows[-2]["action_index"] == 5 and rows[-2]["key"] == "light"
    assert rows[-1]["terminal_confirmed"] and rows[-1]["terminal_hp"] == [2612, 0]


@pytest.mark.parametrize("why", ["full", "low", "offline", "cap_during_write", "disk_during_write"])
def test_writer_failure_never_replaces_prior_data(tmp_path, monkeypatch, why):
    previous = tmp_path / "prior.jsonl.gz"
    previous.write_bytes(b"prior")
    if why == "full":
        monkeypatch.setattr(rec, "CAP_BYTES", 5)
    if why == "low":
        monkeypatch.setattr(rec.shutil, "disk_usage",
                            lambda p: SimpleNamespace(free=rec.RESERVE_BYTES))
    if why == "cap_during_write":
        monkeypatch.setattr(rec, "CAP_BYTES", 10)
    if why == "disk_during_write":
        samples = iter([rec.RESERVE_BYTES+10**8, rec.RESERVE_BYTES])
        monkeypatch.setattr(rec.shutil, "disk_usage", lambda p: SimpleNamespace(free=next(samples)))
    notices = []
    writer, stats = start(previous if why == "offline" else tmp_path, notices)
    push(writer, stats, 4)
    assert writer.finish(stats)["status"] == "incomplete"
    assert not writer.path.exists() and previous.read_bytes() == b"prior"
    assert notices[-1].startswith("记录未保存")


def test_slow_disk_overflow_is_bounded_and_incomplete(tmp_path, monkeypatch):
    gate = threading.Event()
    original = rec.LocalRecording._space

    def block(self, size):
        assert gate.wait(5)
        return original(self, size)

    monkeypatch.setattr(rec.LocalRecording, "_space", block)
    writer, stats = start(tmp_path, [])
    try:
        push(writer, stats, 900)
        assert writer.items.qsize() == 512 and writer.done.is_set()
    finally:
        gate.set()
    result = writer.finish(stats)
    assert result["status"] == "incomplete" and not writer.path.exists()


def test_empty_or_missing_last_frame_is_not_a_success(tmp_path):
    writer, stats = start(tmp_path, [])
    stats["frames"] = 1
    assert writer.finish(stats)["status"] == "incomplete"
    assert not writer.path.exists()
