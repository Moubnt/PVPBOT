import json
import struct
from types import SimpleNamespace
import pytest

from scripts.probe_animation_ring import capture_slot, decode_ring, main


LAYOUT = dict(buffer_offset=0x20, buffer_size=0xA8, indices_offset=0xA0,
              entry_count=10, entry_size=0x10, end_tolerance_s=.05)


def ring(read=8, write=0):
    rows = [(10000000, .1, .12, 3.) for _ in range(10)]
    rows[8] = (10202000, .3, .32, .833)
    rows[9] = (27033230, .1, .12, 1.8)
    return b"".join(struct.pack("<ifff", *row) for row in rows) + struct.pack("<II", write, read)


def reader(first, second, *, changed_identity=False):
    data = iter([first, second])
    identities = iter([(1, 2, 3), (1, 2, 4) if changed_identity else (1, 2, 3)])
    return SimpleNamespace(
        pm=SimpleNamespace(read_bytes=lambda address, size: next(data)),
        _read_time_act_identity=lambda slot: next(identities),
        read_field=lambda name, slot: 10202000 if name == "animation_a" else 27033230,
    )


def test_stable_two_entry_ring_is_preserved_without_policy_choice():
    raw = ring()
    out = capture_slot(reader(raw, raw), 1, LAYOUT,
                       dict(animation_a="animation_a", animation_b="animation_b"))
    assert out["stable_buffer_and_identity"] is True
    assert out["second"]["ring_distance"] == 2
    assert out["second"]["production_single_entry_index_rule"] is False
    assert [r["animation_id"] for r in out["second"]["entries"]
            if r["between_read_and_write_by_index_arithmetic"]] == [10202000, 27033230]
    assert out["selected_animation_id"] is None
    assert out["selected_phase_seconds"] is None
    assert out["second"]["raw_hex"] == raw.hex()


def test_mismatched_double_read_and_identity_are_not_claimed_stable():
    first, second = ring(), ring(7, 9)
    out = capture_slot(reader(first, second), 1, LAYOUT,
                       dict(animation_a="animation_a", animation_b="animation_b"))
    assert out["stable_buffer_and_identity"] is False
    assert out["first"]["raw_hex"] != out["second"]["raw_hex"]
    out = capture_slot(reader(first, first, changed_identity=True), 1, LAYOUT,
                       dict(animation_a="animation_a", animation_b="animation_b"))
    assert out["stable_buffer_and_identity"] is False


def test_invalid_indices_and_nonfinite_times_remain_diagnostics():
    raw = bytearray(ring(10, 11))
    struct.pack_into("<f", raw, 4, float("nan"))
    out = decode_ring(bytes(raw), LAYOUT)
    assert out["indices_in_range"] is False
    assert out["ring_distance"] is None
    assert out["entries"][0]["numeric_fields_valid"] is False
    json.dumps(out, allow_nan=False)
    assert decode_ring(b"short", LAYOUT)["decode_error"] == "incomplete_buffer"


def test_default_does_not_import_or_attach_memory_reader(tmp_path, monkeypatch):
    import builtins
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        assert not name.startswith("pvpbot.memory")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    assert main(["--output", str(tmp_path)]) == 0
    metadata = json.loads((tmp_path / "metadata.json").read_text())
    assert metadata["process_attached"] is False
    assert metadata["status"] == "static_only"
    assert not (tmp_path / "raw_ring.jsonl").exists()


def test_read_exception_closes_read_only_handle(tmp_path, monkeypatch):
    import builtins
    import scripts.probe_animation_ring as probe
    fake_reader = SimpleNamespace(pm=SimpleNamespace(process_handle=123, process_id=42))
    fake_reader.close = lambda: setattr(fake_reader.pm, "process_handle", None)
    fake_memory = SimpleNamespace(
        __file__=__file__, READ_ONLY_PROCESS_ACCESS=0x410,
        EldenRingMemoryReader=lambda **kwargs: fake_reader, PLAYER_FIELDS={},
    )
    original_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "pvpbot.memory":
            return SimpleNamespace(elden_ring=fake_memory)
        return original_import(name, *args, **kwargs)

    def fail_read(*args, **kwargs):
        raise OSError("fixture read failure")

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(probe, "layout_from", lambda module: LAYOUT)
    monkeypatch.setattr(probe, "capture_slot", fail_read)
    monkeypatch.setattr(probe, "ROOT", tmp_path)
    with pytest.raises(OSError, match="fixture read failure"):
        main(["--output", str(tmp_path / "probe"), "--seconds", "1"])
    assert fake_reader.pm.process_handle is None
    metadata = json.loads((tmp_path / "probe/metadata.json").read_text())
    assert metadata["status"] == "failed"
    assert metadata["handle_closed"] is True
