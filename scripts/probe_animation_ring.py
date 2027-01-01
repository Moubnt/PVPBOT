"""Bounded read-only TimeAct diagnostics; seconds=0 never attaches to a game.

This records raw queue entries without choosing an active animation/phase or
changing the production reader's one-entry validity rule. No input imports.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _json_number(value):
    # Keep malformed raw floats diagnosable without writing invalid JSON.
    return value if math.isfinite(value) else {"nonfinite_float": repr(value)}


def decode_ring(raw, layout):
    """Decode even a two-entry span; no active-layer choice is made."""
    result = {"byte_count": len(raw), "raw_hex": raw.hex(), "entries": []}
    if len(raw) != layout["buffer_size"]:
        result["decode_error"] = "incomplete_buffer"
        return result
    write_index, read_index = struct.unpack_from("<II", raw, layout["indices_offset"])
    valid_indices = 0 <= read_index < layout["entry_count"] and 0 <= write_index < layout["entry_count"]
    distance = (write_index - read_index) % layout["entry_count"] if valid_indices else None
    result.update(read_index=read_index, write_index=write_index,
                  indices_in_range=valid_indices, ring_distance=distance,
                  production_single_entry_index_rule=valid_indices and distance == 1,
                  distance_is_not_proof_of_active_layer_semantics=True)
    for index in range(layout["entry_count"]):
        identity, elapsed, play_time2, duration = struct.unpack_from("<ifff", raw, index * layout["entry_size"])
        finite = all(math.isfinite(x) for x in (elapsed, play_time2, duration))
        result["entries"].append({
            "index": index, "animation_id": identity,
            "elapsed_seconds": _json_number(elapsed),
            "play_time2_seconds": _json_number(play_time2),
            "duration_seconds": _json_number(duration),
            "between_read_and_write_by_index_arithmetic": (
                (index - read_index) % layout["entry_count"] < distance if valid_indices else None),
            "numeric_fields_valid": (0 <= identity < 1_000_000_000 and finite and duration > 0
                                     and 0 <= elapsed <= duration + layout["end_tolerance_s"]),
        })
    return result


def capture_slot(reader, slot, layout, fields, *, clock=time.perf_counter):
    """One independent double read, including every rejected/mismatched byte."""
    record = {"slot": slot, "read_started": clock(), "public_before": {},
              "public_after": {}, "errors": {}, "stable_buffer_and_identity": False,
              "selected_animation_id": None, "selected_phase_seconds": None}

    def public(target):
        for name in ("animation_a", "animation_b"):
            try:
                target[name] = reader.read_field(fields[name], slot=slot)
            except Exception as exc:
                record["errors"][name + ("_before" if target is record["public_before"] else "_after")] = f"{type(exc).__name__}: {exc}"

    public(record["public_before"])
    try:
        identity_before = reader._read_time_act_identity(slot)
        address = identity_before[2] + layout["buffer_offset"]
        first = reader.pm.read_bytes(address, layout["buffer_size"])
        second = reader.pm.read_bytes(address, layout["buffer_size"])
        identity_after = reader._read_time_act_identity(slot)
        record.update(identity_before=list(identity_before), identity_after=list(identity_after),
                      buffer_equal=first == second, identity_equal=identity_before == identity_after,
                      first=decode_ring(first, layout), second=decode_ring(second, layout))
        record["stable_buffer_and_identity"] = (
            first == second and identity_before == identity_after
            and len(first) == layout["buffer_size"])
    except Exception as exc:
        record["errors"]["raw_ring"] = f"{type(exc).__name__}: {exc}"
    public(record["public_after"])
    record["public_unchanged_across_read"] = record["public_before"] == record["public_after"]
    record["read_ended"] = clock()
    return record


def layout_from(module):
    return dict(buffer_offset=module.TIME_ACT_BUFFER_OFFSET,
                buffer_size=module.TIME_ACT_BUFFER_AND_INDICES_SIZE,
                indices_offset=module.TIME_ACT_WRITE_INDEX_OFFSET - module.TIME_ACT_BUFFER_OFFSET,
                entry_count=module.TIME_ACT_ENTRY_COUNT, entry_size=module.TIME_ACT_ENTRY_SIZE,
                end_tolerance_s=module.ANIMATION_CLOCK_END_TOLERANCE_S)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=0., help="0: no attach; positive: read only, maximum 60 seconds")
    parser.add_argument("--hz", type=float, default=20., help="Independent read cadence, 1 to 20 Hz")
    parser.add_argument("--slots", type=int, nargs="+", choices=range(6), default=[0, 1])
    parser.add_argument("--output", type=Path, required=True, help="New output directory; existing diagnostic files are not overwritten")
    args = parser.parse_args(argv)
    if not math.isfinite(args.seconds) or not 0 <= args.seconds <= 60:
        parser.error("--seconds must be finite and between 0 and 60")
    if not math.isfinite(args.hz) or not 1 <= args.hz <= 20:
        parser.error("--hz must be finite and between 1 and 20")
    args.output.mkdir(parents=True, exist_ok=True)
    metadata_path, samples_path = args.output / "metadata.json", args.output / "raw_ring.jsonl"
    if metadata_path.exists() or samples_path.exists():
        parser.error("choose an output directory without existing diagnostic files")
    metadata = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                    seconds=args.seconds, hz=args.hz, slots=list(dict.fromkeys(args.slots)),
                    game_actions=0, process_attached=False, production_policy_changed=False,
                    status="static_only" if args.seconds == 0 else "initializing",
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    note="No active queue entry is selected; all raw values are diagnostics, not policy observations.")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    if args.seconds == 0:
        print(json.dumps(metadata))
        return 0

    # Deferred import/construction keeps the default static invocation entirely
    # separate from process discovery and the read-only game handle.
    from pvpbot.memory import elden_ring as memory
    layout = layout_from(memory)
    metadata.update(layout=layout,
                    reader_sha256=hashlib.sha256(Path(memory.__file__).read_bytes()).hexdigest(),
                    process_access=memory.READ_ONLY_PROCESS_ACCESS)
    reader = None
    cpu_started = time.process_time()
    wall_started = time.perf_counter()
    cycles = records = skipped_deadlines = 0
    try:
        reader = memory.EldenRingMemoryReader(trusted_initial_full_slots=())
        metadata.update(process_attached=True, process_id=reader.pm.process_id, status="reading")
        start = deadline = time.perf_counter()
        stop_at = start + args.seconds
        with samples_path.open("x", encoding="utf-8") as output:
            while time.perf_counter() < stop_at:
                if (ROOT / "runs/STOP").exists():
                    metadata["status"] = "stop_file"
                    break
                now = time.perf_counter()
                if now >= stop_at:
                    metadata["status"] = "complete"
                    break
                if now < deadline:
                    time.sleep(min(.005, deadline - now, stop_at - now))
                    continue
                cycles += 1
                for slot in metadata["slots"]:
                    record = capture_slot(reader, slot, layout, memory.PLAYER_FIELDS)
                    record.update(cycle=cycles, scheduled_at=deadline)
                    output.write(json.dumps(record, allow_nan=False) + "\n")
                    records += 1
                deadline += 1 / args.hz
                now = time.perf_counter()
                while deadline < now:
                    deadline += 1 / args.hz
                    skipped_deadlines += 1
            else:
                metadata["status"] = "complete"
    except BaseException as exc:
        metadata.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                        error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        try:
            if reader is not None:
                reader.close()
        finally:
            metadata.update(handle_closed=reader is None or reader.pm.process_handle is None,
                            cycles=cycles, records=records, skipped_deadlines=skipped_deadlines,
                            cpu_seconds=time.process_time() - cpu_started,
                            wall_seconds_including_attach=time.perf_counter() - wall_started)
            metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
