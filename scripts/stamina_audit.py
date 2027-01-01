"""Bounded read-only CSChrDataModule resource-neighbourhood sampling.

Only PROCESS_VM_READ access through the existing reader. No input, writes,
lease acquisition or node communication. Keep original resource fields intact.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
import struct
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pvpbot.memory.elden_ring import EldenRingMemoryReader, PLAYER_FIELDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--period", type=float, default=.025)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/stamina_audit/resource_scan_001")
    args = parser.parse_args()
    if not 0 < args.seconds <= 180 or not .01 <= args.period <= 1:
        parser.error("require bounded seconds <=180 and period between .01 and 1")
    args.output.mkdir(parents=True, exist_ok=True)
    reader = EldenRingMemoryReader(trusted_initial_full_slots=())
    start = time.perf_counter()
    timing, records, errors = [], [], []
    header = {"kind": "read_only_resource_neighbourhood", "started_utc": datetime.now(timezone.utc).isoformat(),
              "start_monotonic": start, "duration_requested_s": args.seconds, "period_requested_s": args.period,
              "range": ["0x138", "0x170"], "old_stamina_offset": "0x154", "old_max_stamina_offset": "0x158"}
    (args.output / "started.json").write_text(json.dumps(header, indent=2), encoding="utf-8")
    print(json.dumps(header), flush=True)
    next_time = start
    try:
        with (args.output / "samples.jsonl").open("w", encoding="utf-8") as stream:
            while time.perf_counter() - start < args.seconds:
                if (args.output / "STOP").exists():
                    break
                t0 = time.perf_counter()
                row = {"monotonic": t0, "wall_time": time.time(), "slots": []}
                for slot in (0, 1):
                    try:
                        sample = reader.read_slot(slot).to_dict()
                        character = reader.read_slot_character_pointer(slot)
                        module = reader._resolve_pointer_chain(PLAYER_FIELDS["hp"].offsets, slot=slot) - 0x138
                        block = reader.pm.read_bytes(module + 0x138, 0x170 - 0x138 + 4)
                        values = {}
                        for index in range(0, len(block), 4):
                            data = block[index:index + 4]
                            f32 = struct.unpack("<f", data)[0]
                            values[hex(0x138 + index)] = {"i32": struct.unpack("<i", data)[0],
                                "u32": struct.unpack("<I", data)[0], "f32": f32 if math.isfinite(f32) else None,
                                "hex": data.hex()}
                        row["slots"].append({"slot": slot, "character": hex(character), "resource_module": hex(module),
                            "owner_matches": reader.pm.read_ulonglong(module + 8) == character,
                            "resource_values": values, "snapshot": sample})
                    except Exception as exc:
                        error = {"slot": slot, "error": repr(exc), "monotonic": time.perf_counter()}
                        row["slots"].append(error)
                        errors.append(error)
                row["read_end"] = time.perf_counter()
                timing.append((row["read_end"] - t0) * 1000)
                records.append(row)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                next_time += args.period
                if next_time < row["read_end"]:
                    next_time = row["read_end"]
                time.sleep(max(0, next_time - time.perf_counter()))
    finally:
        reader.close()
    summary = {**header, "ended_utc": datetime.now(timezone.utc).isoformat(), "end_monotonic": time.perf_counter(),
               "samples": len(records), "errors": errors, "read_ms": {"median": statistics.median(timing), "max": max(timing)},
               "slots": {}}
    for slot in (0, 1):
        matching = [row["slots"][slot] for row in records if "resource_values" in row["slots"][slot]]
        fields = {}
        for offset in range(0x138, 0x174, 4):
            key = hex(offset)
            values = [row["resource_values"][key]["i32"] for row in matching]
            fields[key] = {"min_i32": min(values), "max_i32": max(values), "distinct_i32": len(set(values)),
                           "first_i32": values[0], "last_i32": values[-1]}
        summary["slots"][str(slot)] = {"owner_always_matches": all(row["owner_matches"] for row in matching),
            "fields": fields, "animations": sorted({row["snapshot"]["animation_internal_id"] for row in matching
                                                       if row["snapshot"]["animation_internal_id"] is not None})}
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=True, indent=2), flush=True)


if __name__ == "__main__":
    main()
