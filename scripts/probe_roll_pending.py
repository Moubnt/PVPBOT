"""Bounded, read-only native roll-request diagnostics; default never attaches.

No actuator/worker/actor imports. Decoded names are static RE hypotheses, not
verified input-consumption semantics. This module never emits a cache-clear proof.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PIN = "16d266146bcc7e896ac0d9a2c020e0d4c07baf52"
SOURCE = f"https://github.com/vswarte/fromsoftware-rs/blob/{PIN}/crates/eldenring/src/cs/chr_ins/module/action_request.rs"
ROLL_BITS = {"sp_move": 5, "backstep": 16, "rolling": 17}
ROLL_MASK = sum(1 << bit for bit in ROLL_BITS.values())
ACTION_FIELDS = {
    "action_requests": 0x10, "previous_action_requests": 0x18,
    "new_action_presses": 0x20, "released_actions": 0x28,
    "cancel_ready_actions": 0x30, "queued_action_inputs": 0x38,
    "disabled_action_inputs": 0x40, "possible_action_inputs": 0x98,
    "possible_action_cancels": 0xA0, "prev_possible_action_inputs": 0xA8,
    "readback_new_presses": 0x108, "readback_cancel_ready": 0x110,
    "readback_queued_inputs": 0x118, "readback_possible_inputs": 0x120,
    "readback_possible_cancels": 0x128,
}
# Exact selected fields: no names, equipment, HP, remote players, or heap scan.
SPANS = ((0, 0xB0), (0xC4, 4), (0xFC, 8), (0x108, 0x28), (0x134, 5))
LAYOUT = dict(schema="native_roll_request_probe_v1_unvalidated", source=SOURCE,
              source_pin=PIN, process_access="0x0410_QUERY_INFORMATION_VM_READ",
              module_container_offset=0x190, action_request_offset=0x80,
              owner_offset=8, queue_owner_offset=0x48, module_size=0x140,
              vector_size=0x20, vector_layout="allocator, first, last, end",
              queue_entry_size=0x10, input_vector_offset=0x50,
              cancel_vector_offset=0x70, current_tae_id_offset=0x90,
              queue_mode_offset=0x138, roll_timer_offset=0xC4,
              tae_cancels_offset=0x100, flush_bit=0, roll_bits=ROLL_BITS,
              action_fields=ACTION_FIELDS, selected_spans=SPANS,
              semantics_verified=False, cache_clear_proof_produced=False)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pointer_ok(value):
    return isinstance(value, int) and 0x10000 <= value < 0x800000000000 and value % 8 == 0


def decode_bits(value):
    return dict(raw=f"0x{value:016x}", roll_bits={name: bool(value & (1 << bit))
                                               for name, bit in ROLL_BITS.items()})


def decode_block(raw, *, character, module, max_entries=32):
    """Pure layout decoding. Structural validity is never semantic validity."""
    if len(raw) != 0x140:
        raise ValueError("need a 0x140 selected-field staging buffer")
    u64 = lambda offset: struct.unpack_from("<Q", raw, offset)[0]
    reasons = []
    owner, queue_owner = u64(8), u64(0x48)
    if owner != character:
        reasons.append("module_owner_mismatch")
    if queue_owner != module:
        reasons.append("queue_owner_mismatch")
    mode = raw[0x138]
    if mode not in (0, 1):
        reasons.append("queue_mode_not_bool")
    timer = struct.unpack_from("<f", raw, 0xC4)[0]
    if not math.isfinite(timer) or timer < 0:
        reasons.append("roll_timer_invalid")
    vectors = {}
    for name, offset in (("input_entries", 0x50), ("cancel_entries", 0x70)):
        allocator, first, last, end = struct.unpack_from("<QQQQ", raw, offset)
        header_valid = ((first == last == end == 0) or
                        (pointer_ok(first) and first <= last <= end and
                         (last-first) % 16 == 0 and (end-first) % 16 == 0))
        count = (last-first)//16 if header_valid and first else 0
        bounded = header_valid and count <= max_entries
        vectors[name] = dict(allocator=hex(allocator), first=hex(first), last=hex(last),
                             end=hex(end), count=count if header_valid else None,
                             header_valid=header_valid, bounded=bounded, entries=None)
        if mode == 1 and not bounded:
            reasons.append(f"{name}_invalid_or_over_cap")
    flags = struct.unpack_from("<I", raw, 0x100)[0]
    return dict(owner=hex(owner), queue_owner=hex(queue_owner),
                queue_mode_enabled=mode == 1 if mode in (0, 1) else None,
                queue_mode_raw=mode, vectors=vectors,
                current_tae_id=struct.unpack_from("<i", raw, 0x90)[0],
                queue_tae_id_override=struct.unpack_from("<i", raw, 0x134)[0],
                roll_timer=timer if math.isfinite(timer) else None,
                tae_cancels_raw=hex(flags), input_queue_flush_latch=bool(flags & 1),
                movement_flags_raw=hex(struct.unpack_from("<I", raw, 0xFC)[0]),
                actions={name: decode_bits(u64(offset)) for name, offset in ACTION_FIELDS.items()},
                layout_valid=not reasons, reasons=reasons, semantics_verified=False)


def selected_read(read_bytes, module):
    staging = bytearray(0x140)
    spans = []
    for offset, size in SPANS:
        data = read_bytes(module+offset, size)
        if len(data) != size:
            raise ValueError("short ReadProcessMemory")
        staging[offset:offset+size] = data
        spans.append(dict(offset=hex(offset), size=size, raw_hex=data.hex()))
    return bytes(staging), spans


def read_sample(reader, *, sequence, max_entries=32):
    row = dict(sequence=sequence, read_started=time.perf_counter(), actor="self", slot=0,
               valid=False, semantics_verified=False, cache_clear_proof=None)
    try:
        character = reader.read_slot_character_pointer(0)
        identity = reader.pm.read_ulonglong(character+8)
        container = reader.pm.read_ulonglong(character+0x190)
        if not pointer_ok(character) or not pointer_ok(container):
            raise ValueError("invalid character/container pointer")
        module = reader.pm.read_ulonglong(container+0x80)
        if not pointer_ok(module):
            raise ValueError("invalid action_request pointer")
        row["pointers"] = dict(character=hex(character), container=hex(container),
                               action_request=hex(module))
        row["identity"] = identity
        first, spans = selected_read(reader.pm.read_bytes, module)
        decoded = decode_block(first, character=character, module=module, max_entries=max_entries)
        row.update(raw_spans=spans, decoded=decoded)
        vector_raw = {}
        # Unknown/invalid ownership never permits speculative heap traversal.
        if decoded["layout_valid"] and decoded["queue_mode_enabled"]:
            for name, vector in decoded["vectors"].items():
                data = (reader.pm.read_bytes(int(vector["first"], 16), vector["count"]*16)
                        if vector["count"] else b"")
                vector_raw[name] = data
                vector["raw_hex"] = data.hex()
                vector["entries"] = [dict(tae_id=struct.unpack_from("<i", data, i)[0],
                                          **decode_bits(struct.unpack_from("<Q", data, i+8)[0]))
                                     for i in range(0, len(data), 16)]
        second, second_spans = selected_read(reader.pm.read_bytes, module)
        stable = first == second
        if stable:
            for name, data in vector_raw.items():
                vector = decoded["vectors"][name]
                again = reader.pm.read_bytes(int(vector["first"], 16), len(data)) if data else b""
                stable = stable and data == again
        same_identity = (reader.read_slot_character_pointer(0) == character and
                         reader.pm.read_ulonglong(character+8) == identity and
                         reader.pm.read_ulonglong(character+0x190) == container and
                         reader.pm.read_ulonglong(container+0x80) == module)
        row.update(readback_raw_spans=second_spans, double_read_equal=stable,
                   identity_stable=same_identity,
                   valid=bool(stable and same_identity and decoded["layout_valid"]))
        if not stable:
            decoded["reasons"].append("selected_fields_changed_during_read")
        if not same_identity:
            decoded["reasons"].append("identity_changed_during_read")
    except Exception as error:
        row["error"] = f"{type(error).__name__}: {error}"
    row["read_ended"] = time.perf_counter()
    return row


def world_pointer_from_pe(path, pattern):
    """Locate the existing reader's AOB in on-disk executable sections only."""
    blob = Path(path).read_bytes()
    if blob[:2] != b"MZ":
        raise ValueError("not a PE file")
    pe = struct.unpack_from("<I", blob, 0x3C)[0]
    if blob[pe:pe+4] != b"PE\0\0":
        raise ValueError("invalid PE signature")
    machine, sections = struct.unpack_from("<HH", blob, pe+4)
    optional_size = struct.unpack_from("<H", blob, pe+20)[0]
    if machine != 0x8664:
        raise ValueError("expected AMD64 PE")
    candidates = []
    for index in range(sections):
        at = pe+24+optional_size+index*40
        virtual_size, rva, raw_size, raw_at = struct.unpack_from("<IIII", blob, at+8)
        flags = struct.unpack_from("<I", blob, at+36)[0]
        if not flags & 0x20000000:
            continue
        for match in re.finditer(pattern, blob[raw_at:raw_at+raw_size], re.DOTALL):
            hit_rva = rva+match.start()
            displacement = struct.unpack_from("<i", blob, raw_at+match.start()+3)[0]
            candidates.append(dict(instruction_rva=hit_rva, pointer_rva=hit_rva+7+displacement,
                                   instruction_hex=match.group().hex()))
    if len(candidates) != 1:
        raise ValueError(f"expected one on-disk WorldChrMan AOB, got {len(candidates)}")
    return candidates[0]


def make_reader():
    # This is reached only after explicit positive --read-seconds. The inherited
    # constructor opens QUERY_INFORMATION|VM_READ and never requests write rights.
    sys.path.insert(0, str(ROOT))
    from pvpbot.memory.elden_ring import EldenRingMemoryReader, WORLD_CHR_MAN_AOB

    class NarrowReader(EldenRingMemoryReader):
        def _find_world_chr_man(self):
            path = Path(self.module.filename)
            location = world_pointer_from_pe(path, WORLD_CHR_MAN_AOB)
            base = int(self.module.lpBaseOfDll)
            expected = bytes.fromhex(location["instruction_hex"])
            actual = self.pm.read_bytes(base+location["instruction_rva"], len(expected))
            if actual != expected:
                raise ValueError("live AOB differs from on-disk executable")
            self.probe_version = dict(executable_path=str(path.resolve()), executable_sha256=sha256(path),
                                      module_base=hex(base), module_size=int(self.module.SizeOfImage),
                                      pid=int(self.pm.process_id), **location)
            pointer = self.pm.read_ulonglong(base+location["pointer_rva"])
            if not pointer_ok(pointer):
                raise ValueError("invalid WorldChrMan pointer")
            self.probe_version["world_chr_man"] = hex(pointer)
            return pointer

    return NarrowReader(trusted_initial_full_slots=())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--read-seconds", type=float, default=0,
                        help="0: static output only, never attaches; positive: read own slot only (max 60 s)")
    parser.add_argument("--hz", type=float, default=200)
    parser.add_argument("--max-queue-entries", type=int, default=32)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if not math.isfinite(args.read_seconds) or not 0 <= args.read_seconds <= 60:
        parser.error("read-seconds must be finite in [0, 60]")
    if not math.isfinite(args.hz) or not 1 <= args.hz <= 200:
        parser.error("hz must be finite in [1, 200]")
    if not 1 <= args.max_queue_entries <= 64:
        parser.error("max-queue-entries must be in [1, 64]")
    metadata = dict(layout=LAYOUT, read_seconds=args.read_seconds, requested_hz=args.hz,
                    game_actions=0, actor_changes=0, process_attached=False,
                    script_sha256=sha256(__file__), status="static_only")
    if args.read_seconds == 0:
        if args.output:
            args.output.mkdir(parents=True, exist_ok=True)
            (args.output/"static_layout.json").write_text(json.dumps(metadata, indent=2), encoding="utf8")
        print(json.dumps(metadata, indent=2))
        return 0
    if args.output is None:
        parser.error("positive read-seconds requires --output")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output/"raw.jsonl").exists():
        parser.error("output raw.jsonl already exists; use a new diagnostic directory")
    reader = None
    rows = []
    cpu_started = time.process_time()
    wall_started = time.perf_counter()
    try:
        reader = make_reader()
        metadata.update(process_attached=True, version=reader.probe_version, status="reading")
        (args.output/"metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf8")
        started = time.perf_counter()
        deadline = started+args.read_seconds
        scheduled = started
        with (args.output/"raw.jsonl").open("x", encoding="utf8") as stream:
            while time.perf_counter() < deadline:
                now = time.perf_counter()
                if now < scheduled:
                    time.sleep(min(scheduled-now, max(0, deadline-now)))
                if time.perf_counter() >= deadline:
                    break
                row = read_sample(reader, sequence=len(rows), max_entries=args.max_queue_entries)
                stream.write(json.dumps(row, allow_nan=False)+"\n")
                rows.append(row)
                scheduled += 1/args.hz
                now = time.perf_counter()
                if scheduled < now:
                    scheduled = now+1/args.hz  # no fake/catch-up frames
        metadata["status"] = "read_completed_semantics_unverified"
    except KeyboardInterrupt:
        metadata["status"] = "interrupted"
    except Exception as error:
        metadata.update(status="read_failed", error=f"{type(error).__name__}: {error}")
    finally:
        if reader is not None:
            reader.close()
        gaps = sorted(b["read_started"]-a["read_started"] for a, b in zip(rows, rows[1:]))
        quantile = lambda fraction: gaps[min(len(gaps)-1, int(fraction*(len(gaps)-1)))] if gaps else None
        metadata.update(samples=len(rows), valid_samples=sum(r["valid"] for r in rows),
                        read_started=None if not rows else rows[0]["read_started"],
                        read_ended=None if not rows else rows[-1]["read_ended"],
                        gap_p50_s=quantile(.50), gap_p95_s=quantile(.95), gap_max_s=max(gaps, default=None),
                        effective_hz=(len(rows)-1)/(rows[-1]["read_started"]-rows[0]["read_started"])
                            if len(rows)>1 else None,
                        cpu_seconds=time.process_time()-cpu_started,
                        wall_seconds_including_attach=time.perf_counter()-wall_started,
                        handle_closed=True, no_input_api_imported=True)
        if (args.output/"raw.jsonl").exists():
            metadata["raw_sha256"] = sha256(args.output/"raw.jsonl")
        (args.output/"metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps(metadata, indent=2, allow_nan=False))
    return 0 if metadata["status"] == "read_completed_semantics_unverified" else 1


if __name__ == "__main__":
    raise SystemExit(main())
