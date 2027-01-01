"""Bounded uncached SpEffect diagnostics. Default seconds=0 never attaches.

Only local slot 0 and locally replicated slot 1 lists are read; no inputs,
worker, GPU, policy, or production observer changes. A completed list is not
proof that a short-lived effect did not occur between samples.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TARGET_IDS = (1661, 1666, 350502, 350602, 20382302)
PARENT_IDS = (1665, 1667, 350501, 350601, 20382301)
EFFECT_IDS = tuple(sorted(TARGET_IDS + PARENT_IDS))
PIN = '16d266146bcc7e896ac0d9a2c020e0d4c07baf52'
LAYOUT = {
    'schema': 'critical_effect_list_probe_v1', 'source_pin': PIN,
    'source_url': f'https://github.com/vswarte/fromsoftware-rs/blob/{PIN}/crates/eldenring/src/cs/sp_effect.rs',
    'reused_reader': 'pvpbot/memory/elden_ring.py:636',
    'process_access': '0x0410_QUERY_INFORMATION_VM_READ',
    'character_component_offset': '0x178', 'component_head_offset': '0x8',
    'component_owner_offset': '0x10', 'entry_id_offset': '0x8',
    'entry_next_offset': '0x30', 'entry_previous_offset': '0x38',
    'lifetime_fields': {'removal_timer': '0x40', 'unknown_removal_timer': '0x44',
                        'duration': '0x48', 'interval_timer': '0x4c'},
    'target_ids': TARGET_IDS, 'parent_ids': PARENT_IDS,
    'requested_hz': 20, 'max_nodes_per_pass': 128, 'passes_per_slot': 2,
    'cache_used': False, 'complete_traversal_means': 'both present local-list walks reached null',
    'absence_semantics': 'only observed local list within this read interval; not continuous absence',
    'slot1_replication_completeness': 'unknown_not_equivalent_to_peer_authoritative_list',
    'negative_lifetimes_preserved': True, 'lifetime_semantics_verified_in_this_tool': False,
}


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def pointer_ok(value):
    return isinstance(value, int) and 0x10000 <= value < 0x800000000000 and value % 8 == 0


def make_reader():
    # Existing factory opens VM_READ, scans the AOB on disk, and closes on init failure.
    from scripts.probe_roll_pending import make_reader as existing_read_only_factory
    return existing_read_only_factory()


def lifetime_fields(raw):
    if len(raw) != 16:
        raise ValueError('short selected lifetime read')
    names = tuple(LAYOUT['lifetime_fields'])
    return {name: {'value': value if math.isfinite(value) else None, 'finite': math.isfinite(value),
                   'raw_hex': raw[index*4:index*4+4].hex()}
            for index, (name, value) in enumerate(zip(names, struct.unpack('<4f', raw)))}


def _walk(pm, head, *, max_nodes, deadline, clock):
    result = {'read_started': clock(), 'nodes': [], 'selected': [], 'reached_null': False,
              'error': None, 'cache_used': False}
    current, seen = head, set()
    try:
        while current:
            if clock() >= deadline:
                raise TimeoutError('bounded row read deadline')
            if not pointer_ok(current):
                raise ValueError('invalid effect-entry pointer')
            if current in seen:
                raise ValueError('effect-list cycle')
            if len(seen) >= max_nodes:
                raise ValueError('effect-list node cap reached before null')
            seen.add(current)
            began = clock()
            raw = pm.read_bytes(current, 0x40)
            if len(raw) != 0x40:
                raise ValueError('short effect-entry header read')
            param, effect_id = struct.unpack_from('<Qi', raw)
            following, previous = struct.unpack_from('<QQ', raw, 0x30)
            node = {'address': hex(current), 'id': effect_id, 'next': hex(following),
                    'previous': hex(previous), 'read_started': began, 'read_ended': clock()}
            result['nodes'].append(node)
            if effect_id in EFFECT_IDS:
                began = clock()
                timers = pm.read_bytes(current + 0x40, 16)
                result['selected'].append({'address': hex(current), 'id': effect_id,
                    'param_pointer': hex(param), 'read_started': began, 'read_ended': clock(),
                    'raw_lifetime_hex': timers.hex(), 'lifetime': lifetime_fields(timers)})
            current = following
        result['reached_null'] = True
    except Exception as error:
        result['error'] = f'{type(error).__name__}: {error}'
    result['read_ended'] = clock()
    return result


def read_slot(reader, slot, *, max_nodes=128, deadline=float('inf'), clock=time.perf_counter):
    """Always fresh bounded list walks; never calls the cached effects API."""
    if slot not in (0, 1) or not 1 <= max_nodes <= 128:
        raise ValueError('only slots 0/1 and node limits 1..128 are supported')
    row = {'slot': slot, 'actor': 'self' if slot == 0 else 'enemy', 'read_started': clock(),
        'valid': False, 'complete_traversal': False, 'complete_for_local_absence': False,
        'cache_used': False, 'passes': [], 'identity': None, 'identity_stable': False,
        'targets': {str(sid): {'valid': False, 'present': None, 'occurrences': []} for sid in EFFECT_IDS}}
    try:
        character = reader.read_slot_character_pointer(slot)
        if not pointer_ok(character):
            raise ValueError('invalid character pointer')
        identity = reader.pm.read_ulonglong(character + 8)
        component = reader.pm.read_ulonglong(character + 0x178)
        if not pointer_ok(component):
            raise ValueError('invalid SpecialEffect component pointer')
        head = reader.pm.read_ulonglong(component + 8)
        owner = reader.pm.read_ulonglong(component + 0x10)
        row.update(identity=identity, pointers={'character': hex(character), 'component': hex(component),
                                               'head': hex(head), 'owner': hex(owner)})
        if owner != character:
            raise ValueError('SpecialEffect owner mismatch')
        for _ in range(2):
            row['passes'].append(_walk(reader.pm, head, max_nodes=max_nodes, deadline=deadline, clock=clock))
            if not row['passes'][-1]['reached_null']:
                break
        row['identity_stable'] = (reader.read_slot_character_pointer(slot) == character
            and reader.pm.read_ulonglong(character + 8) == identity
            and reader.pm.read_ulonglong(character + 0x178) == component
            and reader.pm.read_ulonglong(component + 0x10) == owner)
        final_head = reader.pm.read_ulonglong(component + 8)
        row['head_after'] = hex(final_head)
        row['complete_traversal'] = len(row['passes']) == 2 and all(p['reached_null'] for p in row['passes'])
        signatures = [tuple((n['address'], n['id'], n['next'], n['previous']) for n in p['nodes'])
                      for p in row['passes']]
        row['structure_double_read_equal'] = len(signatures) == 2 and signatures[0] == signatures[1]
        complete = bool(row['complete_traversal'] and row['identity_stable']
                        and final_head == head and row['structure_double_read_equal'])
        row['complete_for_local_absence'] = complete
        for sid in EFFECT_IDS:
            found = [node for scan in row['passes'] for node in scan['selected'] if node['id'] == sid]
            finite = all(field['finite'] for node in found for field in node['lifetime'].values())
            row['targets'][str(sid)] = {'valid': complete and finite, 'present': bool(found) if complete else None,
                'occurrences': found, 'lifetime_samples_are_separate_timed_reads': True}
        row['valid'] = complete and all(t['valid'] for t in row['targets'].values())
        if not row['valid']:
            row['error'] = 'list/identity/timing fields incomplete, changed, or nonfinite; see raw passes'
    except Exception as error:
        row['error'] = f'{type(error).__name__}: {error}'
    row['read_ended'] = clock()
    return row


def read_sample(reader, *, sequence, max_nodes=128, clock=time.perf_counter, deadline=None):
    started = clock()
    end_by = min(started + 0.045, deadline) if deadline is not None else started + 0.045
    slots = [read_slot(reader, slot, max_nodes=max_nodes, deadline=end_by, clock=clock) for slot in (0, 1)]
    return {'sequence': sequence, 'read_started': started, 'read_ended': clock(), 'slots': slots,
            'valid': all(slot['valid'] for slot in slots), 'cache_used': False,
            'both_slots_atomic': False, 'clock': 'this_host_perf_counter'}


def run_probe(*, seconds, output, max_nodes=128, reader_factory=make_reader,
              clock=time.perf_counter, sleeper=time.sleep):
    if not math.isfinite(seconds) or not 0 < seconds <= 60 or not 1 <= max_nodes <= 128:
        raise ValueError('seconds must be in (0,60], max_nodes in [1,128]')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'raw.jsonl').exists() or (output / 'metadata.json').exists():
        raise FileExistsError('use a new diagnostic output directory')
    metadata = {'layout': LAYOUT, 'requested_seconds': seconds, 'requested_hz': 20,
                'status': 'initializing', 'process_attached': False, 'handle_closed': None,
                'game_actions': 0, 'actor_changes': 0, 'cache_used': False, 'samples': 0, 'valid_samples': 0,
                'script_sha256': sha256(__file__), 'reader_sha256': sha256(ROOT / 'pvpbot/memory/elden_ring.py'),
                'connection_helper_sha256': sha256(ROOT / 'scripts/probe_roll_pending.py')}
    reader, times, durations = None, [], []
    wall_start, cpu_start = clock(), time.process_time()
    try:
        reader = reader_factory()
        metadata.update(process_attached=True, version=getattr(reader, 'probe_version', {}), status='reading')
        (output / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        start = clock()
        deadline, scheduled = start + seconds, start
        with (output / 'raw.jsonl').open('x', encoding='utf-8') as stream:
            while clock() < deadline:
                now = clock()
                if now < scheduled:
                    sleeper(min(scheduled - now, max(0, deadline - now)))
                if clock() >= deadline:
                    break
                row = read_sample(reader, sequence=len(times), max_nodes=max_nodes, clock=clock, deadline=deadline)
                stream.write(json.dumps(row, allow_nan=False) + '\n')
                stream.flush()
                times.append(row['read_started'])
                durations.append(row['read_ended'] - row['read_started'])
                metadata['valid_samples'] += int(row['valid'])
                scheduled += .05
                if scheduled < clock():
                    scheduled = clock() + .05  # no repeated/catch-up samples
        metadata['status'] = 'read_completed' if metadata['valid_samples'] else 'read_completed_no_valid_sample'
    except KeyboardInterrupt:
        metadata['status'] = 'interrupted'
    except Exception as error:
        metadata.update(status='read_failed', error=f'{type(error).__name__}: {error}')
    finally:
        if reader is not None:
            try:
                reader.close()
                metadata['handle_closed'] = True
            except Exception as error:
                metadata.update(handle_closed=False, close_error=f'{type(error).__name__}: {error}', status='close_failed')
        gaps = sorted(b - a for a, b in zip(times, times[1:]))
        ordered = sorted(durations)
        quantile = lambda values, q: values[min(len(values)-1, int(q*(len(values)-1)))] if values else None
        metadata.update(samples=len(times), first_read_started=times[0] if times else None,
            last_read_started=times[-1] if times else None, read_duration_p50_s=quantile(ordered, .5),
            read_duration_p95_s=quantile(ordered, .95), read_duration_max_s=max(ordered, default=None),
            gap_p50_s=quantile(gaps, .5), gap_p95_s=quantile(gaps, .95), gap_max_s=max(gaps, default=None),
            actual_hz=(len(times)-1)/(times[-1]-times[0]) if len(times)>1 and times[-1]>times[0] else None,
            cpu_seconds=time.process_time()-cpu_start, wall_seconds_including_attach=clock()-wall_start)
        if (output / 'raw.jsonl').exists():
            metadata['raw_sha256'] = sha256(output / 'raw.jsonl')
        (output / 'metadata.json').write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding='utf-8')
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=0, help='0: no connection; explicit positive duration <=60s')
    parser.add_argument('--max-nodes', type=int, default=128)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    if not math.isfinite(args.seconds) or not 0 <= args.seconds <= 60:
        parser.error('seconds must be finite in [0,60]')
    if not 1 <= args.max_nodes <= 128:
        parser.error('max-nodes must be in [1,128]')
    if args.seconds == 0:
        metadata = {'status': 'static_only', 'process_attached': False, 'game_actions': 0, 'layout': LAYOUT}
        if args.output:
            args.output.mkdir(parents=True, exist_ok=True)
            with (args.output / 'static_layout.json').open('x', encoding='utf-8') as stream:
                json.dump(metadata, stream, indent=2)
        print(json.dumps(metadata, indent=2))
        return 0
    if args.output is None:
        parser.error('positive seconds requires a new --output directory')
    try:
        metadata = run_probe(seconds=args.seconds, output=args.output, max_nodes=args.max_nodes,
                             reader_factory=make_reader)
    except FileExistsError as error:
        parser.error(str(error))
    print(json.dumps(metadata, indent=2, allow_nan=False))
    return 0 if metadata['status'] == 'read_completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
