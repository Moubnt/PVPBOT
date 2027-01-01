"""Export immutable, closed worker logs using only the Python standard library.

Import is inert. This tool never opens the game, imports a controller, contacts
a node, changes its configuration, or requests a control lease. The caller
authenticates the existing node and verifies its worker process has exited.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import time
import zipfile

SCHEMA = 'pvpbot2_closed_worker_evidence_export_v1'
ALLOWED = frozenset(('samples.jsonl', 'events.jsonl', 'input_events.jsonl', 'status.json',
    'opponent_private.jsonl', 'result.json', 'command.json', 'worker_started.json',
    'hp_micro_summary.json', 'hp_micro_samples.jsonl', 'video_index.jsonl',
    'human_inputs.jsonl', 'human_capture_result.json',
    'video_process.json', 'video_worker_result.json', 'video_worker.stderr.log'))
DEFAULT_FILES = tuple(sorted(ALLOWED - {'hp_micro_samples.jsonl', 'video_worker.stderr.log'}))
REQUIRED = frozenset(('samples.jsonl', 'events.jsonl', 'input_events.jsonl', 'status.json'))
BLOCK_BYTES = 1024 * 1024
MAX_FILE_BYTES = 1024 ** 3
MAX_TOTAL_BYTES = 2 * 1024 ** 3


def _name(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,95}', value):
        raise ValueError('identifier must be a simple bounded filename component')
    return value


def _regular(root, path):
    resolved = path.resolve(strict=True)
    if resolved != path or not resolved.is_relative_to(root) or not stat.S_ISREG(path.stat().st_mode):
        raise ValueError('source path alias, escape, or nonregular file: ' + str(path))
    return resolved


def _fingerprint(path):
    before = path.stat()
    if before.st_size > MAX_FILE_BYTES:
        raise ValueError('source exceeds bounded export size')
    digest = hashlib.sha256()
    size = 0
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(BLOCK_BYTES), b''):
            digest.update(block)
            size += len(block)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or size != before.st_size:
        raise ValueError('source changed during hashing: ' + path.name)
    return dict(bytes=size, mtime_ns=after.st_mtime_ns, sha256=digest.hexdigest())


def _human_exit_recheck(path, rid, row):
    # Never change the original exit snapshot. A physical player can still be
    # pressing a movement key when a disabled worker publishes its final state.
    gap_exit=(row.get('phase')=='external_interrupt'
              and row.get('error') in ('observation_external_interruption',
                  'finite_life_observation:counter_life:hp_micro_incomplete_window')
              and row.get('os_keys_verified') is True and row.get('node_id')=='partner'
              and type(row.get('round_id')) is int and row['round_id']>=0
              and (row.get('runtime') or {}).get('fault_reason')==row['error'])
    if ((row.get('phase')!='stopped' and not gap_exit) or row.get('inputs_disabled') is not True
            or not row.get('os_keys') or not re.fullmatch(r'live_[a-zA-Z0-9_]+',rid)):
        return None
    root=path.parents[3]
    files=[path.parent/'human_capture_result.json',path.parent/'result.json',
           root/'runs/practice_idle'/(rid+'.json')]
    if any(not f.is_file() for f in files):
        return None
    capture,final,proof=[json.loads(_regular(root,f).read_text(encoding='utf8')) for f in files]
    runtime=final.get('runtime') or {}
    if gap_exit and (final.get('error')!=row['error'] or runtime.get('fault_reason')!=row['error']
            or final.get('node_id')!='partner' or type(final.get('round_id')) is not int
            or final['round_id']!=row['round_id']
            or final.get('status_publication_error')):
        return None
    quiet=proof.get('quiet_seconds')
    if (capture.get('human_side')=='partner' and capture.get('automated_combat_requests_allowed') is False
            and final.get('run_id')==rid and final.get('phase')==row['phase']
            and final.get('inputs_disabled') is True and final.get('maintenance_disabled') is True
            and final.get('os_keys_verified') is True and final.get('os_keys')==row['os_keys']
            and runtime.get('enabled') is False and runtime.get('held')==[] and runtime.get('pending')=={}
            and (gap_exit or not final.get('error')) and not final.get('worker_exit_error')
            and proof.get('run_id')==rid and proof.get('os_keys')==[]
            and type(quiet) in (float,int) and .4<=quiet<math.inf
            and proof.get('status_sha256')==_fingerprint(path)['sha256']):
        return proof
    return None


def _final_after_stopping(path, run_id, stale):
    """Caller authenticates clean process exit. Require independent worker cleanup proof too."""
    result_path = path.with_name('result.json')
    if not result_path.is_file() or _regular(path.parents[3], result_path).stat().st_size > BLOCK_BYTES:
        raise ValueError('missing or oversized final worker result')
    raw = result_path.read_bytes()
    final = json.loads(raw.decode('utf-8-sig'))
    for snapshot in (stale, final):
        state = snapshot.get('runtime') or {}
        stamp = snapshot.get('updated_wall')
        if not (snapshot.get('schema') == 'pvpbot2_game_status_v1'
                and snapshot.get('run_id') == run_id and snapshot.get('node_id') == 'partner'
                and snapshot.get('inputs_disabled') is True and snapshot.get('os_keys') == []
                and state.get('enabled') is False and state.get('held') == [] and state.get('pending') == {}
                and snapshot.get('error', True) is None
                and type(stamp) in (float, int) and math.isfinite(stamp) and stamp > 0):
            raise ValueError('stopping worker identity or release not verified')
    publisher = final.get('status_publisher') or {}
    reader = final.get('command_reader') or {}
    failure = final.get('status_publication_error')
    if not (final.get('phase') == 'stopped' and final.get('maintenance_disabled') is True
            and final.get('os_keys_verified') is True and final.get('worker_exit_error', True) is None
            and final['updated_wall'] >= stale['updated_wall']
            and final.get('round_id') == stale.get('round_id') and stale.get('round_id') is not None
            and isinstance(failure, str) and failure.strip() and not failure.startswith('writer_not_joined')
            and publisher.get('writer_alive') is False and publisher.get('pending') == 0
            and reader.get('closed') is True and reader.get('thread_alive') is False
            and reader.get('accepting') is False and reader.get('error') is None):
        raise ValueError('final worker shutdown not verified')
    for key in ('event_writer', 'input_event_writer', 'private_event_writer'):
        writer = final.get(key) or {}
        if not (writer.get('thread_alive') is False and writer.get('file_closed') is True
                and writer.get('drain_complete') is True and writer.get('error') is None):
            raise ValueError('worker journal not closed: ' + key)
    return final, dict(stale_status_phase='stopping', release_evidence_path='result.json',
                       release_evidence_sha256=hashlib.sha256(raw).hexdigest(),
                       status_publication_error=failure)


def _closed_status(path, run_id):
    if path.stat().st_size > BLOCK_BYTES:
        raise ValueError('unexpected status size')
    raw = path.read_bytes()
    row = json.loads(raw.decode('utf-8-sig'))
    proof = {}
    if row.get('phase') == 'stopping':
        row, proof = _final_after_stopping(path, run_id, row)
        proof['stale_status_sha256'] = hashlib.sha256(raw).hexdigest()
    runtime = row.get('runtime') or {}
    terminal = (row.get('phase') == 'stopped' or
                (row.get('phase') == 'external_interrupt'
                 and isinstance(row.get('error'), str) and bool(row['error'])
                 and row.get('inputs_disabled') is True))
    recheck=_human_exit_recheck(path,run_id,row) if row.get('os_keys') else None
    if recheck and recheck['status_sha256'] != hashlib.sha256(raw).hexdigest():
        raise ValueError('status changed during idle receipt verification')
    if (row.get('run_id') != run_id or not terminal
            or runtime.get('enabled') is not False or runtime.get('held') != []
            or runtime.get('pending') != {} or (row.get('os_keys') != [] and not recheck)
            or row.get('maintenance_disabled') is not True):
        raise ValueError('only terminal, released worker runs may be exported')
    return {'run_id': run_id, 'phase': row['phase'], 'inputs_released': True,
            'error': row.get('error'), **({'idle_recheck':recheck,'exit_os_keys':row['os_keys']} if recheck else {}),
            'latest_observation_sequence': row.get('latest_observation_sequence'), **proof}


def export_closed_run(root, run_id, export_name, *, files=DEFAULT_FILES):
    root = Path(root).resolve(strict=True)
    run_id, export_name = _name(run_id), _name(export_name)
    if (not files or len(files) != len(set(files)) or not REQUIRED.issubset(files)
            or any(name not in ALLOWED for name in files)):
        raise ValueError('invalid evidence allowlist or required files missing')
    source = root / 'runs' / run_id / 'partner'
    if source.resolve(strict=True) != source or not source.is_dir():
        raise ValueError('worker source must be its original directory')
    closed = _closed_status(_regular(root, source / 'status.json'), run_id)
    records, missing = {}, []
    for name in sorted(files):
        path = source / name
        if not path.exists():
            if name in REQUIRED:
                raise ValueError('missing required worker evidence: ' + name)
            missing.append(name)
            continue
        records[name] = _fingerprint(_regular(root, path))
    if closed.get('stale_status_phase') and (
            records['status.json']['sha256'] != closed['stale_status_sha256']
            or records.get('result.json', {}).get('sha256') != closed['release_evidence_sha256']):
        raise ValueError('both original shutdown receipts must be included unchanged')
    if sum(row['bytes'] for row in records.values()) > MAX_TOTAL_BYTES:
        raise ValueError('worker export total size exceeds bound')
    base = root / 'runs' / 'evidence_exports'
    if base.resolve() != base:
        raise ValueError('export directory alias is forbidden')
    base.mkdir(exist_ok=True)
    target = base / export_name
    target.mkdir(exist_ok=False)
    archive = target / 'evidence.zip'
    started = time.perf_counter()
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=1,
                         allowZip64=True) as output:
        for name, expected in records.items():
            digest, size = hashlib.sha256(), 0
            with (source / name).open('rb') as stream, output.open(name, 'w', force_zip64=True) as member:
                for block in iter(lambda: stream.read(BLOCK_BYTES), b''):
                    member.write(block)
                    digest.update(block)
                    size += len(block)
            if size != expected['bytes'] or digest.hexdigest() != expected['sha256']:
                raise ValueError('source changed while archiving: ' + name)
    # A second full hash, rather than merely size/mtime, proves the original
    # still contains exactly the bytes captured by this archive.
    for name, expected in records.items():
        if _fingerprint(_regular(root, source / name)) != expected:
            raise ValueError('source changed after archiving: ' + name)
    if _closed_status(source / 'status.json', run_id) != closed:
        raise ValueError('closed worker status changed during export')
    archive_record = _fingerprint(archive)
    manifest = dict(schema=SCHEMA, complete=True, created_utc=datetime.now(timezone.utc).isoformat(),
                    run_id=run_id, source_directory=str(source), export_directory=str(target),
                    archive='evidence.zip', archive_sha256=archive_record['sha256'],
                    archive_bytes=archive_record['bytes'], source_bytes=sum(r['bytes'] for r in records.values()),
                    files=[dict(path=name, **row) for name, row in records.items()], optional_missing=missing,
                    closed_status=closed, source_hashes_verified_before_during_after=True,
                    compression='zip_deflate_level_1_single_thread', seconds=time.perf_counter()-started,
                    helper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    scope='closed worker file evidence; no game, training, credentials or runtime configuration changes')
    with (target / 'manifest.json').open('x', encoding='utf-8') as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    return manifest


def safe_unpack(archive, manifest, destination):
    """Verify archive and every member, then unpack into a NEW exact directory."""
    archive, destination = Path(archive), Path(destination).absolute()
    if manifest.get('schema') != SCHEMA or manifest.get('complete') is not True:
        raise ValueError('incomplete/unrecognized evidence export')
    actual = _fingerprint(archive)
    if actual['sha256'] != manifest['archive_sha256'] or actual['bytes'] != manifest['archive_bytes']:
        raise ValueError('archive hash or length mismatch')
    expected = {}
    for row in manifest['files']:
        name = row['path']
        if name not in ALLOWED or name in expected or type(row['bytes']) is not int or not 0 <= row['bytes'] <= MAX_FILE_BYTES:
            raise ValueError('unsafe or duplicated manifest member')
        expected[name] = row
    if (not REQUIRED.issubset(expected) or sum(r['bytes'] for r in expected.values()) > MAX_TOTAL_BYTES
            or sum(r['bytes'] for r in expected.values()) != manifest['source_bytes']):
        raise ValueError('manifest size or required-member mismatch')
    if destination.resolve() != destination:
        raise ValueError('destination alias is forbidden')
    with zipfile.ZipFile(archive) as source:
        infos = source.infolist()
        if len(infos) != len(expected) or {i.filename for i in infos} != set(expected):
            raise ValueError('archive members differ from exact allowlist manifest')
        for info in infos:
            if (info.is_dir() or info.file_size != expected[info.filename]['bytes']
                    or stat.S_ISLNK(info.external_attr >> 16) or info.flag_bits & 1):
                raise ValueError('archive member type/length/encryption mismatch')
        # Do not create the destination before full ZIP content verification.
        for info in infos:
            digest = hashlib.sha256()
            with source.open(info) as stream:
                for block in iter(lambda: stream.read(BLOCK_BYTES), b''):
                    digest.update(block)
            if digest.hexdigest() != expected[info.filename]['sha256']:
                raise ValueError('archive member hash mismatch: ' + info.filename)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.mkdir(exist_ok=False)
        for info in infos:
            path = destination / info.filename
            with source.open(info) as stream, path.open('xb') as output:
                for block in iter(lambda: stream.read(BLOCK_BYTES), b''):
                    output.write(block)
            if _fingerprint(path)['sha256'] != expected[info.filename]['sha256']:
                raise ValueError('extracted file hash mismatch: ' + info.filename)
    with (destination / 'export_manifest.json').open('x', encoding='utf-8') as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--export-name', required=True)
    parser.add_argument('--file', action='append', choices=sorted(ALLOWED), dest='files')
    args = parser.parse_args()
    if os.name == 'nt':
        # Single-threaded compression at below-normal priority; no visible console.
        import ctypes
        kernel = ctypes.windll.kernel32
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x00004000)
    manifest = export_closed_run(Path(__file__).resolve().parents[1], args.run_id, args.export_name,
                                 files=tuple(args.files) if args.files else DEFAULT_FILES)
    print(json.dumps({key: manifest[key] for key in ('run_id', 'export_directory', 'archive_sha256',
                                                     'archive_bytes', 'source_bytes', 'seconds')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
