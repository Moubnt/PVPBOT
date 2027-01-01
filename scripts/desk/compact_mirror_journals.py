"""Only in-place NTFS compression of sealed 2026-12-23 daytime mirror journals.

No game imports, dynamic paths, external programs, recursive walking or user input.
The same worker can be sent to the paired project through its standard node.
"""
import argparse
import ctypes
from ctypes import wintypes as wt
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT/'runs'
DAY = RUNS/'analysis/day_1223/night.json'
LEDGER_SHA = 'e8b4883bf38e1cb09108b3d5df4197e606926bd8d0f524469dd651879328c075'
END = 1798029942.181461
GIB = 1 << 30
MIN_BYTES = 12 << 20
HOST = ('events.jsonl', 'transitions.jsonl', 'learner/samples.jsonl', 'learner/hp_micro_samples.jsonl')
PARTNER = ('opponent_private.jsonl', 'samples.jsonl', 'events.jsonl', 'hp_micro_samples.jsonl', 'input_events.jsonl')
# Day ledger records which also have an unambiguous result and paired release.
# n23_y01_2r had a reconciled score but no original launcher result. Excluded.
OPPONENTS = {
    "regular1847": "8c37ddcec980599295c8b82d7fcc95646fa0bc6a764758268df992ab065439e3",
    "regular1836": "6a589b06e463191671ff3a8f655924ba30cbcd6e05df0e7f9d398e8448e9f11f",
    "regular1819": "a26aa90934e1b40a28429f0de43e6163c519854780c20184664efd3e6230a104",
    "regular1700": "36ff23c893b2bcd0b7c53cb7b6008e7d7462c7ceb4b343541020d172efde1c2f",
    "regular1643": "1c00a9fdda421c73762ee0e350da05534b332226481b083b0166c8dadcbe715c",
    "regular1530": "06dfdc6c4479a7e5047007df5eb91e48975043778acd9d9ebb6d2e7878b59ad1"
}
ALLOW = {
    'n23_t001': ('live_20261223T024433_583049Z', 'regular1847'),
    'n23_t002r1': ('live_20261223T025535_013131Z', 'regular1836'),
    'n23_t003': ('live_20261223T030113_679216Z', 'regular1819'),
    'n23_t004': ('live_20261223T030700_149043Z', 'regular1847'),
    'n23_t005': ('live_20261223T031257_559820Z', 'regular1836'),
    'n23_t006': ('live_20261223T031901_079932Z', 'regular1700'),
    'n23_t007r1': ('live_20261223T034632_382695Z', 'regular1836'),
    'n23_t008': ('live_20261223T035218_091731Z', 'regular1700'),
    'n23_c01_0a': ('live_20261223T035809_258113Z', 'regular1847'),
    'n23_c01_0b': ('live_20261223T040314_375072Z', 'regular1847'),
    'n23_c01_1b': ('live_20261223T040831_904384Z', 'regular1836'),
    'n23_c01_1a': ('live_20261223T041400_235021Z', 'regular1836'),
    'n23_x01_0a': ('live_20261223T042007_510399Z', 'regular1847'),
    'n23_x01_0b': ('live_20261223T042505_385936Z', 'regular1847'),
    'n23_x01_1b': ('live_20261223T043018_822683Z', 'regular1836'),
    'n23_x01_1a': ('live_20261223T043520_697596Z', 'regular1836'),
    'n23_t009': ('live_20261223T044131_110661Z', 'regular1847'),
    'n23_t010': ('live_20261223T044738_823822Z', 'regular1836'),
    'n23_t011r1': ('live_20261223T045551_796267Z', 'regular1700'),
    'n23_t012': ('live_20261223T050130_762062Z', 'regular1836'),
    'n23_t013': ('live_20261223T050746_319557Z', 'regular1700'),
    'n23_t014': ('live_20261223T051346_748060Z', 'regular1847'),
    'n23_t015': ('live_20261223T051927_147785Z', 'regular1836'),
    'n23_t016': ('live_20261223T052508_589212Z', 'regular1819'),
    'n23_c02_0a': ('live_20261223T053136_964250Z', 'regular1836'),
    'n23_c02_0b': ('live_20261223T053650_194420Z', 'regular1836'),
    'n23_c02_1b': ('live_20261223T054239_929157Z', 'regular1847'),
    'n23_c02_1a': ('live_20261223T054733_392268Z', 'regular1847'),
    'n23_t017': ('live_20261223T055306_607229Z', 'regular1836'),
    'n23_y01_0c': ('live_20261223T060035_179292Z', 'regular1847'),
    'n23_y01_0p': ('live_20261223T060606_906670Z', 'regular1847'),
    'n23_y01_0r': ('live_20261223T061117_977596Z', 'regular1847'),
    'n23_y01_1r': ('live_20261223T061646_102764Z', 'regular1643'),
    'n23_y01_1cr2': ('live_20261223T063318_728911Z', 'regular1643'),
    'n23_y01_1pr1': ('live_20261223T064350_354248Z', 'regular1643'),
    'n23_y01_2p': ('live_20261223T064917_446345Z', 'regular1836'),
    'n23_arena_0b': ('live_20261223T070636_255452Z', 'regular1847'),
    'n23_arena_0a': ('live_20261223T071137_687302Z', 'regular1847'),
    'n23_arena_1a': ('live_20261223T071653_328313Z', 'regular1643'),
    'n23_arena_1b': ('live_20261223T072221_230875Z', 'regular1643'),
    'n23_t018': ('live_20261223T072818_335223Z', 'regular1700'),
    'n23_t019': ('live_20261223T073343_971735Z', 'regular1847'),
    'n23_t020r1': ('live_20261223T074350_872312Z', 'regular1836'),
    'n23_t021r1': ('live_20261223T075435_027886Z', 'regular1819'),
    'n23_t022x': ('live_20261223T081805_262345Z', 'regular1847'),
    'n23_t023': ('live_20261223T082350_826270Z', 'regular1836'),
    'n23_t024': ('live_20261223T082936_392850Z', 'regular1700'),
    'n23_t025': ('live_20261223T083527_986794Z', 'regular1836'),
    'n23_c04_0ar1': ('live_20261223T084351_521587Z', 'regular1836'),
    'n23_c04_0br1': ('live_20261223T085258_058117Z', 'regular1836'),
    'n23_c04_1br1': ('live_20261223T090106_946172Z', 'regular1847'),
    'n23_c04_1a': ('live_20261223T090607_541035Z', 'regular1847'),
    'n23_t026r1': ('live_20261223T091502_502738Z', 'regular1819'),
    'n23_t027r1': ('live_20261223T092447_286953Z', 'regular1847'),
    'n23_t028': ('live_20261223T093036_732638Z', 'regular1836'),
    'n23_t029': ('live_20261223T093644_075763Z', 'regular1700'),
    'n23_t030': ('live_20261223T094235_086583Z', 'regular1836'),
    'n23_t031': ('live_20261223T094855_186903Z', 'regular1700'),
    'n23_t032': ('live_20261223T095515_120448Z', 'regular1847'),
    'n23_t033': ('live_20261223T100122_817274Z', 'regular1836'),
    'n23_c05_0a': ('live_20261223T100734_457224Z', 'regular1847'),
    'n23_c05_0b': ('live_20261223T101234_348690Z', 'regular1847'),
    'n23_c05_1b': ('live_20261223T101757_021449Z', 'regular1836'),
    'n23_c05_1a': ('live_20261223T102326_012070Z', 'regular1836'),
    'n23_t034': ('live_20261223T102853_053497Z', 'regular1700'),
    'n23_t035': ('live_20261223T103433_096127Z', 'regular1836'),
    'n23_t036r2': ('live_20261223T105109_785805Z', 'regular1700'),
    'n23_t037': ('live_20261223T105646_940545Z', 'regular1847'),
    'n23_t038r1': ('live_20261223T110651_648075Z', 'regular1836'),
    'n23_t039': ('live_20261223T111246_742184Z', 'regular1819'),
    'n23_t040': ('live_20261223T111842_276190Z', 'regular1847'),
    'n23_t041': ('live_20261223T112446_559965Z', 'regular1700'),
    'n23_c06_0a': ('live_20261223T113023_592706Z', 'regular1836'),
    'n23_c06_0b': ('live_20261223T113557_356781Z', 'regular1836'),
    'n23_c06_1b': ('live_20261223T114115_579574Z', 'regular1847'),
    'n23_c06_1a': ('live_20261223T114604_777562Z', 'regular1847'),
    'n23_c06_2a': ('live_20261223T115117_300287Z', 'regular1819'),
    'n23_c06_2b': ('live_20261223T115620_610319Z', 'regular1819'),
    'n23_c06_3b': ('live_20261223T120121_757948Z', 'regular1530'),
    'n23_c06_3ar1': ('live_20261223T121051_771257Z', 'regular1530'),
    'n23_last_0b': ('live_20261223T121804_458258Z', 'regular1836'),
    'n23_last_1b': ('live_20261223T122325_840210Z', 'regular1847'),
    'n23_last_2b': ('live_20261223T122837_980937Z', 'regular1819'),
    'n23_last_3br1': ('live_20261223T124021_634848Z', 'regular1530'),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked(path, directory=False):
    """Reject path redirection and alternate names before opening a journal."""
    require(path.is_absolute() and path.is_relative_to(RUNS) and path.resolve(strict=True) == path, 'path mismatch')
    for item in (path, *path.parents):
        if item == ROOT:
            break
        info = item.lstat()
        require(not info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT, 'reparse point')
        if directory or item != path:
            require(stat.S_ISDIR(info.st_mode), 'not a directory')
        else:
            require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, 'not a single-link regular file')
    return path


def read(path):
    return json.loads(checked(path).read_bytes())


def drained(row, path):
    require(row['file_closed'] and row['drain_complete'] and not row['thread_alive'] and not row['accepting']
            and not row['error'] and not row.get('rejected_events')
            and row['enqueued'] == row['written'] == row['flushed']
            and row['pending_bytes'] == row['backlog_records'] == 0 and Path(row['path']) == path, 'journal not drained')


def idle(row):
    rt = row['runtime']
    return (row['phase'] == 'stopped' and row['os_keys'] == [] and row['maintenance_disabled'] is True
            and rt['enabled'] is False and rt['pending'] == {} and rt['held'] == [])


def ledger():
    raw = checked(DAY).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == LEDGER_SHA, 'day ledger changed')
    day = json.loads(raw)
    require(day['phase'] == 'released' and day['ended'] == END and day['active'] is None
            and set(day['records']) == set(ALLOW) | {'n23_y01_2r'}, 'unsealed day ledger')
    return day['records']


def host_folder(tag, records):
    run_id, opponent = ALLOW[tag]
    item = records[tag]
    folder = RUNS/'live'/('special1220_strong_' + tag)
    receipt = RUNS/'analysis/human_replay_1220/special/receipts'/folder.name
    done = read(RUNS/'jobs'/folder.name/'completion.json')
    result, release = read(receipt/'result.json'), read(receipt/'release.json')
    plan = read(receipt/'plan.json')
    peer = release['peer']
    require(release['host'] is True and release['returncode'] == 0 and idle(peer)
            and peer['authenticated_identity_root_version'] and peer['peer_processes_quiet']
            and peer['run_id'] == run_id, 'unreleased')
    require(item['tag'] == tag and item['metrics']['n'] > 0 and item['opponent'] == plan['profile'] == opponent
            and plan['style'] == 'frozen_model' and plan['source_sha'] == item['source']
            and Path(plan['output']) == Path(result['output']) == Path(done['output']) == folder
            and result['status'] == done['status'] == 'stopped_after_bounded_run'
            and done['returncode'] == 0 and not done['error'], 'unsettled')
    cfg = read(folder/'configuration.json')
    flags = cfg['arguments']
    require(cfg['run_id'] == run_id and flags['opponent_styles'] == ['frozen_model']
            and cfg['frozen_model_opponent']['manifest_sha256'] == OPPONENTS[opponent]
            and not flags.get('live_human_ppo') and not flags.get('record_human_ppo')
            and flags['mode'] == item['metrics']['mode'] == plan['mode'] and flags['mode'] in ('train', 'evaluate')
            and not (folder/'human_partner').exists(), 'not a mechanical match')
    journal = read(folder/'journal_close.json')
    require(not journal.get('errors'), 'journal close failed')
    for name in ('events', 'transitions'):
        drained(journal[name], folder/(name + '.jsonl'))
    return folder


def peer_folder(tag):
    run_id, opponent = ALLOW[tag]
    folder = RUNS/run_id/'partner'
    for name in ('human_inputs.jsonl', 'human_capture_result.json', 'causal_physical_edges.jsonl'):
        require(not os.path.lexists(folder/name), 'human evidence present')
    for name in ('result.json', 'status.json'):
        row = read(folder/name)
        require(row['run_id'] == run_id and row['node_id'] == 'partner' and idle(row)
                and row['inputs_disabled'] and row['os_keys_verified'] and not row['error']
                and row['worker_exit_error'] is None and not row.get('status_publication_error')
                and row['status_publisher']['writer_alive'] is False
                and row['frozen_model_identity']['manifest_sha256'] == OPPONENTS[opponent], 'peer not settled')
        for key, filename in (('event_writer', 'events.jsonl'), ('input_event_writer', 'input_events.jsonl'),
                              ('private_event_writer', 'opponent_private.jsonl')):
            drained(row[key], folder/filename)
    return folder


def candidate(path):
    info = checked(path).stat()
    skip = (stat.FILE_ATTRIBUTE_COMPRESSED | stat.FILE_ATTRIBUTE_READONLY | stat.FILE_ATTRIBUTE_ENCRYPTED
            | stat.FILE_ATTRIBUTE_SPARSE_FILE | stat.FILE_ATTRIBUTE_OFFLINE)
    if info.st_size < MIN_BYTES or info.st_file_attributes & skip or info.st_mtime > END + 90:
        return None
    return info


def inventory(peer):
    records = None if peer else ledger()
    result, omitted = [], []
    for tag in ALLOW:
        try:
            base = peer_folder(tag) if peer else host_folder(tag, records)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            omitted.append([tag, str(exc)[:130]])
            continue
        for name in PARTNER if peer else HOST:
            path = base/name
            try:
                info = candidate(path)
            except FileNotFoundError:
                continue
            except (ValueError, OSError) as exc:
                omitted.append([tag, name, str(exc)[:100]])
                continue
            if info:
                result.append((info.st_size, tag, name, path, info))
    result.sort(key=lambda item: -item[0])
    return result, omitted


AUDIT = None


def emit(event, **info):
    line = json.dumps(dict(event=event, **info), ensure_ascii=True)
    if AUDIT:
        AUDIT.write(line + '\n')
        AUDIT.flush()
        os.fsync(AUDIT.fileno())
    print(line, flush=True)


class NTFS:
    def __init__(self):
        self.k = ctypes.WinDLL('kernel32', use_last_error=True)
        def bind(name, restype, *args):
            f = getattr(self.k, name)
            f.restype, f.argtypes = restype, args
            return f
        u, h, b, s, p = wt.DWORD, wt.HANDLE, wt.BOOL, wt.LPCWSTR, ctypes.c_void_p
        self.create = bind('CreateFileW', h, s, u, u, p, u, u, h)
        self.close = bind('CloseHandle', b, h)
        self.device = bind('DeviceIoControl', b, h, u, p, u, p, u, p, p)
        self.physical = bind('GetCompressedFileSizeW', u, s, p)
        self.flush = bind('FlushFileBuffers', b, h)
        priority = bind('SetPriorityClass', b, h, u)
        process = bind('GetCurrentProcess', h)()
        # IDLE_PRIORITY_CLASS and PROCESS_MODE_BACKGROUND_BEGIN also lower disk scheduling.
        if not priority(process, 0x40) or not priority(process, 0x00100000):
            raise ctypes.WinError(ctypes.get_last_error())
        fs = ctypes.create_unicode_buffer(64)
        flags, cluster, sector, unused1, unused2 = (u() for _ in range(5))
        addr = ctypes.byref
        vol = bind('GetVolumeInformationW', b, s, p, u, p, p, p, p, u)
        space = bind('GetDiskFreeSpaceW', b, s, p, p, p, p)
        require(bind('GetDriveTypeW', u, s)(ROOT.anchor) == 3
                and vol(ROOT.anchor, None, 0, None, None, addr(flags), fs, len(fs))
                and space(ROOT.anchor, addr(cluster), addr(sector), addr(unused1), addr(unused2))
                and fs.value.upper() == 'NTFS' and flags.value & 0x10 and 0 < cluster.value*sector.value <= 4096,
                'requires a fixed NTFS volume supporting file compression')

    def size(self, path):
        high = wt.DWORD()
        ctypes.set_last_error(0)
        low = self.physical(str(path), ctypes.byref(high))
        if low == 0xffffffff and ctypes.get_last_error():
            raise ctypes.WinError(ctypes.get_last_error())
        return (high.value << 32) | low

    def lock(self, path):
        import msvcrt
        # GENERIC_READ|WRITE for the compression control code. Deny writes and deletion
        # by others from the first digest through verification. No file creation.
        h = self.create(str(path), 0xc0000000, 1, None, 3, 0x00200000 | 0x08000000, None)
        if h == wt.HANDLE(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            fd = msvcrt.open_osfhandle(h, os.O_RDONLY | os.O_BINARY)
        except BaseException:
            self.close(h)
            raise
        return os.fdopen(fd, 'rb', buffering=0)

    def compress(self, stream):
        import msvcrt
        h = msvcrt.get_osfhandle(stream.fileno())
        fmt, returned = wt.WORD(1), wt.DWORD()
        # FSCTL_SET_COMPRESSION, COMPRESSION_FORMAT_DEFAULT. No byte writes.
        if not self.device(h, 0x0009c040, ctypes.byref(fmt), ctypes.sizeof(fmt), None, 0, ctypes.byref(returned), None):
            raise ctypes.WinError(ctypes.get_last_error())
        if not self.flush(h):
            raise ctypes.WinError(ctypes.get_last_error())


def stop():
    return any(os.path.lexists(RUNS/name) for name in ('STOP', 'PAUSE', 'analysis/night_1223/space_tools/stop'))


def process(fs, record):
    size, tag, name, file, before = record
    rel = file.relative_to(ROOT).as_posix()
    def same(s):
        return (s.st_size == size and s.st_nlink == 1 and s.st_ino != 0 and os.path.samestat(s, before))
    with fs.lock(file) as stream:
        current = candidate(file)
        require(current and same(current) and same(os.fstat(stream.fileno()))
                and current.st_mtime_ns == before.st_mtime_ns, 'file changed during inventory')
        initial = fs.size(file)
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if stop():
            raise InterruptedError('stop before compression')
        emit('before', path=rel, bytes=size, allocated=initial, sha256=digest)
        try:
            fs.compress(stream)
        finally:
            # Even a failed metadata operation must leave an independently checked receipt.
            stream.seek(0)
            check = hashlib.file_digest(stream, 'sha256').hexdigest()
            final = checked(file).stat()
            physical = fs.size(file)
            valid = same(final) and same(os.fstat(stream.fileno())) and check == digest
            compressed = bool(final.st_file_attributes & stat.FILE_ATTRIBUTE_COMPRESSED)
            emit('after', path=rel, before_sha256=digest, after_sha256=check, bytes=final.st_size,
                 allocated_before=initial, allocated_after=physical, saved=initial-physical,
                 verified=valid, compressed=compressed)
            require(valid, 'identity, length or digest changed, stop immediately')
    require(compressed, 'NTFS did not confirm compression')
    return initial - physical


def main():
    global AUDIT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partner', action='store_true')
    parser.add_argument('--apply', action='store_true', help='without this flag, metadata preview only')
    parser.add_argument('--count', type=int, default=1)
    parser.add_argument('--seconds', type=int, default=120)
    parser.add_argument('--goal-gib', type=int, default=0)
    args = parser.parse_args()
    require(1 <= args.count <= 500 and 5 <= args.seconds <= 900 and 0 <= args.goal_gib <= 200, 'invalid limits')
    require(sys.platform == 'win32' and sys.version_info >= (3,11), 'Windows Python 3.11+ required')
    require(not stop(), 'stop marker present')
    fs = NTFS()
    if args.apply and not args.partner:
        report = checked(RUNS/'analysis/night_1223/space_tools', directory=True)/('host_' + str(time.time_ns()) + '.jsonl')
        AUDIT = report.open('x', encoding='ascii')
    start = time.monotonic()
    queue, omitted = inventory(args.partner)
    emit('inventory', partner=args.partner, apply=args.apply, files=len(queue), bytes=sum(q[0] for q in queue),
         omitted=omitted, free=shutil.disk_usage(ROOT).free, first=[q[3].relative_to(ROOT).as_posix() for q in queue[:3]])
    saved, count, reason = 0, 0, 'preview'
    if args.apply:
        reason = 'queue_end'
        for record in queue:
            if stop():
                reason = 'stopped'
                break
            if time.monotonic() - start >= args.seconds or count >= args.count:
                reason = 'limit'
                break
            free = shutil.disk_usage(ROOT).free
            if args.goal_gib and free >= args.goal_gib*GIB:
                reason = 'goal'
                break
            require(free > max(2*GIB, record[0]*2), 'insufficient NTFS working space')
            saved += process(fs, record)
            count += 1
            time.sleep(.12)
    emit('done', reason=reason, count=count, saved=saved, free=shutil.disk_usage(ROOT).free)


if __name__ == '__main__':
    try:
        main()
    finally:
        if AUDIT:
            AUDIT.close()
