"""Child-only 200 Hz read source for the optional HPProcessSampler.

Its stdout is a bounded-by-backpressure stream of raw, locally timestamped
micro rows.  It does not infer rewards, write files, send input, or contact a
peer.  The parent owns HPHistory, persistence, validation and shutdown audit.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pvpbot2.hp_micro import HPMicroSampler


SCHEMA = 'pvpbot2_hp_micro_pipe_v1'
SLOW_CYCLE_SCHEMA = 'pvpbot2_hp_micro_slow_cycle_v1'


def runtime_diagnostics():
    """One small startup snapshot; it never changes child scheduling."""
    result = dict(pid=os.getpid(), gc_enabled=gc.isenabled(), platform=os.name)
    if os.name != 'nt':
        result['priority_error'] = 'Windows priority query unavailable'
        return result
    try:
        kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.GetCurrentThread.restype = ctypes.c_void_p
        kernel32.GetPriorityClass.argtypes = [ctypes.c_void_p]
        kernel32.GetPriorityClass.restype = ctypes.c_uint32
        kernel32.GetThreadPriority.argtypes = [ctypes.c_void_p]
        kernel32.GetThreadPriority.restype = ctypes.c_int
        priority_class = kernel32.GetPriorityClass(kernel32.GetCurrentProcess())
        thread_priority = kernel32.GetThreadPriority(kernel32.GetCurrentThread())
        if not priority_class:
            raise ctypes.WinError(ctypes.get_last_error())
        if thread_priority == 0x7fffffff:
            raise ctypes.WinError(ctypes.get_last_error())
        result.update(process_priority_class_value=int(priority_class),
                      process_priority_class={0x40: 'IDLE', 0x4000: 'BELOW_NORMAL',
                          0x20: 'NORMAL', 0x8000: 'ABOVE_NORMAL', 0x80: 'HIGH',
                          0x100: 'REALTIME'}.get(int(priority_class), 'UNKNOWN'),
                      thread_priority=int(thread_priority))
    except BaseException as exc:
        result['priority_error'] = repr(exc)
    return result


def emit(event, **payload):
    sys.stdout.write(json.dumps({'schema': SCHEMA, 'event': event, 'pid': os.getpid(), **payload},
                                separators=(',', ':'))+'\n')
    sys.stdout.flush()


def _stop_reader(stop_event):
    try:
        for line in sys.stdin:
            try:
                message = json.loads(line)
            except (TypeError, ValueError):
                continue
            if message.get('event') == 'stop':
                stop_event.set()
                return
    finally:
        stop_event.set()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--period-s', type=float, required=True)
    parser.add_argument('--slow-cycle-s', type=float, default=.020)
    parser.add_argument('--source-slot',type=int,default=1,choices=range(1,6))
    args = parser.parse_args(argv)
    if not .001 <= args.period_s <= .05:
        parser.error('period must be in [.001, .05]')
    if args.slow_cycle_s <= 0:
        parser.error('slow-cycle-s must be positive')
    stop_event = threading.Event()
    threading.Thread(target=_stop_reader, args=(stop_event,), name='hp_micro_stop_reader', daemon=True).start()
    reader = None
    try:
        from pvpbot.memory.elden_ring import EldenRingMemoryReader
        reader = EldenRingMemoryReader(trusted_initial_full_slots=())
        if args.source_slot != 1:
            original = reader.read_slot_character_pointer
            reader.read_slot_character_pointer = lambda i: original(args.source_slot if i == 1 else i)
        deadline, previous, sequence, missed = time.perf_counter(), None, 0, 0
        child_runtime = runtime_diagnostics()
        while not stop_event.is_set():
            scheduled_at = deadline
            started = time.perf_counter()
            start_lateness = max(0., started-scheduled_at)
            slots = HPMicroSampler.read_pair(reader)
            ended = time.perf_counter()
            row = dict(sequence=sequence, started_at=started, at=ended,
                       interval_s=None if previous is None else ended-previous,
                       read_duration_s=ended-started, slots=slots)
            emit_started = time.perf_counter()
            payload = dict(row=row, missed_schedule_slots=missed)
            if sequence == 0:
                payload['child_runtime'] = child_runtime
            emit('sample', **payload)
            emitted = time.perf_counter()
            sequence += 1
            previous = ended
            deadline += args.period_s
            schedule_lateness = max(0., emitted-deadline)
            missed = 0
            if deadline <= emitted:
                missed = int((emitted-deadline)//args.period_s)+1
                deadline += missed*args.period_s
            reasons = []
            if row['interval_s'] is not None and row['interval_s'] > args.slow_cycle_s:
                reasons.append('source_interval')
            if start_lateness > args.slow_cycle_s:
                reasons.append('wake_or_pre_read_lateness')
            if row['read_duration_s'] > args.slow_cycle_s:
                reasons.append('memory_read')
            if emitted-emit_started > args.slow_cycle_s:
                reasons.append('pipe_emit_flush')
            if schedule_lateness > args.slow_cycle_s or missed:
                reasons.append('post_emit_schedule_overrun')
            if reasons:
                emit('slow_cycle', diagnostic=dict(schema=SLOW_CYCLE_SCHEMA, sequence=row['sequence'],
                    scheduled_at=scheduled_at, started_at=started, ended_at=ended,
                    emitted_at=emitted, interval_s=row['interval_s'], start_lateness_s=start_lateness,
                    read_duration_s=row['read_duration_s'], emit_flush_s=emitted-emit_started,
                    post_emit_lateness_s=schedule_lateness, missed_schedule_slots=missed,
                    reasons=reasons))
            # Python 3.12 uses a high-resolution waitable timer for sleep on
            # Windows.  Event.wait at 5 ms can fall back to the coarse timer;
            # a normal stop may therefore take at most this one short cycle.
            time.sleep(max(0, deadline-time.perf_counter()))
    except BaseException as exc:
        try:
            emit('error', error=repr(exc))
        except (BrokenPipeError, OSError, ValueError):
            pass
        return 1
    finally:
        if reader is not None:
            reader.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
