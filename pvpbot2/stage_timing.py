"""Bounded, single-writer sampling timings; no IO, sleep, locks or GC changes.

Snapshots may be taken by the lifecycle thread while the writer is blocked.
They do not wait for that writer and do not claim globally atomic counters.
"""
from collections import deque
import threading
import time


VERSION = "bounded_sampling_stage_timing_v1"


class StageTiming:
    def __init__(self, name, *, slow_stage_s=.010, slow_cycle_s=.075,
                 sleep_limit_s=.075, max_events=128,
                 clock=time.perf_counter, cpu_clock=time.thread_time):
        if max_events < 1 or min(slow_stage_s, slow_cycle_s, sleep_limit_s) <= 0:
            raise ValueError("positive diagnostic bounds required")
        self.name = name
        self.clock, self.cpu_clock = clock, cpu_clock
        self.slow_stage_s, self.slow_cycle_s = slow_stage_s, slow_cycle_s
        self.sleep_limit_s = sleep_limit_s
        self.max_events = max_events
        self._slow = deque(maxlen=max_events)
        self._cycle = self._active = self._last = None
        self._stats = {}
        self._cycles = self._slow_count = self._dropped = 0
        self._owner_thread = None

    def begin_cycle(self, sequence):
        self._owner_thread = threading.get_ident()
        self._cycle = dict(sequence=sequence, started_at=self.clock(),
                           cpu_started=self.cpu_clock(), stages=[])

    def _finish_stage(self, at, cpu):
        active = self._active
        if active is None:
            return
        name, began, cpu_began = active
        wall_s, cpu_s = at-began, cpu-cpu_began
        record = dict(stage=name, started_at=began, ended_at=at,
                      wall_s=wall_s, thread_cpu_s=cpu_s,
                      non_cpu_wall_s=max(0., wall_s-cpu_s),
                      cpu_exceeds_wall=cpu_s>wall_s)
        stats = self._stats.setdefault(name, dict(count=0, wall_s=0., thread_cpu_s=0.,
                                                  max_wall_s=0., max_thread_cpu_s=0.))
        stats.update(count=stats['count']+1, wall_s=stats['wall_s']+wall_s,
                     thread_cpu_s=stats['thread_cpu_s']+cpu_s,
                     max_wall_s=max(stats['max_wall_s'], wall_s),
                     max_thread_cpu_s=max(stats['max_thread_cpu_s'], cpu_s))
        if self._cycle is not None:
            self._cycle['stages'].append(record)
        self._active = None

    def enter(self, stage):
        at, cpu = self.clock(), self.cpu_clock()
        self._finish_stage(at, cpu)
        self._active = (stage, at, cpu)

    def end_cycle(self, *, error=None):
        if self._cycle is None:
            return
        at, cpu = self.clock(), self.cpu_clock()
        self._finish_stage(at, cpu)
        cycle = self._cycle
        record = dict(sequence=cycle['sequence'], started_at=cycle['started_at'], ended_at=at,
                      wall_s=at-cycle['started_at'], thread_cpu_s=cpu-cycle['cpu_started'],
                      stages=cycle['stages'], error=error)
        record['non_cpu_wall_s'] = max(0., record['wall_s']-record['thread_cpu_s'])
        slow_stages = [s['stage'] for s in record['stages']
                       if s['wall_s'] > (self.sleep_limit_s if s['stage'] == 'sleep' else self.slow_stage_s)]
        record['slow_stages'] = slow_stages
        self._cycles += 1
        self._last = record
        if error or slow_stages or record['wall_s'] > self.slow_cycle_s:
            self._slow_count += 1
            if len(self._slow) == self.max_events:
                self._dropped += 1
            self._slow.append(record)
        self._active = self._cycle = None

    def snapshot(self):
        at = self.clock()
        active, cycle = self._active, self._cycle
        return dict(version=VERSION, name=self.name, sampled_at=at,
                    owner_thread=self._owner_thread, snapshot_globally_atomic=False,
                    cycles=self._cycles, slow_count=self._slow_count, dropped_slow_cycles=self._dropped,
                    max_events=self.max_events,
                    current_cycle=None if cycle is None else dict(sequence=cycle['sequence'],
                        started_at=cycle['started_at'], stages=list(cycle['stages'])),
                    active_stage=None if active is None else dict(stage=active[0], started_at=active[1],
                        elapsed_wall_s=at-active[1], cpu_started=active[2],
                        elapsed_thread_cpu_s=None,
                        cpu_note="active writer CPU cannot be measured from a foreign lifecycle thread"),
                    last_completed_cycle=self._last,
                    stage_totals={name: dict(values) for name, values in list(self._stats.items())},
                    slow_cycles=list(self._slow),
                    limits_are_diagnostic_not_control_gates=dict(stage_s=self.slow_stage_s,
                        cycle_s=self.slow_cycle_s, sleep_s=self.sleep_limit_s),
                    thread_cpu_may_be_quantized=True,
                    timing_semantics="local wall vs owner thread CPU; Windows CPU accounting may be coarse or exceed a short wall span; non_cpu_wall_s is an estimate, not proof of IO, waiting or stall causation")
