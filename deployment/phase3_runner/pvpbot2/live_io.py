"""Fixed-clock, locally timestamped read-only sampling, separate from key pulses."""
from pathlib import Path
import json
import math
import os
import subprocess
import sys
import threading
import time

from .stage_timing import StageTiming
from .async_line_writer import BoundedLineWriter


class _SamplerWakeups:
    """Keep the sampling thread ahead of serializers on the same worker.

    Only the live peer's own sampling thread opts in. Keep normal process
    scheduling, absolute times, short interruptible sleeps and all original
    late-sample tests. Record actual sleep overshoot, including GIL reacquisition.
    """
    def __init__(self):
        self.schedule = dict(requested=False, changed=False, restored=False)
        self.cycles = 0
        self.late = 0
        self.worst = {}
        self.last = {}
        self.thread = None

    def begin(self):
        if os.name != 'nt':
            return
        import ctypes
        from ctypes import wintypes
        self.schedule['requested'] = True
        try:
            api = ctypes.WinDLL('kernel32', use_last_error=True)
            api.GetCurrentThread.restype = wintypes.HANDLE
            api.GetThreadPriority.argtypes = [wintypes.HANDLE]
            api.GetThreadPriority.restype = ctypes.c_int
            api.SetThreadPriority.argtypes = [wintypes.HANDLE, ctypes.c_int]
            api.SetThreadPriority.restype = wintypes.BOOL
            h = api.GetCurrentThread()
            before = api.GetThreadPriority(h)
            self.schedule.update(before=before, thread_id=threading.get_native_id())
            if before == 0x7fffffff:
                raise ctypes.WinError(ctypes.get_last_error())
            if before == 0:  # One step above the other normal worker threads.
                if not api.SetThreadPriority(h, 1):
                    raise ctypes.WinError(ctypes.get_last_error())
                self.thread = api, h, before
                self.schedule['changed'] = True
            self.schedule['effective'] = api.GetThreadPriority(h)
        except OSError as exc:
            self.schedule['error'] = str(exc)

    def end(self):
        if self.thread is not None:
            api, h, before = self.thread
            self.schedule['restored'] = bool(api.SetThreadPriority(h, before)
                                             and api.GetThreadPriority(h) == before)
            self.thread = None

    def sleep(self, seconds, *, sleeper=time.sleep, clock=time.perf_counter):
        begin = clock()
        sleeper(seconds)
        wake = clock()
        extra = wake - begin - seconds
        self.cycles += 1
        if extra > .001 or extra > self.worst.get('extra_s', 0.):
            event = dict(begin=begin, wake=wake, request_s=seconds, extra_s=extra)
            if extra > .001:
                self.last = event
                self.late += 1
            if extra > self.worst.get('extra_s', 0.):
                self.worst = event

    def snapshot(self):
        return dict(priority=dict(self.schedule), cycles=self.cycles, over_1ms=self.late,
                    peak=dict(self.worst), last_over_1ms=dict(self.last))


def _sleep_until_deadline(stop_event, deadline, *, clock=time.perf_counter, sleeper=time.sleep):
    """Keep the existing absolute deadline, polling stop every <=5ms sleep.

    Python 3.12 on Windows uses a high-resolution waitable timer for sleep;
    Event.wait may wake on a coarser schedule. Actual wake/stop latency still
    depends on OS scheduling, so observation-gap guards remain authoritative.
    """
    while not stop_event.is_set():
        remaining = deadline-clock()
        if remaining <= 0:
            return False
        sleeper(min(.005, remaining))
    return True


def validate_sampling_period(period_s, max_gap_s=None):
    if (isinstance(period_s, bool) or not isinstance(period_s, (int, float))
            or not math.isfinite(period_s) or period_s <= 0):
        raise ValueError('period_s must be finite and positive')
    if max_gap_s is None:
        max_gap_s = .075 if period_s == .05 else period_s * 1.5
    if (isinstance(max_gap_s, bool) or not isinstance(max_gap_s, (int, float))
            or not math.isfinite(max_gap_s) or max_gap_s < period_s):
        raise ValueError('max_gap_s must be finite and at least one sampling period')
    return float(period_s), float(max_gap_s)


def frozen_human_jitter(row, previous, limit, period):
    """Accept one late read only with consecutive, live observations and continuous HP."""
    if (not previous or previous.get('mode') != 'combat' or row.get('mode') != 'combat'
            or previous.get('external_gap') or previous.get('frozen_human_jitter')
            or row['sequence'] != previous['sequence'] + 1):
        return None
    start_gap = row['monotonic'] - previous['monotonic']
    read_gap = row['read_ended'] - previous['read_ended']
    if not (0 < min(start_gap, read_gap) and limit < max(start_gap, read_gap) <= 2 * period):
        return None
    micro = row.get('hp_micro') or {}
    if (micro.get('complete') is not True or micro.get('from_at') != previous['read_ended']
            or micro.get('through_at') != row['read_ended']):
        return None
    for item in (row, previous):
        state = item.get('input') or {}
        if (not state.get('enabled') or state.get('fault_reason')
                or state.get('control_owner') != 'policy' or len(item.get('slots', ())) < 2
                or not all(s.get('valid') for s in item['slots'][:2])):
            return None
    return dict(start_s=start_gap, read_s=read_gap, limit_s=limit,
                source=previous['sequence'], target=row['sequence'], trainable=False)


def mark_human_micro_gap(row):
    """Exclude a broken HP interval before both writing and publishing the row.

    Never mark a pre-existing camera gap as an HP-only gap. The peer still
    decides whether the original, incomplete window warrants an interruption.
    """
    micro = row.get('hp_micro')
    state = row.get('input') or {}
    if (row.get('mode') == 'opponent' and state.get('control_owner') == 'human'
            and state.get('human_capture_phase') == 'human_combat'
            and row.get('external_gap') is False and isinstance(micro, dict)
            and micro.get('complete') is False and micro.get('reasons') == ['micro_sampling_gap']):
        row.update(external_gap=True, human_hp_micro_gap_only=True, trainable=False)


class LiveSampler:
    def __init__(self, output: Path, *, period_s=.05, input_snapshot=lambda: {}, max_gap_s=None,
                 hp_micro=True,hp_micro_period_s=.005,hp_micro_max_gap_s=.020,hp_micro_source=None,
                 execution_pending=None,execution_observer=None,execution_failure=None,
                 human_recording_wakeups=False):
        period_s,max_gap_s=validate_sampling_period(period_s,max_gap_s)
        if (execution_pending is None)!=(execution_observer is None):
            raise ValueError('execution pending and observer callbacks must be supplied together')
        self.hp_micro_source = hp_micro_source or os.environ.get('PVPBOT2_HP_MICRO_SOURCE', 'thread')
        if self.hp_micro_source not in ('thread', 'process'):
            raise ValueError('HP micro source must be thread or process')
        self.output=Path(output); self.output.mkdir(parents=True,exist_ok=True)
        self.period_s=period_s;self.max_gap_s=max_gap_s;self.input_snapshot=input_snapshot
        self.condition=threading.Condition();self.stop_event=threading.Event()
        self.latest=None;self.error=None;self.rows=0;self.mode='maintenance'
        self.human_handoff=(os.environ.get('PVPBOT2_HUMAN_SAMPLE_HANDOFF')=='1'
                            and self.output.name=='learner')
        self.policy_pending=None
        self.policy_claimed=None
        self.track_human_dispatch=False
        self.human_read_completed=None
        self.human_recording_wakeups=human_recording_wakeups
        self.thread=None
        # Apply the existing bounded peer sampler scheduling to human recording
        # as well. No process/actor priority, cadence, input or HP clock change.
        self.wakeups = (_SamplerWakeups() if self.output.name == 'partner'
                        and (execution_observer is not None or human_recording_wakeups) else None)
        # These are execution proofs for an already sampled request, never extra
        # policy observations. The same memory reader/thread owns both reads.
        self.execution_pending=execution_pending;self.execution_observer=execution_observer
        self.execution_failure=execution_failure;self.execution_rows=0
        self.execution_period_s=.005;self.execution_read_budget_s=.002
        self.execution_deadline_skips=0;self.execution_deadline_overruns=0
        self.execution_log_writer=(None if execution_observer is None else BoundedLineWriter(
            self.output/'execution_samples.jsonl',max_records=128,max_bytes=8*1024*1024,
            flush_each=True,on_error=lambda reason:self._writer_failed('execution_log:'+reason)))
        self.log_writer=BoundedLineWriter(self.output/'samples.jsonl',max_records=128,
            max_bytes=8*1024*1024,flush_each=True,on_error=self._writer_failed)
        self.timing=StageTiming('control_sampler',slow_cycle_s=max_gap_s,
                                sleep_limit_s=max(.010,period_s*1.5))
        self.hp_micro=None
        if hp_micro:
            from .hp_micro import HPMicroSampler
            sampler_class = HPMicroSampler
            if self.hp_micro_source == 'process':
                from .hp_micro import HPProcessSampler
                sampler_class = HPProcessSampler
            self.hp_micro=sampler_class(self.output,period_s=hp_micro_period_s,max_gap_s=hp_micro_max_gap_s)

    def start(self):
        if self.hp_micro:self.hp_micro.start()
        self.thread=threading.Thread(target=self._run,name='fixed_game_sampler',daemon=True)
        self.thread.start()
        return self.wait_next(-1,timeout=15)

    def _writer_failed(self,reason):
        if self.error is None:self.error='control_log:'+reason
        self.stop_event.set()
        with self.condition:self.condition.notify_all()
        if self.execution_failure is not None:self.execution_failure(self.error)

    @staticmethod
    def _read_slots(reader):
        slots=[]
        for slot in (0,1):
            started=time.perf_counter();value=reader.read_slot(slot).to_dict()
            ended=time.perf_counter()
            value.update(read_started=started,read_ended=ended,sample_started=started,sample_ended=ended)
            slots.append(value)
        return slots

    def _wait_with_execution_proofs(self,reader,deadline,*,clock=time.perf_counter,sleeper=time.sleep):
        """Use idle time only; the next primary deadline is never rescheduled.

        A read cannot be preempted if Windows/memory IO stalls. Reserve the
        observed read cost plus 1ms, record overruns, and leave existing primary
        gap/freshness guards authoritative instead of fabricating samples.
        """
        next_check=clock()+self.execution_period_s
        while not self.stop_event.is_set():
            now=clock()
            if now>=deadline:return
            if now<next_check:
                sleeper(min(.005,next_check-now,deadline-now));continue
            next_check=now+self.execution_period_s
            self.execution_log_writer.check()
            if not self.execution_pending():continue
            if self.stop_event.is_set():return
            now=clock()
            if deadline-now<=self.execution_read_budget_s+.001:
                self.execution_deadline_skips+=1
                _sleep_until_deadline(self.stop_event,deadline,clock=clock,sleeper=sleeper)
                return
            policy=self.latest
            if policy is None:return
            started=clock();slots=self._read_slots(reader);ended=clock()
            # Never advance previous_end, rows, latest, or HP-micro intervals.
            row=dict(sequence=policy['sequence'],execution_sequence=self.execution_rows,
                execution_only=True,trainable=False,monotonic=started,read_ended=ended,
                wall_time=time.time(),mode=self.mode,slots=slots,input=self.input_snapshot(),
                policy_read_ended=policy['read_ended'],external_gap=policy['external_gap'],
                primary_deadline=deadline,primary_deadline_overrun_s=max(0.,ended-deadline))
            if not self.stop_event.is_set():self.execution_observer(row)
            self.execution_log_writer.enqueue(json.dumps(row,ensure_ascii=False)+'\n',
                sequence=self.execution_rows,observed_at=ended)
            self.execution_rows+=1
            completed=clock()
            self.execution_read_budget_s=max(self.execution_read_budget_s,(completed-started)*1.25)
            if completed>deadline:self.execution_deadline_overruns+=1

    def _next_deadline(self, deadline, started, published, row):
        """Keep the next real read when a slow key snapshot just crossed its deadline."""
        due = deadline + self.period_s
        if due > published:
            return due
        if (self.track_human_dispatch and self.human_handoff and row['mode']=='combat'
                and not row['external_gap'] and not row.get('frozen_human_jitter')
                and published < min(started+self.max_gap_s-.0035, due+.013)):
            # Do not round a small scheduling overrun up to an entire lost slot.
            # Keep the clock phase. _handoff shares the existing finite budget.
            return due
        return due + ((published-due)//self.period_s+1)*self.period_s

    def _handoff(self,previous,deadline,*,clock=time.perf_counter,sleep=time.sleep):
        """Use only the jitter allowance of this tick, never discard a row.

        The actor clears the pending sequence after submitting its action. If
        it overruns the budget, sample anyway. The original observation gap
        and action chronology checks still decide whether the row is usable.
        """
        if not self.human_handoff or previous is None:
            return 0.
        seq=self.rows-1
        # If publication itself ran late, the consumer may not yet have woken
        # to set policy_pending. Never publish twice over the unclaimed row.
        wait_claim=(getattr(self,'track_human_dispatch',False)
                    and self.latest is not None and self.latest['mode']=='combat')
        if self.policy_pending!=seq and not (wait_claim and self.policy_claimed!=seq):
            return 0.
        started=clock()
        end=min(previous+self.max_gap_s-.0035,deadline+.013)
        if wait_claim and self.latest.get('read_ended') is not None:
            # Budget the next actual read, not just its start. In the paired
            # replay a 10.57 ms handoff plus a 4.63 ms increase in read cost
            # made the snapshot arrive at 51.89 ms. Leave headroom for the
            # complete pair and scheduling, without enlarging the gap limit.
            read_reserve=max(.009, self.execution_read_budget_s+.002)
            end=min(end, self.latest['read_ended']+self.max_gap_s-read_reserve,
                    deadline+.007)
        while not self.stop_event.is_set() and (self.policy_pending==seq
                or (wait_claim and self.policy_claimed!=seq)):
            left=end-clock()
            if left<=0:break
            sleep(min(left,.0004))
        return max(0.,clock()-started)

    def _finish_human_read(self):
        # The policy can finish while the sampler is collecting the HP interval,
        # encoding or writing a row. Publish only the read cutoff here, never the
        # next observation. This lock is never held over game or journal I/O.
        with self.condition:
            ended=time.perf_counter()
            self.human_read_completed=(self.rows,ended)
            return ended

    def human_dispatch_cutoff(self, source_sequence):
        """Linearize admission against the primary read, not latest publication."""
        with self.condition:
            if self.error:raise RuntimeError(self.error)
            if self.stop_event.is_set():raise RuntimeError('human_sampler_stopped')
            mark=self.human_read_completed
            if mark is None or mark[0]<source_sequence:
                raise RuntimeError('human_sampler_missing_cutoff')
            if mark[0]==source_sequence:return None
            return (*mark,time.perf_counter())

    def _run(self):
        from pvpbot.memory.elden_ring import EldenRingMemoryReader
        retry_clock = (self.output.name=='learner' and
                       os.environ.get('PVPBOT2_PRIMARY_CLOCK_RETRY')=='1')
        if hasattr(self, 'primary_reader'):
            retry_clock = True
            primary_pair = self.primary_reader
        elif retry_clock:
            from .primary_clock import primary_pair
        reader=None
        try:
            self.log_writer.start()
            if self.execution_log_writer:self.execution_log_writer.start()
            reader=self.reader_factory() if hasattr(self,'reader_factory') else EldenRingMemoryReader(trusted_initial_full_slots=())
            reader.configure_policy_signal_slots(0,1)
            reader.configure_action_modifier_signal_slots(0,1)
            reader.configure_roll_iframe_signal_slots(0,1)
            if self.wakeups is not None:
                self.wakeups.begin()
            deadline=time.perf_counter();previous=None;previous_end=None
            while not self.stop_event.is_set():
                self.log_writer.check()
                if self.hp_micro and self.hp_micro.error:raise RuntimeError(self.hp_micro.error)
                self.timing.begin_cycle(self.rows);self.timing.enter('read')
                handoff=self._handoff(previous,deadline)
                started=time.perf_counter()
                if retry_clock:
                    slots, clock_retry = primary_pair(reader, started)
                else:
                    slots=self._read_slots(reader)
                ended=self._finish_human_read() if self.track_human_dispatch else time.perf_counter()
                # A cold/stalled read must not permanently disable idle proofs.
                # Recent costly reads reserve more time; normal primary reads
                # then reduce the reserve without moving their own deadlines.
                self.execution_read_budget_s=max(.002,self.execution_read_budget_s*.75,(ended-started)*1.25)
                wall_time=time.time();mode=self.mode
                self.timing.enter('input_snapshot')
                input_state=self.input_snapshot()
                self.timing.enter('row_build')
                row=dict(sequence=self.rows,monotonic=started,wall_time=wall_time,
                         read_ended=ended,mode=mode,slots=slots,input=input_state,
                         interval_s=None if previous is None else started-previous,
                         deadline_lateness_s=max(0,started-deadline),
                         missed_slots=0 if previous is None else max(0,round((started-previous)/self.period_s)-1),
                         external_gap=previous is not None and started-previous>self.max_gap_s)
                self.timing.enter('micro_interval')
                if self.human_handoff:row['human_policy_handoff_s']=handoff
                if retry_clock:row['primary_clock_retry']=clock_retry
                row['hp_micro']=None if self.hp_micro is None else self.hp_micro.interval(previous_end,ended)
                if self.human_recording_wakeups:
                    mark_human_micro_gap(row)
                if self.track_human_dispatch and self.human_handoff and self.latest is not None:
                    jitter=frozen_human_jitter(row,self.latest,self.max_gap_s,self.period_s)
                    if jitter is not None:
                        row['frozen_human_jitter']=jitter
                        # Keep the measured interval and slot count. Only the frozen
                        # player can consume this edge, never the training path.
                        row['external_gap']=False
                self.timing.enter('encode')
                encoded=json.dumps(row,ensure_ascii=False)+'\n'
                self.timing.enter('log_enqueue')
                self.log_writer.enqueue(encoded,sequence=row['sequence'],observed_at=ended)
                self.log_writer.check()
                if self.hp_micro and self.hp_micro.error:raise RuntimeError(self.hp_micro.error)
                self.timing.enter('publish_lock')
                with self.condition:
                    self.latest=row;self.rows+=1;self.condition.notify_all()
                self.timing.enter('schedule')
                previous=started;previous_end=ended
                published=time.perf_counter()
                deadline=self._next_deadline(deadline,started,published,row)
                self.timing.enter('sleep')
                if self.execution_observer is None:
                    sleeper = self.wakeups.sleep if self.wakeups is not None else time.sleep
                    _sleep_until_deadline(self.stop_event, deadline, sleeper=sleeper)
                elif self.wakeups is not None:
                    self._wait_with_execution_proofs(reader,deadline,sleeper=self.wakeups.sleep)
                else:self._wait_with_execution_proofs(reader,deadline)
                self.timing.end_cycle()
        except BaseException as exc:
            self.error=repr(exc)
            self.stop_event.set()
            with self.condition:self.condition.notify_all()
            if self.execution_failure is not None:self.execution_failure(self.error)
        finally:
            if self.wakeups is not None:
                self.wakeups.end()
            self.timing.end_cycle(error=self.error)
            if reader is not None:reader.close()

    def wait_next(self,sequence,timeout=.25):
        deadline=time.perf_counter()+timeout
        with self.condition:
            if self.error:raise RuntimeError(self.error)
            while self.latest is None or self.latest['sequence']<=sequence:
                if self.error:raise RuntimeError(self.error)
                remaining=deadline-time.perf_counter()
                if remaining<=0:raise TimeoutError('fresh game observation timeout')
                self.condition.wait(remaining)
            if self.error:raise RuntimeError(self.error)
            return self.latest

    def close(self):
        self.stop_event.set()
        if self.thread:self.thread.join(timeout=2)
        failures=[]
        if self.thread and self.thread.is_alive():failures.append('control_sampler_thread_did_not_stop')
        try:
            if self.hp_micro:self.hp_micro.close()
        except Exception as exc:failures.append(repr(exc))
        try:
            if self.execution_log_writer:self.execution_log_writer.close(timeout=2)
        except Exception as exc:failures.append(repr(exc))
        try:self.log_writer.close(timeout=2)
        except Exception as exc:failures.append(repr(exc))
        finally:
            (self.output/'sampler_timing.json').write_text(
                json.dumps(self.diagnostics_snapshot(),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        if failures:raise RuntimeError('sampling_cleanup_failed:'+repr(failures))

    def diagnostics_snapshot(self):
        """Nonblocking in-memory evidence, including a currently blocked stage."""
        return dict(control=self.timing.snapshot(),
                    peer_wakeups=self.wakeups.snapshot() if getattr(self,'wakeups',None) else None,
                    control_period_s=self.period_s,max_gap_s=self.max_gap_s,
                    control_wait={"method": "absolute_deadline_high_resolution_sleep",
                                  "maximum_requested_sleep_s": .005,
                                  "os_wakeup_latency_guaranteed": False},
                    hp_micro_source=self.hp_micro_source,
                    control_thread_alive=self.thread is not None and self.thread.is_alive(),
                    hp_micro=None if self.hp_micro is None else self.hp_micro.timing.snapshot(),
                    hp_micro_process=(None if self.hp_micro is None
                                      or not hasattr(self.hp_micro, 'diagnostics_snapshot')
                                      else self.hp_micro.diagnostics_snapshot()),
                    hp_micro_thread_alive=self.hp_micro is not None and self.hp_micro.thread is not None
                        and self.hp_micro.thread.is_alive(),
                    control_log_writer=self.log_writer.snapshot(),
                    execution_observer=dict(enabled=self.execution_observer is not None,
                        rows=self.execution_rows,period_s=self.execution_period_s,
                        read_budget_s=self.execution_read_budget_s,
                        primary_deadline_skips=self.execution_deadline_skips,
                        primary_deadline_overruns=self.execution_deadline_overruns,
                        log_writer=None if self.execution_log_writer is None else self.execution_log_writer.snapshot()),
                    hp_micro_log_writer=None if self.hp_micro is None else self.hp_micro.log_writer.snapshot(),
                    sampler_error=self.error)


class GameRecorder:
    """Review video in a separate process, sharing only observation metadata.

    WGC conversion callbacks and video compression never execute in the sampler's
    interpreter. Local perf_counter timestamps use the same Windows host clock;
    they must not be compared to the other computer's perf_counter values.
    """
    def __init__(self,output:Path,sampler:LiveSampler,fps=5,*,max_seconds=14400):
        self.output=Path(output).resolve();self.sampler=sampler;self.fps=float(fps)
        if not 0 < self.fps <= 60:raise ValueError('fps must be in (0, 60]')
        self.max_seconds=float(max_seconds)
        if not 0 < self.max_seconds <= 86400:raise ValueError('max_seconds must be in (0, 86400]')
        self.stop_event=threading.Event();self.thread=None;self.error=None
        self.ready_event=threading.Event()
        self.process=None;self.publisher=None;self._stderr=None
        self.first_frame=None;self.returncode=None;self.close_method=None

    def start(self):
        if self.process is not None:raise RuntimeError('recorder already started')
        self.output.mkdir(parents=True,exist_ok=True)
        root=Path(__file__).resolve().parents[1]
        self._stderr=(self.output/'video_worker.stderr.log').open('w',encoding='utf-8')
        kwargs={}
        interpreter=sys.executable
        if os.name=='nt':
            kwargs['creationflags']=subprocess.CREATE_NO_WINDOW
            info=subprocess.STARTUPINFO();info.dwFlags|=subprocess.STARTF_USESHOWWINDOW
            info.wShowWindow=subprocess.SW_HIDE;kwargs['startupinfo']=info
            # Windows venv python.exe is a redirector creating another process.
            # Invoke its base interpreter directly with the same venv marker,
            # so terminate()/kill() target the actual capture/encoding process.
            interpreter=getattr(sys,'_base_executable',sys.executable)
            kwargs['env']=dict(os.environ,__PYVENV_LAUNCHER__=sys.executable)
        try:
            self.process=subprocess.Popen(
                [interpreter,'-u',str(root/'scripts/record_video.py'),'--output',str(self.output),
                 '--fps',str(self.fps),'--max-seconds',str(self.max_seconds)],
                cwd=str(root),stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self._stderr,
                text=True,encoding='utf-8',bufsize=1,close_fds=True,**kwargs)
            self.thread=threading.Thread(target=self._watch,name='video_process_status',daemon=True)
            self.publisher=threading.Thread(target=self._publish,name='video_observation_metadata',daemon=True)
            self.thread.start();self.publisher.start()
            if not self.ready_event.wait(timeout=15):
                raise TimeoutError('video process did not confirm its first recorded frame')
            if self.error:raise RuntimeError(self.error)
            if self.first_frame is None:raise RuntimeError('video process exited before first frame')
            if self.first_frame['pid']!=self.process.pid:
                raise RuntimeError('capture process identity does not match its supervised PID')
            self._save_status()
        except BaseException:
            self.close()
            raise

    def _publish(self):
        sequence=-1
        try:
            while not self.stop_event.is_set():
                with self.sampler.condition:
                    row=self.sampler.latest
                    if row is None or row['sequence']==sequence:
                        self.sampler.condition.wait(timeout=.1)
                        continue
                message=dict(event='observation',sequence=row['sequence'],
                             monotonic=row['monotonic'],read_ended=row['read_ended'],
                             published_at=time.perf_counter())
                self.process.stdin.write(json.dumps(message)+'\n');self.process.stdin.flush()
                sequence=row['sequence']
        except (OSError,ValueError) as exc:
            if not self.stop_event.is_set():self.error=f'video metadata pipe: {exc!r}'

    def _watch(self):
        try:
            for line in self.process.stdout:
                try:message=json.loads(line)
                except (ValueError,TypeError):continue
                if message.get('event')=='ready':
                    self.first_frame=message;self.ready_event.set()
                elif message.get('event')=='error':
                    self.error=message.get('error','video worker failed');self.ready_event.set()
        except (OSError,ValueError) as exc:
            if not self.stop_event.is_set():self.error=f'video status pipe: {exc!r}'
        finally:
            if not self.stop_event.is_set() and self.error is None:
                self.error='video process exited unexpectedly'
            self.ready_event.set()

    def _save_status(self):
        (self.output/'video_process.json').write_text(json.dumps(dict(
            parent_pid=os.getpid(),worker_pid=None if self.process is None else self.process.pid,
            first_frame=self.first_frame,error=self.error,returncode=self.returncode,
            close_method=self.close_method,updated_at=time.perf_counter()),indent=2)+'\n',encoding='utf-8')

    def close(self):
        self.stop_event.set()
        process=self.process
        if process is not None:
            # Never wait indefinitely on a writer holding the stdin lock. Killing
            # a hung child first releases a blocked metadata-pipe write.
            if self.publisher:self.publisher.join(timeout=.5)
            if self.publisher and self.publisher.is_alive() and process.poll() is None:
                process.terminate();self.close_method='terminate_blocked_pipe'
            if process.stdin is not None:
                try:process.stdin.close()
                except (OSError,ValueError):pass
            try:
                process.wait(timeout=3)
                if self.close_method is None:self.close_method='stdin_eof'
            except subprocess.TimeoutExpired:
                process.terminate();self.close_method='terminate_timeout'
                try:process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    process.kill();self.close_method='kill_timeout';process.wait(timeout=1)
            self.returncode=process.returncode
            if self.thread:self.thread.join(timeout=.5)
            if process.stdout is not None:process.stdout.close()
        if self._stderr is not None:self._stderr.close()
        if self.output.exists():self._save_status()
