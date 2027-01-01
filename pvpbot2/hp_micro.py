"""Read-only HP micro-samples and pure interval ledger, without reward inference."""
from collections import deque
import json
import math
import os
from pathlib import Path
import subprocess
import struct
import sys
import threading
import time
import uuid
from .async_line_writer import BoundedLineWriter
from .stage_timing import StageTiming


ACTORS=('self','enemy')


class HPHistory:
    """Pure actual-sample ledger. Unknown ranges never become fabricated events."""
    def __init__(self,*,max_gap_s=.020,max_records=1200):
        self.max_gap_s=max_gap_s
        self.stream_id=uuid.uuid4().hex
        self.rows=deque(maxlen=max_records)

    def append(self,row):
        if self.rows and row['at']<=self.rows[-1]['at']:
            raise ValueError('HP micro timestamps must increase')
        if self.rows and row['sequence']<=self.rows[-1]['sequence']:
            raise ValueError('HP micro sample sequence must increase')
        self.rows.append(row)

    @staticmethod
    def endpoint(row):
        if row is None:return {actor:None for actor in ACTORS}
        return {actor:dict(hp=slot.get('hp'),max_hp=slot.get('max_hp'),identity=slot.get('identity'),
                           at=row['at'],valid=bool(slot.get('valid')),
                           slot_read_at=slot.get('read_at'),sample_sequence=row['sequence'])
                for actor,slot in zip(ACTORS,row['slots'])}

    def interval(self,from_at,through_at,*,source_error=None):
        rows=list(self.rows)
        before=None if from_at is None else next((r for r in reversed(rows) if r['at']<=from_at),None)
        end=next((r for r in reversed(rows) if r['at']<=through_at),None)
        selected=[r for r in rows if (from_at is None or from_at<r['at']) and r['at']<=through_at]
        covered=([before] if before is not None else [])+selected
        if from_at is None:covered=[] if end is None else [end]
        reasons=[];events=[];invalid_ranges=[]
        if from_at is None:reasons.append('initial_control_row_without_previous_endpoint')
        elif through_at<=from_at:reasons.append('non_increasing_control_interval')
        if before is None:reasons.append('missing_start_micro_sample')
        if end is None:reasons.append('missing_end_micro_sample')
        if not rows or rows[-1]['at']<=through_at:reasons.append('publication_watermark_not_past_control_end')
        if source_error:reasons.append('micro_source_error')
        gaps=[b['at']-a['at'] for a,b in zip(covered,covered[1:])]
        if before is not None and from_at is not None:gaps.append(from_at-before['at'])
        if end is not None:gaps.append(through_at-end['at'])
        max_gap=max(gaps,default=None)
        if max_gap is not None and max_gap>self.max_gap_s:reasons.append('micro_sampling_gap')
        for row in covered:
            for actor,slot in zip(ACTORS,row['slots']):
                if not slot.get('valid'):
                    invalid_ranges.append(dict(actor=actor,at=row['at'],reason=slot.get('error','invalid_sample')))
        for old,new in zip(covered,covered[1:]):
            for actor_index,(actor,a,b) in enumerate(zip(ACTORS,old['slots'],new['slots'])):
                if not a.get('valid') or not b.get('valid'):continue
                if a['identity']!=b['identity'] or a['max_hp']!=b['max_hp']:
                    invalid_ranges.append(dict(actor=actor,from_at=old['at'],through_at=new['at'],
                        reason='identity_or_max_hp_changed',before=dict(identity=a['identity'],max_hp=a['max_hp']),
                        after=dict(identity=b['identity'],max_hp=b['max_hp'])))
                    continue
                if a['hp']!=b['hp']:
                    events.append(dict(actor=actor,at=new['at'],old=a['hp'],new=b['hp'],max_hp=b['max_hp'],
                        identity=b['identity'],previous_sample_at=old['at'],sample_sequence=new['sequence'],
                        event_seq=new['sequence']*2+actor_index,
                        kind='damage' if b['hp']<a['hp'] else 'healing',
                        reliable_interval=new['at']-old['at']<=self.max_gap_s))
        if invalid_ranges:reasons.append('invalid_or_changed_actor')
        return dict(from_at=from_at,through_at=through_at,complete=not reasons,events=events,
                    stream_id=self.stream_id,watermark_at=None if not rows else rows[-1]['at'],
                    max_gap_limit_s=self.max_gap_s,end_age_s=None if end is None else through_at-end['at'],
                    max_gap_s=max_gap,max_allowed_gap_s=self.max_gap_s,start=self.endpoint(before),end=self.endpoint(end),
                    sample_count=len(selected),first_sample_at=None if not selected else selected[0]['at'],
                    last_sample_at=None if end is None else end['at'],
                    endpoint_age_s=None if end is None else through_at-end['at'],
                    publication_watermark=None if not rows else rows[-1]['at'],
                    reasons=reasons,invalid_ranges=invalid_ranges,source_error=source_error,
                    semantics='actual_HP_detections_by_local_completed_micro_batch_time',
                    zero_hp_observed_actors=sorted({e['actor'] for e in events if e['new']==0} |
                        {actor for actor,v in self.endpoint(end).items() if v and v['valid'] and v['hp']==0}))


class HPMicroSampler:
    def __init__(self,output:Path,*,period_s=.005,max_gap_s=.020,reader_factory=None):
        if not .001<=period_s<=.05:raise ValueError('HP micro period must be in [.001, .05]')
        self.output=Path(output);self.period_s=period_s;self.reader_factory=reader_factory
        self.history=HPHistory(max_gap_s=max_gap_s)
        self.condition=threading.Condition();self.stop_event=threading.Event()
        self.thread=None;self.error=None;self.ready=False;self.count=0
        self.log_writer=BoundedLineWriter(self.output/'hp_micro_samples.jsonl',max_records=1024,
            max_bytes=8*1024*1024,flush_interval_s=.1,on_error=self._writer_failed)
        self.timing=StageTiming('hp_micro_sampler',slow_cycle_s=max_gap_s,
                                sleep_limit_s=max(.010,period_s*1.5))
        self.stats=dict(period_requested_s=period_s,max_allowed_gap_s=max_gap_s,
                        clock='local_perf_counter',wait_method='time.sleep_high_resolution_Windows_Python312',
                        frames=0,max_gap_s=0,missed_schedule_slots=0,invalid_actor_samples=0)

    def _writer_failed(self,reason):
        if self.error is None:self.error='hp_micro_log:'+reason
        self.stop_event.set()
        with self.condition:self.condition.notify_all()

    def start(self):
        self.output.mkdir(parents=True,exist_ok=True)
        self.thread=threading.Thread(target=self._run,name='hp_micro_200hz',daemon=True)
        self.thread.start()
        deadline=time.perf_counter()+15
        with self.condition:
            while not self.ready:
                if self.error:raise RuntimeError(self.error)
                remaining=deadline-time.perf_counter()
                if remaining<=0:raise TimeoutError('HP micro reader initialization timeout')
                self.condition.wait(remaining)

    @staticmethod
    def read_pair(reader):
        slots=[]
        for slot,actor in enumerate(ACTORS):
            started=time.perf_counter()
            values=dict(actor=actor,slot=slot,identity=None,hp=None,max_hp=None,valid=False,error=None,read_started=started)
            try:
                character=reader.read_slot_character_pointer(slot)
                identity=reader.pm.read_ulonglong(character+8)
                values['identity']=identity
                container=reader.pm.read_ulonglong(character+0x190)
                resource=reader.pm.read_ulonglong(container)
                if reader.pm.read_ulonglong(resource+8)!=character:raise ValueError('resource_owner_mismatch')
                hp,max_hp=struct.unpack('<ii',reader.pm.read_bytes(resource+0x138,8))
                values.update(hp=hp,max_hp=max_hp)
                character_after=reader.read_slot_character_pointer(slot)
                if character_after!=character or reader.pm.read_ulonglong(character+8)!=identity:
                    raise ValueError('character_identity_changed_during_micro_read')
                if identity in (0,0xffffffffffffffff) or not (0<max_hp<=100000 and 0<=hp<=max_hp):
                    raise ValueError('invalid_HP_or_identity_range')
                values.update(identity=identity,hp=hp,max_hp=max_hp,valid=True)
            except Exception as exc:values['error']=repr(exc)
            values['read_at']=time.perf_counter();slots.append(values)
        return slots

    def _run(self):
        reader=None;began=time.perf_counter();cpu_begin=time.thread_time()
        self.stats['started_at']=began
        try:
            self.log_writer.start()
            if self.reader_factory is None:
                from pvpbot.memory.elden_ring import EldenRingMemoryReader
                reader=EldenRingMemoryReader(trusted_initial_full_slots=())
            else:reader=self.reader_factory()
            deadline=time.perf_counter();previous=None
            while not self.stop_event.is_set():
                self.log_writer.check()
                self.timing.begin_cycle(self.count);self.timing.enter('read')
                started=time.perf_counter();slots=self.read_pair(reader);ended=time.perf_counter()
                self.timing.enter('row_build')
                interval=None if previous is None else ended-previous
                row=dict(sequence=self.count,started_at=started,at=ended,interval_s=interval,
                          read_duration_s=ended-started,slots=slots)
                self.timing.enter('encode')
                encoded=json.dumps(row,separators=(',',':'))+'\n'
                self.timing.enter('log_enqueue')
                self.log_writer.enqueue(encoded,sequence=row['sequence'],observed_at=ended)
                self.log_writer.check()
                self.timing.enter('publish_lock')
                with self.condition:
                    self.history.append(row);self.count+=1;self.ready=True;self.condition.notify_all()
                self.timing.enter('schedule')
                if interval is not None:self.stats['max_gap_s']=max(self.stats['max_gap_s'],interval)
                self.stats['invalid_actor_samples']+=sum(not slot['valid'] for slot in slots)
                previous=ended;deadline+=self.period_s
                now=time.perf_counter()
                if deadline<=now:
                    skipped=int((now-deadline)//self.period_s)+1
                    self.stats['missed_schedule_slots']+=skipped;deadline+=skipped*self.period_s
                # Python 3.12 uses Windows high-resolution waitable timers;
                # Event.wait(.005) would inherit coarse timer granularity.
                self.timing.enter('sleep')
                time.sleep(max(0,deadline-time.perf_counter()))
                self.timing.end_cycle()
        except BaseException as exc:
            self.error=repr(exc)
            with self.condition:self.condition.notify_all()
        finally:
            self.timing.end_cycle(error=self.error)
            if reader is not None:reader.close()
            ended=time.perf_counter();cpu=time.thread_time()-cpu_begin
            self.stats.update(frames=self.count,ended_at=ended,elapsed_s=ended-began,
                              thread_cpu_s=cpu,thread_cpu_fraction=cpu/max(ended-began,1e-9),error=self.error)
            self.stats['stage_timing']=self.timing.snapshot()

    def interval(self,from_at,through_at,*,timeout=.020):
        deadline=time.perf_counter()+timeout
        with self.condition:
            while not self.error and not self.stop_event.is_set() and (
                    not self.history.rows or self.history.rows[-1]['at']<=through_at):
                remaining=deadline-time.perf_counter()
                if remaining<=0:break
                self.condition.wait(remaining)
            return self.history.interval(from_at,through_at,source_error=self.error)

    def close(self):
        self.stop_event.set()
        with self.condition:self.condition.notify_all()
        if self.thread:self.thread.join(timeout=2)
        failures=[]
        if self.thread and self.thread.is_alive():failures.append('HP micro reader did not stop')
        try:self.log_writer.close(timeout=2)
        except Exception as exc:failures.append(repr(exc))
        finally:
            self.stats['log_writer']=self.log_writer.snapshot()
            self.stats['error']=self.error
            self.stats['cleanup_errors']=list(failures)
            (self.output/'hp_micro_summary.json').write_text(json.dumps(self.stats,indent=2)+'\n',encoding='utf-8')
        if failures:raise RuntimeError('hp_micro_cleanup_failed:'+repr(failures))


class HPProcessSampler:
    """Optional process-isolated source with the ``HPMicroSampler`` interface.

    The child owns only game-memory reads and the 200 Hz scheduler.  This
    parent remains the sole owner of ``HPHistory`` and writes the existing
    JSONL format asynchronously, so all interval, watermark, HP-event and
    identity semantics remain those of ``HPHistory``.  It is deliberately not
    selected by default; LiveSampler integration is an explicit later choice.
    """

    SCHEMA = 'pvpbot2_hp_micro_pipe_v1'

    def __init__(self, output: Path, *, period_s=.005, max_gap_s=.020, popen_factory=None):
        if not .001 <= period_s <= .05:
            raise ValueError('HP micro period must be in [.001, .05]')
        self.output = Path(output)
        self.period_s, self.max_gap_s = period_s, max_gap_s
        self.history = HPHistory(max_gap_s=max_gap_s)
        self.condition, self.stop_event = threading.Condition(), threading.Event()
        self.error = None
        self.ready = False
        self.count = 0
        self.process = None
        self.thread = None
        self._stderr = None
        self._popen_factory = subprocess.Popen if popen_factory is None else popen_factory
        self._close_method = None
        self.log_writer = BoundedLineWriter(self.output/'hp_micro_samples.jsonl', max_records=1024,
            max_bytes=8*1024*1024, flush_interval_s=.1, on_error=self._writer_failed)
        self.timing = StageTiming('hp_micro_process_receiver', slow_cycle_s=max_gap_s,
            sleep_limit_s=max(.010, period_s*1.5))
        self.stats = dict(schema=self.SCHEMA, source='separate_python_process', period_requested_s=period_s,
            max_allowed_gap_s=max_gap_s, clock='same_host_perf_counter', frames=0, max_gap_s=0.,
            pipe_last_received_at=None, pipe_last_age_s=None, pipe_max_age_s=0.,
            pipe_late_records=0, pipe_late_max_age_s=0., child_missed_schedule_slots=0, invalid_actor_samples=0,
            protocol_errors=0, close_method=None, child_pid=None, child_returncode=None,
            child_runtime=None, child_slow_cycle_limit_s=max_gap_s,
            child_slow_cycle_count=0, child_slow_cycles_dropped=0)
        self._child_slow_cycles = deque(maxlen=128)

    def _set_error(self, reason):
        if self.error is None:
            self.error = str(reason)
            self.stop_event.set()
        with self.condition:
            self.condition.notify_all()

    def _writer_failed(self, reason):
        self._set_error('hp_micro_log:' + reason)

    @staticmethod
    def _finite(value):
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

    def _validate_row(self, row):
        if not isinstance(row, dict) or type(row.get('sequence')) is not int or row['sequence'] < 0:
            raise ValueError('invalid micro sequence')
        if not self._finite(row.get('started_at')) or not self._finite(row.get('at')) or row['at'] < row['started_at']:
            raise ValueError('invalid micro timestamps')
        if not isinstance(row.get('slots'), list) or len(row['slots']) != len(ACTORS):
            raise ValueError('invalid micro slots')
        for slot, actor in zip(row['slots'], ACTORS):
            if not isinstance(slot, dict) or slot.get('actor') != actor or type(slot.get('valid')) is not bool:
                raise ValueError('invalid micro slot shape')
            if not self._finite(slot.get('read_at')) or not row['started_at'] <= slot['read_at'] <= row['at']:
                raise ValueError('invalid micro slot timestamp')
            if slot['valid']:
                values = (slot.get('identity'), slot.get('hp'), slot.get('max_hp'))
                if (any(type(value) is not int for value in values) or slot['identity'] in (0, 0xffffffffffffffff)
                        or not 0 <= slot['hp'] <= slot['max_hp'] or not 0 < slot['max_hp'] <= 100000):
                    raise ValueError('invalid valid micro slot values')

    def start(self):
        if self.process is not None:
            raise RuntimeError('HP process sampler already started')
        self.output.mkdir(parents=True, exist_ok=True)
        self.log_writer.start()
        root = Path(__file__).resolve().parents[1]
        worker = root/'scripts'/'hp_micro_worker.py'
        self._stderr = (self.output/'hp_micro_worker.stderr.log').open('w', encoding='utf-8')
        kwargs = {}
        interpreter = sys.executable
        if os.name == 'nt':
            # This short read-only source owns the 5 ms HP clock.  Explicitly
            # Prefer this short read over the ABOVE_NORMAL controllers. Real
            # peer evidence showed 16.8 ms wake lateness with a 0.15 ms read;
            # use HIGH (never REALTIME), retaining the same 20 ms gap guard.
            kwargs['creationflags'] = subprocess.CREATE_NO_WINDOW | subprocess.HIGH_PRIORITY_CLASS
            self.stats['requested_child_priority'] = 'HIGH'
            info = subprocess.STARTUPINFO(); info.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            info.wShowWindow = subprocess.SW_HIDE; kwargs['startupinfo'] = info
            interpreter = getattr(sys, '_base_executable', sys.executable)
            kwargs['env'] = dict(os.environ, __PYVENV_LAUNCHER__=sys.executable)
        try:
            self.process = self._popen_factory([interpreter, '-u', str(worker), '--period-s', str(self.period_s),
                                                '--slow-cycle-s', str(self.max_gap_s)],
                cwd=str(root), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._stderr,
                text=True, encoding='utf-8', bufsize=1, close_fds=True, **kwargs)
            self.stats['child_pid'] = self.process.pid
            self.thread = threading.Thread(target=self._watch, name='hp_micro_process_receiver', daemon=True)
            self.thread.start()
            deadline = time.perf_counter()+15
            with self.condition:
                while not self.ready:
                    if self.error:
                        raise RuntimeError(self.error)
                    remaining = deadline-time.perf_counter()
                    if remaining <= 0:
                        raise TimeoutError('HP micro process did not publish an actual sample')
                    self.condition.wait(remaining)
        except BaseException:
            # Preserve the actual startup failure (reader/ready/protocol),
            # even if best-effort child cleanup also encounters a fault.
            try:
                self.close()
            except Exception:
                pass
            raise

    def _receive(self, message):
        if message.get('schema') != self.SCHEMA or message.get('event') != 'sample':
            raise ValueError('unexpected HP micro pipe message')
        if self.process is None or message.get('pid') != self.process.pid:
            raise ValueError('HP micro child PID mismatch')
        row = message.get('row')
        self._validate_row(row)
        received_at = time.perf_counter()
        age = received_at-row['at']
        # ``row['at']`` is the child-owned completed-read time.  A delayed
        # pipe delivery remains a real history sample, so retain that time and
        # let HPHistory's source-gap, watermark and endpoint rules decide
        # whether a particular control interval is complete.  Only a future
        # timestamp is impossible on the same-host perf_counter clock.
        if age < 0:
            raise RuntimeError('hp_micro_pipe_future_timestamp')
        # Reject the stream before handing it to the async writer.  Otherwise
        # a duplicate child row would turn a local format error into a later
        # writer fault after its predecessor has already been persisted.
        with self.condition:
            if self.history.rows and (row['sequence'] <= self.history.rows[-1]['sequence']
                                      or row['at'] <= self.history.rows[-1]['at']):
                raise ValueError('non-increasing HP micro sequence or timestamp')
        self.timing.begin_cycle(self.count); self.timing.enter('encode')
        self.log_writer.enqueue(json.dumps(row, separators=(',', ':'))+'\n', sequence=row['sequence'], observed_at=row['at'])
        self.log_writer.check(); self.timing.enter('publish_lock')
        with self.condition:
            self.history.append(row)
            self.count += 1
            self.ready = True
            self.condition.notify_all()
        self.stats['frames'] = self.count
        self.stats['pipe_last_received_at'] = received_at
        self.stats['pipe_last_age_s'] = age
        self.stats['pipe_max_age_s'] = max(self.stats['pipe_max_age_s'], age)
        if age > self.max_gap_s:
            # Diagnostic only: this is delivery backlog, not a fabricated
            # source gap and not a reason to retimestamp or discard the row.
            self.stats['pipe_late_records'] += 1
            self.stats['pipe_late_max_age_s'] = max(self.stats['pipe_late_max_age_s'], age)
        self.stats['max_gap_s'] = max(self.stats['max_gap_s'], row.get('interval_s') or 0.)
        self.stats['child_missed_schedule_slots'] += int(message.get('missed_schedule_slots', 0))
        self.stats['invalid_actor_samples'] += sum(not slot['valid'] for slot in row['slots'])
        self.timing.end_cycle()

        # The child sends its process/thread priority and GC mode once, with
        # its first raw sample.  Retain it as diagnostic provenance only; it
        # never affects sampling, validity, reward, or publication semantics.
        runtime = message.get('child_runtime')
        if runtime is not None:
            if not isinstance(runtime, dict):
                raise ValueError('invalid HP micro child runtime diagnostic')
            previous = self.stats['child_runtime']
            if previous is not None and previous != runtime:
                raise ValueError('HP micro child runtime diagnostic changed')
            self.stats['child_runtime'] = dict(runtime)

    def _receive_slow_cycle(self, message):
        if self.process is None or message.get('pid') != self.process.pid:
            raise ValueError('HP micro child PID mismatch')
        diagnostic = message.get('diagnostic')
        if not isinstance(diagnostic, dict):
            raise ValueError('invalid HP micro child slow-cycle diagnostic')
        if diagnostic.get('schema') != 'pvpbot2_hp_micro_slow_cycle_v1':
            raise ValueError('invalid HP micro child slow-cycle schema')
        sequence = diagnostic.get('sequence')
        if type(sequence) is not int or sequence < 0:
            raise ValueError('invalid HP micro child slow-cycle sequence')
        if not isinstance(diagnostic.get('reasons'), list) or not diagnostic['reasons']:
            raise ValueError('invalid HP micro child slow-cycle reasons')
        if len(self._child_slow_cycles) == self._child_slow_cycles.maxlen:
            self.stats['child_slow_cycles_dropped'] += 1
        self._child_slow_cycles.append(dict(diagnostic))
        self.stats['child_slow_cycle_count'] += 1

    def diagnostics_snapshot(self):
        """Bounded child-process provenance and slow-cycle evidence."""
        snapshot = dict(self.stats)
        snapshot['child_runtime'] = (None if self.stats['child_runtime'] is None
                                     else dict(self.stats['child_runtime']))
        snapshot['child_slow_cycles'] = list(self._child_slow_cycles)
        return snapshot

    def _watch(self):
        try:
            for line in self.process.stdout:
                try:
                    message = json.loads(line)
                    event = message.get('event')
                    if event == 'error':
                        raise RuntimeError('hp_micro_child:' + str(message.get('error', 'unknown')))
                    if event == 'sample':
                        self._receive(message)
                    elif event == 'slow_cycle':
                        self._receive_slow_cycle(message)
                    else:
                        raise ValueError('unexpected HP micro pipe message')
                except BaseException as exc:
                    self.stats['protocol_errors'] += 1
                    self._set_error('hp_micro_pipe:' + repr(exc))
                    return
        except (OSError, ValueError) as exc:
            self._set_error('hp_micro_pipe:' + repr(exc))
        finally:
            if not self.stop_event.is_set() and self.error is None:
                self._set_error('hp_micro_pipe_eof')

    def interval(self, from_at, through_at, *, timeout=.020):
        deadline = time.perf_counter()+timeout
        with self.condition:
            while not self.error and not self.stop_event.is_set() and (
                    not self.history.rows or self.history.rows[-1]['at'] <= through_at):
                remaining = deadline-time.perf_counter()
                if remaining <= 0:
                    break
                self.condition.wait(remaining)
            return self.history.interval(from_at, through_at, source_error=self.error)

    def close(self):
        self.stop_event.set()
        process = self.process
        failures = []
        if process is not None:
            try:
                if process.stdin is not None:
                    process.stdin.write(json.dumps({'event': 'stop'})+'\n'); process.stdin.flush(); process.stdin.close()
            except (OSError, ValueError):
                pass
            try:
                process.wait(timeout=2)
                self._close_method = 'stop_pipe'
            except subprocess.TimeoutExpired:
                process.terminate(); self._close_method = 'terminate_timeout'
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    process.kill(); self._close_method = 'kill_timeout'; process.wait(timeout=1)
            if self.thread:
                self.thread.join(timeout=.5)
            if self.thread and self.thread.is_alive():
                failures.append('hp_micro_pipe_receiver_did_not_stop')
            self.stats['child_returncode'] = process.returncode
            if process.stdout is not None:
                process.stdout.close()
        try:
            self.log_writer.close(timeout=2)
        except Exception as exc:
            failures.append(repr(exc))
        finally:
            self.stats['close_method'] = self._close_method
            self.stats['error'] = self.error
            self.stats['cleanup_errors'] = list(failures)
            self.stats['log_writer'] = self.log_writer.snapshot()
            self.stats['stage_timing'] = self.timing.snapshot()
            if self._stderr is not None:
                self._stderr.close()
            self.output.mkdir(parents=True, exist_ok=True)
            (self.output/'hp_micro_summary.json').write_text(
                json.dumps(self.diagnostics_snapshot(), indent=2)+'\n', encoding='utf-8')
        if failures:
            raise RuntimeError('hp_micro_cleanup_failed:'+repr(failures))
