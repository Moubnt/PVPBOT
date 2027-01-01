"""Bounded, ordered file IO for already serialized sampling records.

Only the writer thread touches the stream. A successful enqueue is not a
durability claim: written and flushed watermarks are reported independently.
The queue lock is never held during open/write/flush/close. Import is inert.
"""
from __future__ import annotations

from collections import deque
import math
from pathlib import Path
import threading
import time

VERSION = 'bounded-sampling-file-io-v1'


class LineWriterError(RuntimeError):
    pass


class BoundedLineWriter:
    def __init__(self, path, *, max_records=1024, max_bytes=8*1024*1024,
                 flush_interval_s=.1, flush_each=False, on_error=None, opener=None):
        if type(max_records) is not int or max_records < 1 or type(max_bytes) is not int or max_bytes < 1:
            raise ValueError('positive queue record and byte limits required')
        if not math.isfinite(flush_interval_s) or flush_interval_s <= 0:
            raise ValueError('positive finite flush interval required')
        self.path=Path(path);self.max_records=max_records;self.max_bytes=max_bytes
        self.flush_interval_s=float(flush_interval_s);self.flush_each=bool(flush_each)
        self.on_error=on_error;self.opener=opener or self._open
        self.condition=threading.Condition();self.queue=deque()
        self.ready=threading.Event();self.finished=threading.Event();self.thread=None
        self.accepting=False;self.started=False;self.file_closed=False;self.error=None
        self.enqueued=self.written=self.flushed=0;self.pending_bytes=0
        self.peak_backlog=self.peak_pending_bytes=0
        self.last_enqueued=self.last_written=self.last_flushed=None
        self.inflight=None;self.active_stage=None;self.last_stage=None
        self.stage_max_wall_s={};self.flush_calls=0;self.failed_attempt=None

    def _open(self):
        return self.path.open('w',encoding='utf-8',newline='\n',buffering=65536)

    def _fault(self, reason):
        callback=None
        with self.condition:
            if self.error is None:
                self.error=str(reason);callback=self.on_error
            self.accepting=False
            self.condition.notify_all()
        # Never invoke external callbacks under the queue lock.
        if callback is not None:
            try:callback(self.error)
            except Exception:pass  # The original IO failure remains observable.

    def start(self, *, timeout=3.):
        with self.condition:
            if self.started:raise LineWriterError('writer already started')
            self.started=True;self.accepting=True
            self.thread=threading.Thread(target=self._run,name='jsonl_io:'+self.path.name,daemon=True)
            self.thread.start()
        if not self.ready.wait(timeout):
            self._fault('writer_open_timeout')
            raise LineWriterError(self.error)
        self.check()

    def check(self):
        with self.condition:
            error=self.error
        if error is not None:raise LineWriterError(error)

    def enqueue(self, line, *, sequence, observed_at):
        """Accept once without waiting for IO; never drop or replace a record."""
        if (not isinstance(line,str) or not line.endswith('\n') or '\n' in line[:-1]
                or type(sequence) is not int or sequence < 0
                or isinstance(observed_at,bool) or not isinstance(observed_at,(int,float))
                or not math.isfinite(observed_at)):
            self._fault('invalid_encoded_sampling_record')
            raise LineWriterError(self.error)
        size=len(line.encode('utf-8'))
        reason=None
        with self.condition:
            if self.error is not None:raise LineWriterError(self.error)
            if not self.started or not self.accepting:raise LineWriterError('writer is not accepting records')
            if self.last_enqueued is not None and (sequence != self.last_enqueued['sequence']+1
                    or observed_at <= self.last_enqueued['observed_at']):
                reason='nonconsecutive sampling record or clock'
            elif self.enqueued-self.written >= self.max_records or self.pending_bytes+size > self.max_bytes:
                reason='bounded_writer_queue_overflow'
            if reason is None:
                # str is immutable; later mutation of the source row cannot
                # change the accepted bytes. The active write counts in limits.
                mark=dict(sequence=sequence,observed_at=observed_at)
                self.queue.append((line,size,mark));self.enqueued+=1;self.pending_bytes+=size
                self.last_enqueued=mark
                self.peak_backlog=max(self.peak_backlog,self.enqueued-self.written)
                self.peak_pending_bytes=max(self.peak_pending_bytes,self.pending_bytes)
                self.condition.notify_all()
                return
            self.failed_attempt=dict(sequence=sequence,observed_at=observed_at,reason=reason)
            self.error=reason;self.accepting=False;self.condition.notify_all()
        if self.on_error is not None:
            try:self.on_error(reason)
            except Exception:pass
        raise LineWriterError(reason)

    def _begin_stage(self, name):
        with self.condition:
            self.active_stage=dict(stage=name,started_at=time.perf_counter(),
                                   sequence=None if self.inflight is None else self.inflight['sequence'])

    def _end_stage(self):
        now=time.perf_counter()
        with self.condition:
            stage=self.active_stage
            if stage is not None:
                self.last_stage=dict(**stage,ended_at=now,wall_s=now-stage['started_at'])
                self.stage_max_wall_s[stage['stage']]=max(self.stage_max_wall_s.get(stage['stage'],0.),
                                                       self.last_stage['wall_s'])
                self.active_stage=None

    def _flush(self, stream):
        self._begin_stage('flush')
        try:stream.flush()
        finally:self._end_stage()
        with self.condition:
            self.flushed=self.written
            self.last_flushed=None if self.last_written is None else dict(self.last_written)
            self.flush_calls+=1
            self.condition.notify_all()

    def flush_barrier(self, *, timeout=2.):
        """Wait, for a bounded time, until records accepted so far are flushed.

        This is a watermark, not a claim about records enqueued after the
        caller captured it and not an fsync/power-loss durability claim.
        """
        if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('positive finite flush barrier timeout required')
        deadline=time.perf_counter()+float(timeout)
        with self.condition:
            if self.error is not None:
                raise LineWriterError(self.error)
            target=self.enqueued
            target_mark=None if self.last_enqueued is None else dict(self.last_enqueued)
            while self.flushed < target and self.error is None:
                remaining=deadline-time.perf_counter()
                if remaining <= 0:
                    raise LineWriterError('sampling_writer_flush_barrier_timeout')
                self.condition.wait(timeout=remaining)
            if self.error is not None:
                raise LineWriterError(self.error)
            result=self.snapshot()
        return dict(target_enqueued=target, target_mark=target_mark,
                    flushed_through=result['flushed'], last_flushed=result['last_flushed'],
                    complete=result['flushed'] >= target,
                    flush_semantics=result['flush_semantics'])

    def _run(self):
        stream=None
        try:
            self._begin_stage('open')
            try:stream=self.opener()
            finally:self._end_stage()
            self.ready.set();last_flush=time.perf_counter()
            while True:
                item=None
                with self.condition:
                    while not self.queue and self.accepting:
                        due=self.flush_interval_s-(time.perf_counter()-last_flush)
                        if self.written>self.flushed and due<=0:break
                        self.condition.wait(timeout=max(.001,due) if self.written>self.flushed else None)
                    if self.queue:
                        item=self.queue.popleft();self.inflight=item[2]
                    elif not self.accepting:break
                if item is not None:
                    line,size,mark=item
                    self._begin_stage('write')
                    try:
                        count=stream.write(line)
                        if count != len(line):raise OSError('short sampling record write')
                    finally:self._end_stage()
                    with self.condition:
                        self.written+=1;self.pending_bytes-=size;self.last_written=mark;self.inflight=None
                        self.condition.notify_all()
                if self.flush_each or time.perf_counter()-last_flush>=self.flush_interval_s:
                    self._flush(stream);last_flush=time.perf_counter()
            self._flush(stream)
        except BaseException as exc:
            self._fault('sampling_writer_io:'+repr(exc))
        finally:
            if stream is not None:
                self._begin_stage('close')
                try:
                    stream.close()
                    self.file_closed=True
                except BaseException as exc:self._fault('sampling_writer_close:'+repr(exc))
                finally:self._end_stage()
            with self.condition:
                self.accepting=False;self.condition.notify_all()
            self.ready.set();self.finished.set()

    def snapshot(self):
        """No file operations, no foreign-thread CPU delta, no unbounded wait."""
        now=time.perf_counter()
        with self.condition:
            active=None if self.active_stage is None else dict(self.active_stage)
            if active is not None:active['elapsed_wall_s']=max(0.,now-active['started_at'])
            copy=lambda mark:None if mark is None else dict(mark)
            return dict(version=VERSION,path=str(self.path),max_records=self.max_records,max_bytes=self.max_bytes,
                flush_interval_s=self.flush_interval_s,flush_each=self.flush_each,
                started=self.started,accepting=self.accepting,thread_alive=self.thread is not None and self.thread.is_alive(),
                file_closed=self.file_closed,error=self.error,enqueued=self.enqueued,written=self.written,flushed=self.flushed,
                backlog_records=self.enqueued-self.written,pending_bytes=self.pending_bytes,
                unflushed_records=self.written-self.flushed,peak_backlog=self.peak_backlog,
                peak_pending_bytes=self.peak_pending_bytes,last_enqueued=copy(self.last_enqueued),
                last_written=copy(self.last_written),last_flushed=copy(self.last_flushed),
                inflight=copy(self.inflight),first_queued=None if not self.queue else copy(self.queue[0][2]),
                last_queued=None if not self.queue else copy(self.queue[-1][2]),flush_calls=self.flush_calls,
                failed_attempt=copy(self.failed_attempt),active_stage=active,last_stage=copy(self.last_stage),
                stage_max_wall_s=dict(self.stage_max_wall_s),
                flush_semantics='Python stream flush completed; not fsync or power-loss durability',
                drain_complete=self.finished.is_set() and self.error is None and self.enqueued==self.flushed)

    def close(self, *, timeout=2.):
        # Lock-serialized with enqueue: after this seal no producer can add a row.
        with self.condition:
            self.accepting=False;self.condition.notify_all()
        if self.thread is not None:
            self.thread.join(timeout=timeout)
            if self.thread.is_alive():
                self._fault('sampling_writer_close_timeout_unflushed_records')
                raise LineWriterError(self.error)
        self.check()
        result=self.snapshot()
        if self.started and (not result['file_closed'] or self.flushed != self.enqueued):
            self._fault('sampling_writer_close_drain_unproved')
            raise LineWriterError(self.error)
        return result
