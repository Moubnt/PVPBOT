"""Bounded producer/IO failure tests, with no game or network imports."""
import json
import threading
import time

import pytest

from pvpbot2.async_line_writer import BoundedLineWriter, LineWriterError


class Sink:
    def __init__(self):
        self.lines=[];self.closed=False;self.flushes=0
    def write(self,line):self.lines.append(line);return len(line)
    def flush(self):self.flushes+=1
    def close(self):self.closed=True


class BlockedSink(Sink):
    def __init__(self):
        super().__init__();self.entered=threading.Event();self.release=threading.Event()
    def write(self,line):
        self.entered.set()
        assert self.release.wait(3), 'test failed to release fake IO'
        return super().write(line)


def enqueue(writer,seq):writer.enqueue(json.dumps({'sequence':seq})+'\n',sequence=seq,observed_at=1.+seq*.005)


def test_blocked_disk_does_not_hold_queue_lock_and_close_flushes_every_accepted_line(tmp_path):
    sink=BlockedSink();writer=BoundedLineWriter(tmp_path/'raw.jsonl',opener=lambda:sink,max_records=256)
    writer.start();enqueue(writer,0)
    try:
        assert sink.entered.wait(1)
        began=time.perf_counter()
        for i in range(1,101):enqueue(writer,i)
        snapshot=writer.snapshot()
        assert time.perf_counter()-began<.2
        assert snapshot['enqueued']==101 and snapshot['written']==snapshot['flushed']==0
        assert snapshot['active_stage']['stage']=='write' and snapshot['backlog_records']==101
    finally:sink.release.set()
    final=writer.close()
    assert final['drain_complete'] and final['file_closed']
    assert final['enqueued']==final['written']==final['flushed']==101
    assert [json.loads(l)['sequence'] for l in sink.lines]==list(range(101))
    assert final['last_flushed']['observed_at']==1.5


def test_overflow_is_immediate_fault_not_a_dropped_or_replaced_record(tmp_path):
    sink=BlockedSink();faults=[]
    writer=BoundedLineWriter(tmp_path/'raw.jsonl',opener=lambda:sink,max_records=2,on_error=faults.append)
    writer.start();enqueue(writer,0)
    try:
        assert sink.entered.wait(1);enqueue(writer,1)
        with pytest.raises(LineWriterError,match='overflow'):enqueue(writer,2)
        assert writer.snapshot()['enqueued']==2 and writer.snapshot()['failed_attempt']['sequence']==2
        assert len(faults)==1
        with pytest.raises(LineWriterError):enqueue(writer,3)
    finally:sink.release.set()
    with pytest.raises(LineWriterError,match='overflow'):writer.close()
    assert [json.loads(l)['sequence'] for l in sink.lines]==[0,1]
    assert writer.snapshot()['written']==writer.snapshot()['flushed']==2
    assert not writer.snapshot()['drain_complete']  # overall run still failed


def test_close_seals_acceptance_before_waiting_for_blocked_io(tmp_path):
    sink=BlockedSink();writer=BoundedLineWriter(tmp_path/'raw.jsonl',opener=lambda:sink)
    writer.start();enqueue(writer,0);assert sink.entered.wait(1)
    results=[]
    closer=threading.Thread(target=lambda:results.append(writer.close(timeout=2)))
    closer.start()
    try:
        deadline=time.perf_counter()+1
        while writer.snapshot()['accepting'] and time.perf_counter()<deadline:time.sleep(.001)
        assert not writer.snapshot()['accepting']
        with pytest.raises(LineWriterError,match='not accepting'):enqueue(writer,1)
        assert not results and writer.snapshot()['last_enqueued']['sequence']==0
    finally:sink.release.set();closer.join(2)
    assert len(results)==1 and results[0]['drain_complete'] and results[0]['enqueued']==1


def test_partial_write_preserves_only_preceding_complete_watermarks(tmp_path):
    class PartialSink(Sink):
        def write(self,line):
            if self.lines:
                self.lines.append(line[:4]);raise OSError('disk failed halfway')
            return super().write(line)
    sink=PartialSink();writer=BoundedLineWriter(tmp_path/'raw.jsonl',opener=lambda:sink,flush_each=True)
    writer.start();enqueue(writer,0);enqueue(writer,1)
    assert writer.finished.wait(1)
    with pytest.raises(LineWriterError,match='halfway'):writer.check()
    snapshot=writer.snapshot()
    assert snapshot['written']==snapshot['flushed']==1 and snapshot['enqueued']==2
    assert snapshot['last_written']['sequence']==snapshot['last_flushed']['sequence']==0
    assert snapshot['inflight']['sequence']==1 and snapshot['backlog_records']==1
    with pytest.raises(LineWriterError):writer.close()


def test_flush_failure_never_claims_written_data_is_flushed(tmp_path):
    class FlushFailure(Sink):
        def flush(self):raise OSError('flush failed')
    sink=FlushFailure();writer=BoundedLineWriter(tmp_path/'raw.jsonl',opener=lambda:sink,flush_each=True)
    writer.start();enqueue(writer,0)
    assert writer.finished.wait(1)
    result=writer.snapshot()
    assert result['written']==1 and result['flushed']==0 and result['last_flushed'] is None
    assert 'flush failed' in result['error']
    with pytest.raises(LineWriterError):writer.close()


def test_close_timeout_is_bounded_and_reports_live_file_owner(tmp_path):
    sink=BlockedSink();writer=BoundedLineWriter(tmp_path/'raw.jsonl',opener=lambda:sink)
    writer.start();enqueue(writer,0);assert sink.entered.wait(1)
    try:
        began=time.perf_counter()
        with pytest.raises(LineWriterError,match='close_timeout'):writer.close(timeout=.02)
        assert time.perf_counter()-began<.3
        state=writer.snapshot()
        assert state['thread_alive'] and not state['file_closed'] and state['backlog_records']==1
        assert not state['drain_complete'] and not state['accepting']
    finally:sink.release.set();writer.thread.join(1)
    assert not writer.thread.is_alive()


def test_immutable_encoding_and_file_records_remain_in_original_sequence(tmp_path):
    writer=BoundedLineWriter(tmp_path/'raw.jsonl');writer.start()
    row={'sequence':0,'hp':10,'read_ended':2.}
    writer.enqueue(json.dumps(row)+'\n',sequence=0,observed_at=2.)
    row['hp']=100
    writer.close()
    assert json.loads((tmp_path/'raw.jsonl').read_text(encoding='utf-8'))['hp']==10


def test_byte_bound_and_missing_sequence_fail_without_acceptance(tmp_path):
    writer=BoundedLineWriter(tmp_path/'raw.jsonl',max_bytes=4);writer.start()
    with pytest.raises(LineWriterError,match='overflow'):writer.enqueue('1234\n',sequence=0,observed_at=1.)
    assert writer.snapshot()['enqueued']==0
    with pytest.raises(LineWriterError):writer.close()
    writer=BoundedLineWriter(tmp_path/'other.jsonl');writer.start();enqueue(writer,0)
    with pytest.raises(LineWriterError,match='nonconsecutive'):enqueue(writer,2)
    with pytest.raises(LineWriterError):writer.close()
    assert writer.snapshot()['enqueued']==1

def test_flush_barrier_returns_exact_accepted_watermark(tmp_path):
    writer = BoundedLineWriter(tmp_path / 'watermark.jsonl', flush_each=False, flush_interval_s=.5)
    writer.start()
    enqueue(writer, 0)
    watermark = writer.flush_barrier(timeout=1)
    assert watermark['complete']
    assert watermark['target_enqueued'] == watermark['flushed_through'] == 1
    assert watermark['target_mark']['sequence'] == watermark['last_flushed']['sequence'] == 0
    writer.close()
