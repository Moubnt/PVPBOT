"""Actual sampling loops with fake memory and blocked/failed log sinks only."""
import json
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from pvpbot2.async_line_writer import BoundedLineWriter
from pvpbot2.hp_micro import HPMicroSampler
from pvpbot2.live_io import LiveSampler
from tests.test_sampler_timing import FakeReader
from tests.test_async_line_writer import Sink, BlockedSink


def until(predicate):
    deadline=time.perf_counter()+2
    while not predicate() and time.perf_counter()<deadline:time.sleep(.001)
    assert predicate()


def test_micro_flush_block_preserves_original_zero_refill_times_in_history(tmp_path):
    class FlushBlocked(Sink):
        def __init__(self):
            super().__init__();self.entered=threading.Event();self.release=threading.Event()
        def flush(self):
            self.entered.set();assert self.release.wait(2);super().flush()
    sink=FlushBlocked();reader=SimpleNamespace(close=lambda:None)
    sampler=HPMicroSampler(tmp_path,reader_factory=lambda:reader)
    sampler.log_writer.opener=lambda:sink;sampler.log_writer.flush_each=True
    calls=[]
    def fake_pair(_reader):
        now=time.perf_counter();seq=len(calls);calls.append(now)
        return [dict(hp=100 if i==0 or seq!=1 else 0,max_hp=100,identity=11+i,
                     valid=True,read_at=now) for i in range(2)]
    sampler.read_pair=fake_pair;sampler.start()
    try:
        assert sink.entered.wait(1)
        until(lambda:sampler.count>=5)
        rows=list(sampler.history.rows)
        interval=sampler.interval(rows[0]['at'],rows[2]['at'])
        assert [(e['old'],e['new']) for e in interval['events']]==[(100,0),(0,100)]
        assert [e['at'] for e in interval['events']]==[rows[1]['at'],rows[2]['at']]
        assert sampler.log_writer.snapshot()['flushed']==0
        assert len(rows)>=5  # Sampling did not wait for the flush to complete.
    finally:
        sampler.stop_event.set();sink.release.set();sampler.close()
    persisted=[json.loads(line) for line in sink.lines]
    assert len(persisted)==sampler.count
    assert [r['at'] for r in persisted[:3]]==[r['at'] for r in rows[:3]]
    saved=json.loads((tmp_path/'hp_micro_summary.json').read_text(encoding='utf-8'))
    assert saved['log_writer']['drain_complete'] and not saved['cleanup_errors']


def test_writer_fault_wakes_waiter_even_with_a_published_latest_row(tmp_path,monkeypatch):
    monkeypatch.setitem(sys.modules,'pvpbot.memory.elden_ring',
        SimpleNamespace(EldenRingMemoryReader=lambda **kwargs:FakeReader()))
    sink=BlockedSink();sampler=LiveSampler(tmp_path,hp_micro=False)
    class Failing(Sink):
        def write(self,line):
            sink.entered.set();assert sink.release.wait(2);raise OSError('persistent log failure')
    sampler.log_writer.opener=Failing
    first=sampler.start()
    try:
        assert first['sequence']==0 and sink.entered.wait(1)
        sink.release.set();until(lambda:sampler.error is not None)
        with pytest.raises(RuntimeError,match='persistent log failure'):sampler.wait_next(-1)
    finally:
        sink.release.set()
        with pytest.raises(RuntimeError,match='sampling_cleanup_failed'):sampler.close()
    saved=json.loads((tmp_path/'sampler_timing.json').read_text(encoding='utf-8'))
    assert saved['control_log_writer']['error'] and saved['sampler_error']
    assert not saved['control_thread_alive'] and not saved['control_log_writer']['drain_complete']


def test_control_overflow_keeps_last_published_sequence_and_never_skips_a_row(tmp_path,monkeypatch):
    monkeypatch.setitem(sys.modules,'pvpbot.memory.elden_ring',
        SimpleNamespace(EldenRingMemoryReader=lambda **kwargs:FakeReader()))
    sink=BlockedSink();sampler=LiveSampler(tmp_path,hp_micro=False)
    sampler.log_writer=BoundedLineWriter(tmp_path/'samples.jsonl',max_records=2,
        opener=lambda:sink,on_error=sampler._writer_failed)
    sampler.start()
    try:
        assert sink.entered.wait(1);until(lambda:sampler.error is not None)
        assert sampler.latest['sequence']==1 and sampler.rows==2
        assert sampler.log_writer.snapshot()['failed_attempt']['sequence']==2
    finally:
        sink.release.set()
        with pytest.raises(RuntimeError,match='sampling_cleanup_failed'):sampler.close()
    assert [json.loads(line)['sequence'] for line in sink.lines]==[0,1]
