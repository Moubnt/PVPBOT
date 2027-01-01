"""Real sampler wiring with fake memory, and deterministic deadline checks."""
import json
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from pvpbot2.live_io import LiveSampler
from pvpbot2.local_game import LocalGame
from tests.test_sampler_timing import FakeReader


class CountingReader(FakeReader):
    def __init__(self):self.reads=0;self.closed=False
    def read_slot(self,slot):
        self.reads+=1
        return super().read_slot(slot)
    def close(self):self.closed=True


def make_sampler(tmp_path,monkeypatch,*,pending,observer,failed=None):
    reader=CountingReader()
    monkeypatch.setitem(sys.modules,'pvpbot.memory.elden_ring',
        SimpleNamespace(EldenRingMemoryReader=lambda **kwargs:reader))
    sampler=LiveSampler(tmp_path,hp_micro=False,period_s=1/30,
        execution_pending=pending,execution_observer=observer,execution_failure=failed)
    return sampler,reader


def test_no_pending_has_no_extra_memory_reads(tmp_path,monkeypatch):
    proofs=[]
    sampler,reader=make_sampler(tmp_path,monkeypatch,pending=lambda:False,observer=proofs.append)
    row=sampler.start()
    while row['sequence']<3:row=sampler.wait_next(row['sequence'])
    sampler.close()
    assert reader.closed and not proofs and sampler.execution_rows==0
    assert reader.reads==sampler.rows*2
    assert (tmp_path/'execution_samples.jsonl').read_text() == ''


def test_extra_proofs_never_publish_policy_rows_or_split_hp_intervals(tmp_path,monkeypatch):
    proofs=[];intervals=[]
    sampler,reader=make_sampler(tmp_path,monkeypatch,pending=lambda:True,observer=proofs.append)
    class Micro:
        error=None;thread=None;log_writer=None
        timing=SimpleNamespace(snapshot=lambda:{})
        def start(self):pass
        def close(self):pass
        def interval(self,start,end):intervals.append((start,end));return dict(start=start,end=end)
    micro=Micro()
    micro.log_writer=SimpleNamespace(snapshot=lambda:{})
    sampler.hp_micro=micro
    row=sampler.start()
    while row['sequence']<3:row=sampler.wait_next(row['sequence'])
    sampler.close()
    primary=[json.loads(line) for line in (tmp_path/'samples.jsonl').read_text().splitlines()]
    execution=[json.loads(line) for line in (tmp_path/'execution_samples.jsonl').read_text().splitlines()]
    assert len(primary)==sampler.rows==len(intervals)
    assert len(execution)==len(proofs)>sampler.rows
    assert reader.reads==2*(sampler.rows+len(proofs))
    assert [r['sequence'] for r in primary]==list(range(sampler.rows))
    assert sampler.latest['sequence']==sampler.rows-1
    for i,row in enumerate(primary):
        assert intervals[i]==(None if i==0 else primary[i-1]['read_ended'],row['read_ended'])
    for proof in proofs:
        assert proof['execution_only'] and proof['trainable'] is False
        assert 'hp_micro' not in proof
        assert proof['read_ended']>primary[proof['sequence']]['read_ended']
    count=reader.reads;time.sleep(.01)
    assert reader.reads==count  # close stopped both types of memory read


def test_observer_fault_stops_sampling_and_signals_release(tmp_path,monkeypatch):
    failures=[]
    def fail(_row):raise RuntimeError('bad execution proof')
    sampler,reader=make_sampler(tmp_path,monkeypatch,pending=lambda:True,observer=fail,failed=failures.append)
    row=sampler.start()
    with pytest.raises(RuntimeError,match='bad execution proof'):
        sampler.wait_next(row['sequence'])
    sampler.close()
    assert sampler.stop_event.is_set() and reader.closed
    assert failures and 'bad execution proof' in failures[0]
    assert sampler.rows==1 and sampler.latest is row


def test_primary_deadline_is_reserved_and_not_shifted_for_extra_read(tmp_path):
    class Clock:
        now=1.
        def read(self):return self.now
        def sleep(self,duration):self.now+=duration
    clock=Clock();proofs=[]
    sampler=LiveSampler(tmp_path,hp_micro=False,execution_pending=lambda:True,execution_observer=proofs.append)
    sampler.latest=dict(sequence=7,read_ended=.999,external_gap=False)
    sampler.execution_log_writer=SimpleNamespace(check=lambda:None,enqueue=lambda *a,**kw:None)
    starts=[]
    def read_slots(_reader):
        starts.append(clock.now);clock.now+=.002
        return [dict(valid=True),dict(valid=True)]
    sampler._read_slots=read_slots
    sampler._wait_with_execution_proofs(None,1.013,clock=clock.read,sleeper=clock.sleep)
    # One read at .005; at .010 the remaining .003 is reserved for primary.
    assert starts==pytest.approx([1.005])
    assert clock.now==pytest.approx(1.013)
    assert sampler.execution_deadline_skips==1 and sampler.execution_deadline_overruns==0
    assert sampler.rows==0 and sampler.latest['sequence']==7


def test_stop_before_idle_observer_never_reads_or_publishes(tmp_path):
    sampler=LiveSampler(tmp_path,hp_micro=False,execution_pending=lambda:pytest.fail('pending after stop'),
        execution_observer=lambda row:pytest.fail('observation after stop'))
    sampler.stop_event.set()
    sampler._wait_with_execution_proofs(None,time.perf_counter()+1)
    assert sampler.execution_rows==0


def test_local_hook_preserves_main_result_and_stops_on_fault():
    game=LocalGame.__new__(LocalGame)
    game.stopped=threading.Event();game.stop_reason=None
    game.sampler=SimpleNamespace(mode='combat')
    game.maintenance=SimpleNamespace(input=SimpleNamespace(inputs_permitted=False))
    calls=[]
    state=dict(enabled=True,fault_reason=None,guard_reset_light={'request_id':'r'})
    game.runtime=SimpleNamespace(snapshot=lambda:state,
        observe_guard_reset_source=lambda row,**kw:calls.append(('proof',kw)),
        observe_stop_light_observation=lambda row,**kw:calls.append(('stop_proof',kw)),
        request_stop=lambda reason:calls.append(('release',reason)))
    game.on_failure=lambda reason:calls.append(('peer',reason))
    assert game._guard_execution_pending()
    game._observe_guard_execution(dict(mode='combat',input=dict(control_owner='policy')))
    assert calls==[('proof',dict(control_available=True,consume_result=False)),
                  ('stop_proof',dict(control_available=True))]
    game._guard_execution_failed('bad proof')
    assert game.stopped.is_set() and not game._guard_execution_pending()
    assert [call[0] for call in calls]==['proof','stop_proof','release','peer']
    game._guard_execution_failed('duplicate')
    assert len(calls)==4
