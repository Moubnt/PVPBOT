"""CPU-only: demand reads keep original command/sample ordering and deadlines."""
from copy import deepcopy
import threading
import time

import pytest

from pvpbot2.async_command_reader import AsyncCommandReader, CommandReadError
from scripts.game_worker import handle_command_batch
from tests.test_async_command_reader import ready
from tests.test_frozen_worker_model import Harness, loaded
from tests.test_armed_commit import arm


def test_demand_read_does_not_wait_for_poll_timer(record_property):
    reader=AsyncCommandReader('unused',poll_s=.250,read=lambda p:dict(mode='idle'))
    reader.start();ready(reader);reader.take()
    try:
        row_ended=time.perf_counter()
        at=time.perf_counter()
        batch=reader.take(read_after=row_ended,wait_s=.025)
        elapsed=time.perf_counter()-at
        assert batch['read_started_at']>=row_ended
        assert elapsed<.075 and reader.snapshot()['fresh_scan_requests']==1
        record_property('demand_watermark_wait_s',elapsed)
        record_property('background_poll_s',reader.poll_s)
    finally:
        assert reader.close()['closed']


def test_request_during_old_inflight_read_is_not_lost_or_used_as_fresh():
    now=[1.];entered=threading.Event();release=threading.Event();calls=[];result=[]
    def read(path):
        calls.append(now[0])
        if len(calls)==1:
            entered.set();assert release.wait(1)
        return dict(mode='commit',command_seq=len(calls))
    reader=AsyncCommandReader('unused',poll_s=.250,read=read,clock=lambda:now[0])
    reader.start();assert entered.wait(1);now[0]=1.01
    def consume():
        try:result.append(reader.take(read_after=1.005,wait_s=.025))
        except Exception as exc:result.append(exc)
    consumer=threading.Thread(target=consume)
    try:
        consumer.start();assert reader.wake_event.wait(1)
        release.set();consumer.join(1)
        assert len(result)==1 and isinstance(result[0],dict),result
        assert calls==[1.,1.01]
        assert result[0]['read_started_at']==1.01
        assert [c['command_seq'] for c in result[0]['commands']]==[1,2]
    finally:
        release.set();consumer.join(1);reader.close()


def test_slow_demand_read_still_times_out_without_consuming_pending():
    command=dict(mode='commit',command_seq=1);calls=[0]
    entered=threading.Event();release=threading.Event()
    def read(path):
        calls[0]+=1
        if calls[0]>1:
            entered.set();assert release.wait(1)
        return command
    reader=AsyncCommandReader('unused',poll_s=.250,read=read)
    reader.start();ready(reader)
    try:
        with pytest.raises(CommandReadError,match='armed_command_read_watermark_timeout'):
            reader.take(read_after=time.perf_counter(),wait_s=.025)
        assert entered.is_set() and reader.snapshot()['pending']==1
        # Timeout is not a fresh read, and closing prevents late commit delivery.
        assert not reader.close(timeout=.001)['closed']
        release.set();reader.thread.join(1)
        assert reader.snapshot()['published']==1
        with pytest.raises(CommandReadError,match='stopped'):reader.take()
    finally:
        release.set();reader.close()


def test_close_wakes_reader_with_long_poll():
    reader=AsyncCommandReader('unused',poll_s=10.,read=lambda p:None)
    reader.start();ready(reader)
    assert reader.close(timeout=.1)['closed']


def test_demand_commit_keeps_disabled_row_and_defers_first_choice(loaded):
    h=Harness(loaded);assert arm(h)[0]
    command=[None]
    reader=AsyncCommandReader('unused',poll_s=.250,read=lambda p:deepcopy(command[0]),clock=lambda:h.now)
    reader.start();ready(reader);reader.take()
    try:
        h.at+=.05;h.seq+=1;h.now=h.at+.002
        row=h.row();original=deepcopy(row)
        command[0]=dict(schema='pvpbot2_game_command_v1',run_id='run',round_id=1,
            command_seq=2,mode='commit',args=dict(start_protocol='armed_commit_v2',
                start_token='token-1',arm_seq=1,trial_id='run:D:1'))
        batch=reader.take(read_after=row['read_ended'],wait_s=.025)
        assert batch['read_started_at']>=row['read_ended']
        handle_command_batch(h.core,batch['commands']);h.core.on_sample(row)
        assert row==original and row['input']['enabled'] is False
        assert h.core.phase=='opponent' and h.runtime.enabled
        assert not h.runtime.requests and h.resources.active.decisions==0
        h.next()
        assert len(h.runtime.requests)==1 and h.resources.active.decisions==1
    finally:
        reader.close()
