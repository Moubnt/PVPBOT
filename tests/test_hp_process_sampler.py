"""Pure parent-pipe checks; no game reader or child process is started."""
from io import StringIO
import json
import threading
from types import SimpleNamespace
import time

import pytest

from pvpbot2.hp_micro import HPProcessSampler


def row(sequence, at, *, enemy_hp=100):
    return dict(sequence=sequence, started_at=at-.0002, at=at, interval_s=.002,
                read_duration_s=.0002, slots=[
                    dict(actor='self', slot=0, identity=11, hp=100, max_hp=100, valid=True,
                         error=None, read_started=at-.0002, read_at=at-.0001),
                    dict(actor='enemy', slot=1, identity=22, hp=enemy_hp, max_hp=100, valid=True,
                         error=None, read_started=at-.0001, read_at=at),
                ])


def message(process, value):
    return dict(schema=HPProcessSampler.SCHEMA, event='sample', pid=process.pid, row=value,
                missed_schedule_slots=0)


def slow_message(process, sequence=7):
    return dict(schema=HPProcessSampler.SCHEMA, event='slow_cycle', pid=process.pid,
                diagnostic=dict(schema='pvpbot2_hp_micro_slow_cycle_v1', sequence=sequence,
                    reasons=['source_interval'], interval_s=.028, start_lateness_s=.023,
                    read_duration_s=.0002, emit_flush_s=.0001, post_emit_lateness_s=.0,
                    missed_schedule_slots=4))


def adapter(tmp_path):
    sampler=HPProcessSampler(tmp_path, period_s=.005, max_gap_s=.020)
    sampler.process=SimpleNamespace(pid=741)
    sampler.log_writer.start()
    return sampler


def finish(sampler):
    sampler.stop_event.set()
    sampler.log_writer.close(timeout=2)


def test_parent_process_adapter_keeps_original_hp_history_half_open_window(tmp_path):
    sampler=adapter(tmp_path)
    try:
        base=time.perf_counter()-.008
        sampler._receive(message(sampler.process,row(0,base)))
        sampler._receive(message(sampler.process,row(1,base+.002,enemy_hp=70)))
        sampler._receive(message(sampler.process,row(2,base+.004,enemy_hp=70)))
        interval=sampler.interval(base,base+.002,timeout=0)
        assert interval['complete']
        assert [(event['old'],event['new'],event['at']) for event in interval['events']]==[(100,70,base+.002)]
        assert interval['publication_watermark']==base+.004
        assert interval['stream_id']==sampler.history.stream_id
    finally:
        finish(sampler)


def test_late_pipe_rows_remain_raw_and_fresh_history_recovers(tmp_path):
    sampler=adapter(tmp_path)
    try:
        old=time.perf_counter()-.050
        sampler._receive(message(sampler.process,row(0,old)))
        sampler._receive(message(sampler.process,row(1,old+.002)))
        # Rows at the closed endpoint are not their own watermark.  Delayed
        # receipt must not manufacture a later sample or make this complete.
        closed=sampler.interval(old,old+.002,timeout=0)
        assert not closed['complete']
        assert 'publication_watermark_not_past_control_end' in closed['reasons']
        assert [item['at'] for item in sampler.history.rows]==[old,old+.002]
        assert sampler.error is None
        assert sampler.stats['pipe_late_records']==2
        assert sampler.stats['pipe_max_age_s'] > sampler.max_gap_s

        # Once the parent catches up, a newly observed contiguous interval
        # can be complete even though the earlier delivery was late.  The
        # large raw-time gap before it is outside this fresh interval.
        fresh=time.perf_counter()-.008
        sampler._receive(message(sampler.process,row(2,fresh)))
        sampler._receive(message(sampler.process,row(3,fresh+.002,enemy_hp=70)))
        sampler._receive(message(sampler.process,row(4,fresh+.004,enemy_hp=70)))
        recovered=sampler.interval(fresh,fresh+.002,timeout=0)
        assert recovered['complete']
        assert [(event['old'],event['new'],event['at']) for event in recovered['events']]==[(100,70,fresh+.002)]
    finally:
        finish(sampler)


def test_unexpected_pipe_eof_is_fail_closed(tmp_path):
    sampler=adapter(tmp_path)
    try:
        sampler.process.stdout=StringIO('')
        sampler._watch()
        assert sampler.error=='hp_micro_pipe_eof'
    finally:
        finish(sampler)


def test_duplicate_sequence_from_pipe_is_fatal_without_fabrication(tmp_path):
    sampler=adapter(tmp_path)
    try:
        base=time.perf_counter()-.006
        sampler.process.stdout=StringIO(
            json.dumps(message(sampler.process,row(0,base)))+'\n'+
            json.dumps(message(sampler.process,row(0,base+.002)))+'\n')
        sampler._watch()
        assert sampler.error and 'non-increasing HP micro sequence' in sampler.error
        assert [item['sequence'] for item in sampler.history.rows]==[0]
    finally:
        finish(sampler)


def test_parent_rejects_future_timestamp_without_retimestamping(tmp_path):
    sampler=adapter(tmp_path)
    try:
        future=row(0,time.perf_counter()+.001)
        with pytest.raises(RuntimeError,match='future_timestamp'):
            sampler._receive(message(sampler.process,future))
        assert not sampler.history.rows
    finally:
        finish(sampler)


def test_child_runtime_and_bounded_slow_cycles_are_retained_as_diagnostics(tmp_path):
    sampler=adapter(tmp_path)
    try:
        base=time.perf_counter()-.008
        first=message(sampler.process,row(0,base))
        first['child_runtime']=dict(pid=sampler.process.pid, gc_enabled=True, platform='nt',
                                    process_priority_class='ABOVE_NORMAL', thread_priority=0)
        sampler._receive(first)
        for sequence in range(130):
            sampler._receive_slow_cycle(slow_message(sampler.process, sequence))
        snapshot=sampler.diagnostics_snapshot()
        assert snapshot['child_runtime']['process_priority_class']=='ABOVE_NORMAL'
        assert snapshot['child_slow_cycle_count']==130
        assert snapshot['child_slow_cycles_dropped']==2
        assert [entry['sequence'] for entry in snapshot['child_slow_cycles']]==list(range(2,130))
        assert json.dumps(snapshot)
    finally:
        finish(sampler)


def test_watcher_accepts_diagnostics_without_changing_hp_row_protocol(tmp_path):
    sampler=adapter(tmp_path)
    try:
        base=time.perf_counter()-.008
        first=message(sampler.process,row(0,base))
        first['child_runtime']=dict(pid=sampler.process.pid, gc_enabled=True, platform='nt')
        sampler.process.stdout=StringIO(json.dumps(first)+'\n'+json.dumps(slow_message(sampler.process))+'\n')
        sampler.stop_event.set()  # EOF is normal while the parent is closing.
        sampler._watch()
        assert [entry['sequence'] for entry in sampler.history.rows]==[0]
        assert sampler.stats['child_runtime']['pid']==sampler.process.pid
        assert sampler.diagnostics_snapshot()['child_slow_cycles'][0]['reasons']==['source_interval']
    finally:
        finish(sampler)


def test_close_sends_bounded_stop_and_records_child_receipt(tmp_path):
    class Process:
        pid=991
        def __init__(self):
            self.stdin,self.stdout=StringIO(),StringIO()
            self.returncode=None
        def wait(self,timeout):
            assert timeout==2
            self.returncode=0
    sampler=HPProcessSampler(tmp_path)
    sampler.process=Process()
    sampler.log_writer.start()
    sampler.close()
    assert sampler.stats['close_method']=='stop_pipe'
    assert sampler.stats['child_returncode']==0
    assert (tmp_path/'hp_micro_summary.json').exists()


def test_close_drains_already_published_rows_without_pipe_eof_error(tmp_path):
    class Process:
        pid=992
        def __init__(self):
            self.stdin=StringIO()
            self.stdout=StringIO()
            self.returncode=None
        def wait(self,timeout):
            assert timeout==2
            self.returncode=0

    sampler=HPProcessSampler(tmp_path)
    sampler.process=Process()
    sampler.process.stdout.write(json.dumps(message(sampler.process,row(0,time.perf_counter()-.030)))+'\n')
    sampler.process.stdout.seek(0)
    sampler.log_writer.start()
    # This is the state close establishes before it asks the child to exit:
    # receiver EOF after consuming outstanding stdout is a normal shutdown.
    sampler.stop_event.set()
    sampler.thread=threading.Thread(target=sampler._watch)
    sampler.thread.start()
    sampler.close()
    assert sampler.error is None
    assert sampler.stats['close_method']=='stop_pipe'
    assert [item['sequence'] for item in sampler.history.rows]==[0]
