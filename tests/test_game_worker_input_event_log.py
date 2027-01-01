"""The actual worker input-audit drain path, with fake disk and runtime only."""
from copy import deepcopy
import json
import queue
import time

import pytest

from pvpbot2.async_line_writer import LineWriterError
from scripts.game_worker import WorkerEventLog, flush_input_audit
from tests.test_async_line_writer import BlockedSink, Sink


class AuditRuntime:
    def __init__(self, records):
        self.records = list(records)
        self.stops = []

    def drain_audit(self):
        records, self.records = self.records, []
        return records

    def request_stop(self, reason):
        self.stops.append(reason)
        self.records.append(dict(event='input_stopped', monotonic=9., event_seq=99, reason=reason))


def test_blocked_input_file_preserves_runtime_and_maintenance_fifo_and_physical_times(tmp_path):
    sink = BlockedSink()
    log = WorkerEventLog(tmp_path/'input_events.jsonl', opener=lambda: sink, allow_nan=True)
    runtime = AuditRuntime([
        dict(event='key_event', event_seq=12, monotonic=2.123, operation='press', key='light', held_after=['light']),
        dict(event='key_event', event_seq=13, monotonic=2.157, operation='release', key='light', held_after=[]),
    ])
    maintenance = queue.SimpleQueue()
    maintenance.put(dict(maintenance_event_seq=4, source='maintenance', operation='release', key='q',
                         started_monotonic=1.9, completed_monotonic=1.91, held_after=[]))
    expected = [dict(event='runtime_started', monotonic=1.), *deepcopy(runtime.records), deepcopy(maintenance.get())]
    maintenance.put(expected[-1])
    log.writer.start()
    log(expected[0])
    try:
        assert sink.entered.wait(1)
        began = time.perf_counter()
        flush_input_audit(runtime, maintenance, log)
        assert time.perf_counter()-began < .2
        assert log.snapshot()['enqueued'] == 4 and log.snapshot()['written'] == 0
        assert not runtime.records and maintenance.empty()
        expected_before_mutation = deepcopy(expected)
        expected[-1]['held_after'].append('w')
    finally:
        sink.release.set()
    log.begin_shutdown()
    log.writer.close()
    assert [json.loads(line) for line in sink.lines] == expected_before_mutation
    final = log.snapshot()
    assert final['drain_complete'] and final['enqueued'] == final['written'] == final['flushed'] == 4


def test_overflow_accounts_for_rest_of_drained_batch_and_shutdown_events(tmp_path):
    sink = BlockedSink()
    runtime = AuditRuntime([dict(event='key_event', event_seq=i, monotonic=float(i)) for i in (10, 11, 12)])
    maintenance = queue.SimpleQueue()
    maintenance.put(dict(source='maintenance', maintenance_event_seq=7, operation='release', key='q'))
    log = WorkerEventLog(tmp_path/'input_events.jsonl', opener=lambda: sink,
                         max_records=2, on_error=runtime.request_stop, allow_nan=True)
    log.writer.start()
    log(dict(event='runtime_started'))
    try:
        assert sink.entered.wait(1)
        with pytest.raises(LineWriterError, match='overflow'):
            flush_input_audit(runtime, maintenance, log)
        assert runtime.stops == ['bounded_writer_queue_overflow']
        assert maintenance.empty()
        assert log.snapshot()['rejected_events'] == 3
        assert log.snapshot()['first_rejected_event']['event_seq'] == 11
        assert log.snapshot()['last_rejected_event']['maintenance_event_seq'] == 7
        # Stop/release records generated during the first failure remain visible
        # during the original shutdown drain; no failed batch silently vanishes.
        flush_input_audit(runtime, maintenance, log)
        assert log.snapshot()['rejected_events'] == 4
        assert log.snapshot()['last_rejected_event']['event'] == 'input_stopped'
    finally:
        sink.release.set()
    with pytest.raises(LineWriterError, match='overflow'):
        log.writer.close()
    assert [json.loads(line).get('event_seq') for line in sink.lines] == [None, 10]
    assert log.snapshot()['written'] == log.snapshot()['flushed'] == 2
    assert not log.snapshot()['drain_complete']


def test_input_flush_failure_is_visible_and_final_release_drain_still_runs(tmp_path):
    class FailedFlush(Sink):
        def flush(self):
            raise OSError('fixture input flush failure')

    runtime = AuditRuntime([dict(event='key_event', event_seq=1, monotonic=1.)])
    maintenance = queue.SimpleQueue()
    sink = FailedFlush()
    log = WorkerEventLog(tmp_path/'input_events.jsonl', opener=lambda: sink, flush_each=True,
                         on_error=runtime.request_stop, allow_nan=True)
    log.writer.start()
    flush_input_audit(runtime, maintenance, log)
    assert log.writer.finished.wait(1)
    with pytest.raises(LineWriterError, match='fixture input flush failure'):
        log.writer.check()
    assert len(runtime.stops) == 1
    log.begin_shutdown()
    flush_input_audit(runtime, maintenance, log)
    with pytest.raises(LineWriterError, match='fixture input flush failure'):
        log.writer.close()
    final = log.snapshot()
    assert final['enqueued'] == final['written'] == 1 and final['flushed'] == 0
    assert final['rejected_events'] == 1 and final['last_rejected_event']['event'] == 'input_stopped'
    assert not final['drain_complete']
