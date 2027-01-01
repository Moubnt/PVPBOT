import json

from pvpbot2.live_env import LiveBackend
from pvpbot2.trajectory import TrajectoryRecorder


def test_transition_recorder_keeps_sync_append_until_explicit_async_start(tmp_path):
    path = tmp_path / 'transitions.jsonl'
    path.write_text('{"old":true}\n', encoding='utf-8')
    recorder = TrajectoryRecorder(output=path)
    recorder._write({'event': 'sync'})
    assert [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()] == [
        {'old': True}, {'event': 'sync'}]
    assert recorder.last_write_timing['mode'] == 'sync_append'

    started = recorder.start_async_writer()
    assert started['enqueued'] == 0
    recorder._write({'event': 'async'})
    barrier = recorder.flush_async_writer()
    closed = recorder.close_async_writer()

    assert barrier['complete'] and barrier['target_enqueued'] == 1
    assert recorder.last_write_timing['mode'] == 'async_enqueue'
    assert recorder.last_write_timing['enqueue_completed_at'] >= recorder.last_write_timing['enqueue_started_at']
    assert closed['drain_complete'] and closed['enqueued'] == closed['flushed'] == 1
    assert [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()] == [
        {'old': True}, {'event': 'sync'}, {'event': 'async'}]


def test_live_journals_append_and_flush_with_enqueue_clock_independent_of_event_at(tmp_path):
    backend = LiveBackend.__new__(LiveBackend)
    backend.output = tmp_path
    backend.events = []
    backend.ledger = TrajectoryRecorder(output=tmp_path / 'transitions.jsonl')
    backend._event_writer = None
    backend._event_enqueue_sequence = 0
    backend._event_enqueue_at = float('-inf')
    backend.journal_close_evidence = None
    backend.journal_flush_evidence = []
    backend._journal_cleanup_errors = []
    (tmp_path / 'events.jsonl').write_text('{"old":true}\n', encoding='utf-8')

    backend.start_live_journals()
    backend.emit('event_with_legacy_at', at=-1.)
    backend.ledger._write({'event': 'transition'})
    flush = backend.flush_journals()
    closed = backend._close_live_journals()

    assert flush['events']['complete'] and flush['transitions']['complete']
    assert closed['events']['drain_complete'] and closed['transitions']['drain_complete']
    rows = [json.loads(line) for line in (tmp_path / 'events.jsonl').read_text(encoding='utf-8').splitlines()]
    assert rows == [{'old': True}, {'event': 'event_with_legacy_at', 'at': -1.}]
    assert backend.journal_close_evidence == closed
    assert json.loads((tmp_path / 'journal_close.json').read_text(encoding='utf-8'))['events']['drain_complete']


def test_writer_failure_does_not_prevent_local_or_partner_cleanup(tmp_path):
    class Local:
        def __init__(self): self.calls = []
        def stop(self, reason): self.calls.append(('stop', reason))
        def close(self): self.calls.append(('close',))

    class Partner:
        renewer = None
        def __init__(self): self.calls = []
        def close(self): self.calls.append(('close',)); return {'closed': True}

    backend = LiveBackend.__new__(LiveBackend)
    backend.output = tmp_path
    backend.events = []
    backend.ledger = TrajectoryRecorder(output=tmp_path / 'transitions.jsonl')
    backend._event_writer = None
    backend._event_enqueue_sequence = 0
    backend._event_enqueue_at = float('-inf')
    backend.journal_close_evidence = None
    backend.journal_flush_evidence = []
    backend._journal_cleanup_errors = []
    backend.active = True
    backend.local = Local()
    backend.partner = Partner()
    backend.pump_stop = None
    backend.pump_thread = None
    backend.closed = False
    backend.start_live_journals()
    backend._event_writer._fault('simulated_event_writer_failure')

    import pytest
    with pytest.raises(RuntimeError, match='live cleanup/journal failure'):
        backend.close()
    assert backend.local.calls == [('stop', 'backend_scope_end'), ('close',)]
    assert backend.partner.calls == [('close',)]
    assert backend.closed is True
    evidence = json.loads((tmp_path / 'journal_close.json').read_text(encoding='utf-8'))
    assert evidence['errors']
