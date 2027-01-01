"""Pure fake sampling/IO and GC lifecycle checks; no game, node or CUDA."""
import gc
import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from pvpbot2.gc_boundary import GCBoundary
from pvpbot2.live_io import LiveSampler
from pvpbot2.stage_timing import StageTiming


class Clock:
    wall = 1.
    cpu = 0.
    def now(self):
        return self.wall
    def thread_cpu(self):
        return self.cpu
    def advance(self, wall, cpu=0):
        self.wall += wall
        self.cpu += cpu


def test_blocked_write_and_between_reads_sleep_have_distinct_wall_cpu_evidence():
    clock = Clock()
    timing = StageTiming('fake', clock=clock.now, cpu_clock=clock.thread_cpu)
    timing.begin_cycle(7)
    timing.enter('read'); clock.advance(.001, .0008)
    timing.enter('write_line_buffered'); clock.advance(.61, .001)
    snapshot = timing.snapshot()
    assert snapshot['active_stage']['stage'] == 'write_line_buffered'
    assert snapshot['active_stage']['elapsed_wall_s'] == pytest.approx(.61)
    assert snapshot['active_stage']['elapsed_thread_cpu_s'] is None
    assert snapshot['current_cycle']['stages'][0]['wall_s'] == pytest.approx(.001)
    timing.enter('sleep'); clock.advance(.6)
    timing.end_cycle()
    stages = {s['stage']: s for s in timing.snapshot()['last_completed_cycle']['stages']}
    assert stages['write_line_buffered']['non_cpu_wall_s'] == pytest.approx(.609)
    assert stages['sleep']['non_cpu_wall_s'] == pytest.approx(.6)
    assert timing.snapshot()['last_completed_cycle']['slow_stages'] == ['write_line_buffered', 'sleep']
    json.dumps(timing.snapshot())


def test_slow_ring_is_bounded_and_previous_cycle_survives_active_next_cycle():
    clock = Clock(); timing = StageTiming('fake', max_events=2, clock=clock.now, cpu_clock=clock.thread_cpu)
    for sequence in range(4):
        timing.begin_cycle(sequence); timing.enter('flush'); clock.advance(.03, .001); timing.end_cycle()
    timing.begin_cycle(4); timing.enter('read')
    snapshot = timing.snapshot()
    assert snapshot['last_completed_cycle']['sequence'] == 3
    assert snapshot['current_cycle']['sequence'] == 4
    assert len(snapshot['slow_cycles']) == 2 and snapshot['dropped_slow_cycles'] == 2
    assert snapshot['stage_totals']['flush']['count'] == 4


def test_foreign_snapshot_never_uses_foreign_thread_cpu_clock():
    owner = threading.get_ident()
    def cpu():
        assert threading.get_ident() == owner, 'foreign CPU would be invalid'
        return 1.
    timing = StageTiming('fake', cpu_clock=cpu)
    timing.begin_cycle(0); timing.enter('write_buffered')
    snapshots = []
    thread = threading.Thread(target=lambda: snapshots.append(timing.snapshot()))
    thread.start(); thread.join(1)
    assert not thread.is_alive() and snapshots[0]['active_stage']['elapsed_thread_cpu_s'] is None


class FakeReader:
    def configure_policy_signal_slots(self, *args):
        pass
    configure_action_modifier_signal_slots = configure_policy_signal_slots
    configure_roll_iframe_signal_slots = configure_policy_signal_slots
    def read_slot(self, slot):
        return SimpleNamespace(to_dict=lambda: dict(slot=slot, valid=True, hp=100))
    def close(self):
        pass


def test_real_sampler_publishes_actual_rows_while_writer_is_blocked(tmp_path, monkeypatch):
    # This directly runs production sampler structure, with all memory and IO fake.
    monkeypatch.setitem(sys.modules, 'pvpbot.memory.elden_ring',
                        SimpleNamespace(EldenRingMemoryReader=lambda **kwargs: FakeReader()))
    entered, release = threading.Event(), threading.Event()
    written = []
    class BlockedFile:
        def write(self, value):
            entered.set()
            assert release.wait(2)
            written.append(value)
            return len(value)
        def flush(self):pass
        def close(self):pass
    original_open = Path.open
    def fake_open(path, *args, **kwargs):
        if path.name == 'samples.jsonl':
            return BlockedFile()
        return original_open(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', fake_open)
    sampler = LiveSampler(tmp_path, hp_micro=False)
    sampler.thread = threading.Thread(target=sampler._run)
    sampler.thread.start()
    try:
        assert entered.wait(1)
        began = time.perf_counter()
        snapshot = sampler.diagnostics_snapshot()
        assert time.perf_counter()-began < .05
        assert snapshot['control_log_writer']['active_stage']['stage'] == 'write'
        first=sampler.wait_next(-1)
        following=sampler.wait_next(first['sequence'])
        assert following['sequence']==first['sequence']+1
        assert following['read_ended']>first['read_ended']
        assert sampler.log_writer.snapshot()['written']==0
        sampler.stop_event.set(); release.set(); sampler.thread.join(1)
        assert not sampler.thread.is_alive()
        sampler.close()
        assert len(written)==sampler.rows
        assert [json.loads(l)['sequence'] for l in written]==list(range(sampler.rows))
        assert json.loads(written[following['sequence']])['read_ended']==following['read_ended']
        saved = json.loads((tmp_path/'sampler_timing.json').read_text(encoding='utf-8'))
        assert saved['control_thread_alive'] is False
        assert saved['control']['stage_totals']['log_enqueue']['count'] == sampler.rows
        assert saved['control_log_writer']['drain_complete']
    finally:
        sampler.stop_event.set(); release.set(); sampler.thread.join(1)


def test_observer_gc_callback_removed_on_failed_cleanup_without_manual_collect(monkeypatch):
    enabled = gc.isenabled()
    other_callback = lambda phase, info: None
    gc.callbacks.append(other_callback)
    observer = GCBoundary(disable_automatic=False, max_events=8)
    monkeypatch.setattr(gc, 'collect', lambda *args: pytest.fail('diagnostic must not collect'))
    try:
        with pytest.raises(RuntimeError, match='fake cleanup failure'):
            observer.__enter__()
            try:
                assert gc.isenabled() is enabled
                observer._on_gc('start', {'generation': 2})
                observer._on_gc('stop', {'generation': 2, 'collected': 0, 'uncollectable': 0})
                raise RuntimeError('fake cleanup failure')
            finally:
                observer.__exit__(None, None, None)
        assert gc.isenabled() is enabled
        assert observer._callback not in gc.callbacks and other_callback in gc.callbacks
        snapshot = observer.snapshot()
        assert snapshot['automatic_disabled_requested'] is False
        assert snapshot['manual_collection_count'] == 0 and snapshot['active'] is False
    finally:
        gc.callbacks.remove(other_callback)
