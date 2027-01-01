import threading
from types import SimpleNamespace

import pytest

from pvpbot2.maintenance_resources import MaintenanceResources


class FakeInput:
    def __init__(self, now):
        self._input_lock = threading.RLock()
        self._inputs_permitted = True
        self.held_snapshot = {}
        self.calls = []
        self.now = now

    @property
    def inputs_permitted(self):
        return self._inputs_permitted

    def enable_inputs(self):
        self._inputs_permitted = True

    def disable_inputs(self):
        self._inputs_permitted = False
        self.held_snapshot.clear()
        self.calls.append(('release_all',))

    def step_forward(self, *, hold_s):
        assert self.inputs_permitted
        self.calls.append(('forward', hold_s))
        self.now[0] += hold_s

    def step_left(self, *, hold_s):
        assert self.inputs_permitted
        self.calls.append(('left', hold_s))
        self.now[0] += hold_s


class FakeAudit:
    def __init__(self, input_):
        self.input = input_
        self.cursor = 0
        self.detached = False

    def drain_audit(self):
        result = [{'operation': value[0], 'source': 'maintenance'}
                  for value in self.input.calls[self.cursor:]]
        self.cursor = len(self.input.calls)
        return result

    def detach(self):
        self.detached = True


def setup():
    now = [10.]
    counts = dict(reader=0, controller=0, close=0)
    events = []
    def close():
        counts['close'] += 1
    def reader_factory():
        counts['reader'] += 1
        now[0] += .06
        return SimpleNamespace(close=close)
    def controller_factory(reader, *, focus_callback):
        counts['controller'] += 1
        now[0] += .02
        return SimpleNamespace(reader=reader, input=FakeInput(now), _focus_callback=focus_callback)
    resources = MaintenanceResources(reader_factory, controller_factory, FakeAudit,
                                     event=events.append, clock=lambda: now[0])
    return resources, counts, now, events


def begin(resources, mode='prepare', seq=1, cancellation=None, focus=lambda **kw: None, **kw):
    return resources.begin(mode=mode, command_seq=seq, round_id=seq + 100,
        cancellation=cancellation or threading.Event(), focus=focus, **kw)


def test_preload_has_no_key_release_and_only_constructs_once_for_all_job_types():
    r, counts, _, events = setup()
    assert r.controller.input.calls == []
    assert not r.controller.input.inputs_permitted
    observed = []
    for seq, mode in enumerate(('prepare', 'reset', 'relock', 'prepare'), 1):
        job = begin(r, mode, seq, focus=lambda seq=seq, **kw: observed.append(seq))
        r.controller.input.enable_inputs()
        r.controller._focus_callback()
        r.finish(job)
    assert observed == [1, 2, 3, 4]
    assert counts == dict(reader=1, controller=1, close=0)
    assert [e['command_seq'] for e in events if e['event'] == 'maintenance_resources_bound'] == [1, 2, 3, 4]
    r.close()
    r.close()
    assert counts['close'] == 1 and r.audit.detached


def test_startup_failed_without_mutex_can_close_without_any_key_io():
    r, counts, _, _ = setup()
    r.close()
    assert r.controller.input.calls == [] and counts['close'] == 1


def test_preload_records_reader_and_controller_elapsed_separately():
    _, _, _, events = setup()
    durations = {e['event']: e.get('seconds') for e in events}
    assert durations['maintenance_reader_initialized'] == pytest.approx(.06)
    assert durations['maintenance_controller_initialized'] == pytest.approx(.02)
    assert durations['maintenance_resources_ready'] == pytest.approx(.08)


def test_prepare_and_bounded_relock_do_not_nest_old_wrappers():
    r, _, _, _ = setup()
    first = begin(r, max_movement_s=.1, max_movement_steps=1)
    r.controller.input.enable_inputs()
    old_step = r.controller.input.step_forward
    old_step(hold_s=.3)
    assert first.movement == pytest.approx({'used_s': .1, 'steps': 1})
    r.finish(first)
    second = begin(r, 'relock', 2, max_movement_s=30, max_movement_steps=11)
    r.controller.input.enable_inputs()
    r.controller.input.step_forward(hold_s=1.)
    r.controller.input.step_left(hold_s=.65)
    r.controller.input.step_forward(hold_s=1.)
    with pytest.raises(RuntimeError, match='budget_exhausted'):
        r.controller.input.step_forward(hold_s=.1)
    assert second.movement == pytest.approx({'used_s': 2.65, 'steps': 3})
    r.finish(second)
    third = begin(r, 'prepare', 3, max_movement_s=.8, max_movement_steps=2)
    r.controller.input.enable_inputs()
    r.controller.input.step_forward(hold_s=.3)
    r.controller.input.step_left(hold_s=.4)
    assert third.movement == pytest.approx({'used_s': .7, 'steps': 2})
    assert first.movement['used_s'] == pytest.approx(.1)
    with pytest.raises(RuntimeError, match='cancelled_or_stale'):
        old_step(hold_s=.1)
    r.finish(third)


def test_reset_does_not_inherit_preceding_relock_budget():
    r, _, _, _ = setup()
    first = begin(r, 'relock')
    r.finish(first)
    reset = begin(r, 'reset', 2)
    r.controller.input.enable_inputs()
    r.controller.input.step_forward(hold_s=.1)
    assert reset.movement['steps'] == 1
    r.finish(reset)


def test_relock_clamps_requested_hold_and_stop_still_preempts():
    r, _, _, _ = setup()
    cancellation = threading.Event()
    job = begin(r, 'relock', cancellation=cancellation, max_movement_s=30, max_movement_steps=11)
    r.controller.input.enable_inputs()
    r.controller.input.step_forward(hold_s=10.)
    assert job.movement == pytest.approx({'used_s': 3., 'steps': 1})
    with pytest.raises(RuntimeError, match='budget_exhausted'):
        r.controller.input.step_left(hold_s=.1)
    cancellation.set()
    with pytest.raises(RuntimeError, match='cancelled_or_stale'):
        r.controller.input.step_left(hold_s=.1)
    r.finish(job)


def test_cancelled_old_context_and_saved_focus_cannot_affect_successor():
    r, _, _, _ = setup()
    called = []
    cancelled = threading.Event()
    old = begin(r, cancellation=cancelled, focus=lambda **kw: called.append('old'))
    callback = r.controller._focus_callback
    cancelled.set()
    with pytest.raises(RuntimeError, match='cancelled_or_stale'):
        callback()
    r.finish(old)
    new = begin(r, seq=2, focus=lambda **kw: called.append('new'))
    with pytest.raises(RuntimeError, match='cancelled_or_stale'):
        callback()
    with pytest.raises(RuntimeError, match='stale_job'):
        r.finish(old)
    r.controller._focus_callback()
    assert called == ['new'] and not new.cancellation.is_set()
    r.finish(new)


def test_overlap_pre_cancel_and_closed_resource_cannot_start_job():
    r, _, _, _ = setup()
    flag = threading.Event()
    flag.set()
    with pytest.raises(RuntimeError, match='cancelled_before_bind'):
        begin(r, cancellation=flag)
    job = begin(r)
    with pytest.raises(RuntimeError, match='overlap'):
        begin(r, seq=2)
    with pytest.raises(RuntimeError, match='still_in_use'):
        r.close()
    r.finish(job)
    r.close()
    with pytest.raises(RuntimeError, match='closed'):
        begin(r, seq=3)


@pytest.mark.parametrize('bad', ['alive_thread', 'permitted', 'held'])
def test_final_close_requires_thread_exit_and_released_controller(bad):
    r, counts, _, _ = setup()
    if bad == 'permitted':
        r.controller.input.enable_inputs()
    if bad == 'held':
        r.controller.input.held_snapshot['q'] = 1
    with pytest.raises(RuntimeError):
        r.close(thread=SimpleNamespace(is_alive=lambda: bad == 'alive_thread'))
    assert counts['close'] == 0 and not r.audit.detached


def test_controller_construction_failure_closes_reader():
    closed = []
    def fail(*args, **kw):
        raise ValueError('constructor')
    with pytest.raises(ValueError, match='constructor'):
        MaintenanceResources(lambda: SimpleNamespace(close=lambda: closed.append(True)), fail, FakeAudit)
    assert closed == [True]


def test_between_job_release_is_preserved_without_claiming_next_command():
    r, _, _, events = setup()
    r.controller.input.disable_inputs()  # simulated runtime.start after mutex
    job = begin(r, seq=7)
    between = [e for e in events if e.get('job_context') == 'between_maintenance_jobs']
    assert len(between) == 1
    assert between[0]['command_seq'] is None and between[0]['round_id'] is None
    r.finish(job)
    r.controller.input.disable_inputs()  # simulated stop after the final job
    r.close()
    assert len([e for e in events if e.get('job_context') == 'between_maintenance_jobs']) == 2
