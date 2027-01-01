"""Frozen human release ordering with the real scheduler and no OS input."""
from contextlib import contextmanager
import threading
from types import SimpleNamespace as NS

import pytest

from pvpbot2.guard_reset_option import GuardResetOption, INTENT_VERSION
from pvpbot2.input_runtime import InputRuntime, ActionRequest
from pvpbot2.tactic_actions import Tactic
from tests.test_input_runtime import FakeBackend, FakeLock, until
from tests.test_stop_light_execution264 import Clock, events


@pytest.fixture
def runtime():
    rt = InputRuntime(FakeBackend(), exclusive_lock=FakeLock(), clock=Clock(),
                      heartbeat_timeout_s=10., full_tactics=True, resource_tactics=True)
    rt.start()
    try:
        rt.pause_policy()
        rt.observe_mouse_dispatch = True
        rt.resume_policy(verified_arm=True)
        yield rt
    finally:
        rt.close()


def guard(rt):
    rt.submit(ActionRequest('a416', direction=1, sprint=1, tactic=Tactic.GUARD_HOLD))
    until(lambda: rt.snapshot()['held_tactics'] == {'guard': 'a416'})


@contextmanager
def blocked_release(rt, key='guard', *, fault=None):
    enter, resume, returned = threading.Event(), threading.Event(), threading.Event()
    original = rt.backend.release
    callers = []

    def release(k):
        with rt.backend.lock:
            if key == k and not enter.is_set():
                callers.append(threading.current_thread())
                enter.set()
                resume.wait(1)
                returned.set()
                if fault == 'failed':
                    raise OSError('simulated mouse error')
                if fault == 'still_held':
                    return
            original(k)

    rt.backend.release = release
    try:
        yield enter, returned
    finally:
        resume.set()
        if enter.is_set():
            assert returned.wait(1)
        rt.backend.release = original
        assert callers == [rt._thread]


def test_cancelled_option_keeps_true_state_until_keyup_then_accepts_next_light(runtime):
    rt = runtime
    guard(rt)
    log = []
    manager = NS(row=dict(read_ended=rt.clock()), backend=NS(local=NS(runtime=rt),
                 emit=lambda tag, **kw: log.append((tag,kw))))
    option = GuardResetOption(manager, version=INTENT_VERSION)
    option.active = dict(guard_request_id='a416', light_request_id='a431')
    with blocked_release(rt) as (enter, returned):
        option.receipt(dict(request_id='a431', status='cancelled',
                            reason='latest_source_invalid_at_fire', light_pressed=False))
        assert not option.active and log[0][1]['status'] == 'aborted'
        assert enter.wait(1) and not returned.is_set()
        for state in (rt.snapshot(), rt.combat_input_snapshot()):
            assert state['held'] == ['guard','space','w']
            assert state['held_tactics'] == {'guard':'a416'}
            assert state['pending'] == state['pending_release'] == {'guard':'a416:option_abort'}
            assert state['dispatch_in_flight']['operation'] == 'release'
        assert not events(rt, 'tactic_release') and not events(rt, 'hurt_tactics_released')
        rt.submit(ActionRequest('fresh-light', direction=1, tactic=Tactic.LIGHT))
        assert not returned.is_set()
        assert not any(e['key'] == 'light' for e in events(rt, 'key_event'))
    until(lambda: 'light' in rt.snapshot()['held'])
    completed, = events(rt,'hurt_tactics_released')
    assert completed['input_after']['held'] == ['space','w']
    assert not completed['input_after']['pending'] and 'pending_release' not in completed['input_after']
    assert completed['retired_keys'] == ['guard']
    assert [(e['operation'], e['key'], e['request_id']) for e in events(rt,'key_event')][-2:] == [
        ('release','guard','a416:option_abort'), ('press','light','fresh-light')]


def test_roll_guard_cleanup_preserves_newer_owner(runtime):
    rt = runtime
    guard(rt)
    assert not rt.release_owned_guard('wrong', request_id='late')['released']
    with blocked_release(rt) as (enter, returned):
        result = rt.release_owned_guard('a416', request_id='end-roll')
        assert not result['released'] and result['release_pending']
        assert enter.wait(1) and not returned.is_set()
        rt.submit(ActionRequest('new-owner', direction=1, tactic=Tactic.GUARD_HOLD))
        assert not returned.is_set()
    until(lambda: rt.snapshot()['held_tactics'].get('guard') == 'new-owner')
    assert not rt.release_owned_guard('a416', request_id='late')['released']
    assert 'guard' in rt.snapshot()['held']
    assert [e['operation'] for e in events(rt,'key_event') if e['key']=='guard'] == ['press','release','press']


@pytest.mark.parametrize('key, tactic', [('guard', Tactic.GUARD_TAP), ('light', Tactic.LIGHT)])
def test_hurt_retires_old_pulse_popped_and_queued_requests_before_keyup(runtime, key, tactic):
    rt = runtime
    rt.submit(ActionRequest('pulse', direction=1, tactic=tactic))
    until(lambda: key in rt.snapshot()['held'])
    with blocked_release(rt, key) as (enter, returned):
        with rt._state_lock, rt._cv:
            epoch = rt._tactic_epoch
            rt.submit(ActionRequest('queued', direction=3, tactic=Tactic.JUMP))
            proof = rt.interrupt_tactics('hurt', observed_at=rt.clock())
            assert proof['release_pending'] and proof['completed_at'] is None and not proof['retired_keys']
            assert proof['cancelled_queued_request_ids'] == ['queued']
            assert proof['input_after']['pending_release'] == {key:'hurt'}
            assert rt._tactic_epoch == epoch+1
            assert all(item[4]!='pulse' for item in rt._scheduled)
        assert enter.wait(1) and not returned.is_set()
    until(lambda: not rt.snapshot()['pending'])
    rt._apply(ActionRequest('popped', tactic=Tactic.JUMP), rt.clock(), epoch)
    assert events(rt, 'queued_action_cancelled_by_hurt')[-1]['request_id']=='popped'
    assert not any(e['key']=='jump' for e in events(rt,'key_event'))
    assert rt.snapshot()['held']==['w']


@pytest.mark.parametrize('fault', ['F10','stale','failed','still_held'])
def test_failed_or_late_release_never_replays_queued_press(runtime, fault):
    rt = runtime
    guard(rt)
    with blocked_release(rt, fault=fault) as (enter, returned):
        proof = rt.interrupt_tactics('abort', observed_at=rt.clock())
        assert proof['release_pending'] and enter.wait(1) and not returned.is_set()
        rt.submit(ActionRequest('queued', direction=1, tactic=Tactic.LIGHT))
        if fault == 'F10':
            stopping = threading.Thread(target=rt.request_stop, args=('F10',))
            stopping.start()
            assert rt._closing.wait(.5)
            with pytest.raises(RuntimeError, match='disabled'):
                rt.submit(ActionRequest('forbidden', tactic=Tactic.LIGHT))
        elif fault == 'stale':
            rt.clock.t += rt.max_queue_age_s+.001
    if fault == 'F10':
        stopping.join(1)
        assert not stopping.is_alive() and rt.fault_reason=='F10'
    until(lambda: rt._halt.is_set())
    state=rt.snapshot()
    assert not state['held'] and not state['enabled'] and not state['pending']
    assert 'pending_release' not in state and 'dispatch_in_flight' not in state
    assert not rt._queue and not rt._scheduled and not rt.backend.enabled
    assert not any(e[:2] == ('press','light') for e in rt.backend.events)
    if fault in ('failed','still_held'):
        assert rt.fault_reason.startswith('input_scheduler_error')
        assert not events(rt,'hurt_tactics_released') and not events(rt,'tactic_release')
    elif fault=='stale':
        assert rt.fault_reason=='stale_input_queue'


@pytest.mark.parametrize('kind', ['pause','stop','replaced','late'])
def test_cleanup_pending_before_dispatch_cannot_cross_a_handoff(runtime, kind):
    rt = runtime
    guard(rt)
    with rt._state_lock, rt._cv:
        rt.interrupt_tactics('hurt', observed_at=rt.clock())
        assert rt.snapshot()['pending_release']=={'guard':'hurt'}
        if kind=='stop':
            rt.request_stop('F10')
        elif kind=='pause':
            rt.pause_policy()
            rt.resume_policy(verified_arm=True)
        elif kind=='late':
            rt.clock.t+=rt.max_queue_age_s+.01
        else:
            rt._hold_tactic('guard','replacement')
    if kind=='late':
        until(lambda: rt._halt.is_set())
        assert rt.fault_reason=='input_pulse_deadline_missed'
    state=rt.snapshot()
    assert 'pending_release' not in state and not state['pending']
    assert not events(rt,'hurt_tactics_released')
    if kind=='replaced':
        assert state['held_tactics']=={'guard':'replacement'}
        assert 'guard' in state['held']
    else:
        assert not state['held']


@pytest.mark.parametrize('kind', ['training','foreign_caller','multiple_keys','active_sequence'])
def test_foreign_or_complex_interrupt_stays_exclusive(runtime,kind):
    rt = runtime
    guard(rt)
    if kind=='training':
        rt.observe_mouse_dispatch=False
    elif kind=='foreign_caller':
        rt._frozen_policy_thread=None
    elif kind=='multiple_keys':
        rt.submit(ActionRequest('jump',direction=1,tactic=Tactic.JUMP))
        until(lambda: 'jump' in rt.snapshot()['held'])
    elif kind=='active_sequence':
        rt._guard_roll_walk={'request_id':'active'}
    proof=rt.interrupt_tactics('hurt',observed_at=rt.clock())
    assert proof['completed_at'] is not None and 'guard' in proof['retired_keys']
    assert not events(rt,'tactic_release_queued')
    assert rt.snapshot()['held']==['space','w']
    rt._guard_roll_walk=None
