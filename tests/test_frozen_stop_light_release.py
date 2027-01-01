"""Frozen human combat only. The actual scheduler uses fake keys, clock and ownership."""
from contextlib import contextmanager
import threading

import pytest

from pvpbot2.input_runtime import ActionRequest, InputRuntime
from pvpbot2.tactic_actions import Tactic
from tests.test_input_runtime import FakeBackend, FakeLock, until
from tests.test_stop_light_execution264 import Clock, NEUTRAL_STOP_S, events, fire, observe, row, start


@pytest.fixture
def runtime():
    rt = InputRuntime(FakeBackend(), exclusive_lock=FakeLock(), clock=Clock(),
                      heartbeat_timeout_s=10., full_tactics=True)
    rt.start()
    try:
        rt.pause_policy()
        rt.observe_mouse_dispatch = True
        rt.resume_policy(verified_arm=True)
        yield rt
    finally:
        rt.close()


@contextmanager
def delayed_stop_release(rt, *, fail=False):
    """Freeze only the physical key-up, after a genuine stop-Light press."""
    request = start(rt, body=10020113, held=('space',))
    fire(rt)
    fired = rt.snapshot()['stop_light_commitment']
    assert fired['stage'] == 'fired' and fired['light_pressed']
    rt.clock.t = fired['actual_light_at'] + .015
    first = row(rt, 10000000, sequence=5683)
    entered, finish, returned = threading.Event(), threading.Event(), threading.Event()
    release = rt.backend.release

    def blocked(key):
        with rt.backend.lock:
            if key == 'light' and not entered.is_set():
                entered.set()
                finish.wait(1)
                returned.set()
                if fail:
                    raise OSError('offline release failure')
            release(key)

    rt.backend.release = blocked
    try:
        with rt._cv:
            rt.clock.t = fired['actual_light_at'] + rt.tap_s
            rt._cv.notify_all()
        assert entered.wait(1)
        yield request, first, returned
    finally:
        finish.set()
        assert returned.wait(1)
        rt.backend.release = release


def observe_frame(rt, sample):
    """Use the observer order of an ordinary combat frame."""
    assert rt.observe_guard_roll_walk(sample, control_available=True) is None
    rt.observe_guard_reset_source(sample, control_available=True, consume_result=False)
    assert not rt.drain_guard_reset_results(observed_at=sample['read_ended'])
    rt.observe_stop_light_observation(sample, control_available=True)
    return rt.drain_stop_light_results(observed_at=sample['read_ended'])


def test_fired_release_does_not_park_the_policy_or_invent_a_keyup(runtime):
    rt = runtime
    with delayed_stop_release(rt) as (request, first, returned):
        # J02 frame 5683 predates the release. Its observer runs during the call.
        assert [r['status'] for r in observe_frame(rt, first)] == ['scheduled', 'fired']
        assert not returned.is_set()
        state = rt.snapshot()
        assert state['dispatch_in_flight']['operation'] == 'release'
        assert state['pending'] == {'light': request.request_id}
        assert state['held'] == ['light', 'space']
        assert state['stop_light_commitment']['stage'] == 'fired'
        with pytest.raises(RuntimeError, match='commitment'):
            rt.submit(ActionRequest('early-move', direction=4))
        rt.submit(ActionRequest('keep'))
        rt.clock.t += .025
        second = row(rt, 27032000, sequence=5684)
        second['input'] = rt.combat_input_snapshot()
        receipt, = observe_frame(rt, second)
        assert receipt['status'] == 'confirmed' and receipt['observed_at'] == second['read_ended']
        assert not observe_frame(rt, second)
        assert rt.snapshot()['stop_light_commitment'] is None
        after = rt.combat_input_snapshot()
        assert after['stop_light_commitment'] is None
        assert after['held'] == ['light', 'space'] and after['pending'] == {'light': request.request_id}
        assert second['input']['stop_light_commitment']['stage'] == 'fired'
        assert first['input']['stop_light_commitment']['stage'] == 'fired'
        rt.submit(ActionRequest('legal-move', direction=4))
        assert [q[0].request_id for q in rt._queue] == ['keep', 'legal-move']
        assert not returned.is_set()
        assert not any(e['operation'] == 'release' and e['key'] == 'light'
                       for e in events(rt, 'key_event'))
    until(lambda: 'd' in rt.snapshot()['held'])
    assert not rt.snapshot()['pending'] and 'dispatch_in_flight' not in rt.snapshot()
    assert [e['operation'] for e in events(rt, 'key_event') if e['key'] == 'light'] == ['press', 'release']
    assert [e['request_id'] for e in events(rt, 'action_dispatched')][-2:] == ['keep', 'legal-move']
    assert len(events(rt, 'stop_light_commitment_released')) == 1


def test_roll_supersedes_fired_commitment_once_during_keyup(runtime):
    rt = runtime
    with delayed_stop_release(rt) as (request, first, returned):
        observe_frame(rt, first)
        rt.submit(ActionRequest('roll', tactic=1, direction=3))
        assert rt.snapshot()['stop_light_commitment'] is None
        assert rt.combat_input_snapshot()['pending'] == {'light': request.request_id}
        released, = events(rt, 'stop_light_commitment_released')
        assert released['reason'] == 'superseded_by_sampled_roll'
        assert not returned.is_set()
    until(lambda: rt.snapshot()['pending'] == {'space': 'roll'})
    assert len(events(rt, 'stop_light_commitment_released')) == 1


@pytest.mark.parametrize('fault', ['F10', 'stale_queue', 'backend_failure'])
def test_stop_or_failure_drops_queue_and_releases_without_replaying(runtime, fault):
    rt = runtime
    with delayed_stop_release(rt, fail=fault == 'backend_failure') as (_, first, returned):
        observe_frame(rt, first)
        rt.submit(ActionRequest('queued', tactic=Tactic.JUMP))
        assert not returned.is_set()
        if fault == 'F10':
            stopper = threading.Thread(target=rt.request_stop, args=('test_F10',))
            stopper.start()
            assert rt._closing.wait(.5)
            with pytest.raises(RuntimeError, match='disabled'):
                rt.submit(ActionRequest('forbidden'))
        elif fault == 'stale_queue':
            rt.clock.t += rt.max_queue_age_s + .001
    if fault == 'F10':
        stopper.join(1)
        assert not stopper.is_alive()
    until(lambda: rt._halt.is_set())
    state = rt.snapshot()
    assert not state['enabled'] and not state['held'] and not state['pending']
    assert state['stop_light_commitment'] is None and 'dispatch_in_flight' not in state
    assert not rt._queue and not rt._scheduled and not rt.backend.enabled
    if fault == 'backend_failure':
        assert rt.fault_reason.startswith('input_scheduler_error:OSError:')
        assert not any(e['operation'] == 'release' and e['key'] == 'light'
                       for e in events(rt, 'key_event'))
    elif fault == 'F10':
        assert rt.fault_reason == 'test_F10'
    else:
        assert rt.fault_reason == 'stale_input_queue'
    assert not any(e.get('request_id') == 'queued' for e in events(rt, 'key_event'))
    assert not any(e[:2] == ('press', 'jump') for e in rt.backend.events)


@pytest.mark.parametrize('field, change', [
    ('stop_light_commitment', {'stage': 'queued'}),
    ('stop_light_commitment', {'stage': 'waiting'}),
    ('stop_light_commitment', {'light_pressed': False}),
    ('stop_light_commitment', {'request_id': 'other'}),
    ('dispatch_in_flight', {'operation': 'press'}),
    ('dispatch_in_flight', {'key': 'guard'}),
    ('dispatch_in_flight', {'request_id': 'other'}),
    ('pending', {'light': 'other'}),
    ('pending', {'space': 'roll'}),
    ('guard_roll_walk', {'request_id': 'roll'}),
    ('guard_reset_light', {'request_id': 'guard'}),
    ('stop_light_pending', {'request_id': 'light'}),
    ('held', ['space']),
])
def test_unrelated_mouse_calls_and_active_sequences_stay_exclusive(runtime, field, change):
    rt = runtime
    with delayed_stop_release(rt) as (_, _, returned):
        view = rt.combat_input_snapshot()
        assert rt._policy_can_share_dispatch(view)
        if isinstance(view[field], dict):
            view[field].update(change)
        else:
            view[field] = change
        assert not rt._policy_can_share_dispatch(view)
        assert not returned.is_set()


def test_press_before_fired_is_exclusive_even_after_wait_was_cleared(runtime):
    rt = runtime
    start(rt)
    entered, finish, observing = threading.Event(), threading.Event(), threading.Event()
    press = rt.backend.press
    snapshots = []

    def blocked(key):
        with rt.backend.lock:
            entered.set()
            assert finish.wait(2)
            press(key)

    def policy_read():
        rt._frozen_policy_thread = threading.current_thread()
        observing.set()
        snapshots.append(rt.snapshot())

    rt.backend.press = blocked
    reader = threading.Thread(target=policy_read)
    try:
        observe(rt, 10022200, sequence=11, advance=NEUTRAL_STOP_S)
        assert entered.wait(1)
        primary = rt.combat_input_snapshot()
        assert primary['stop_light_pending'] is None
        assert primary['stop_light_commitment']['stage'] == 'waiting'
        assert primary['dispatch_in_flight']['operation'] == 'press'
        reader.start()
        assert observing.wait(1)
        reader.join(.03)
        assert reader.is_alive() and not snapshots
    finally:
        finish.set()
        if reader.ident is not None:
            reader.join(1)
        rt.backend.press = press
        rt._frozen_policy_thread = threading.current_thread()
    assert not reader.is_alive()
    assert snapshots[0]['stop_light_commitment']['stage'] == 'fired'
    assert 'dispatch_in_flight' not in snapshots[0]
