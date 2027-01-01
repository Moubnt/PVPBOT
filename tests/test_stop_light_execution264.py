"""Neutral-stop prefix on the real scheduler with fake clock and key backend."""
from copy import deepcopy
from dataclasses import asdict, replace
from types import SimpleNamespace
import threading

import pytest

from pvpbot2.input_runtime import ActionRequest, InputRuntime
from pvpbot2.local_game import LocalGame
from pvpbot2.stop_light_execution import VERSION, NEUTRAL_STOP_S, SOURCE_BODY_IDS, STOP_BODY_IDS
from tests.test_input_runtime import FakeBackend, FakeLock, until


class Clock:
    t = 1000.

    def __call__(self):
        return self.t


@pytest.fixture
def runtime():
    rt = InputRuntime(FakeBackend(), exclusive_lock=FakeLock(), clock=Clock(),
                      heartbeat_timeout_s=10., full_tactics=True)
    rt.start()
    yield rt
    rt.close()


def events(rt, name):
    return [event for event in rt._audit if event['event'] == name]


def light_presses(rt):
    return [event for event in events(rt, 'key_event')
            if event['key'] == 'light' and event['operation'] == 'press']


def row(rt, body=10020210, *, sequence=10):
    own = dict(valid=True, hp=100, local_id=1, sample_ended=rt.clock(), read_errors={},
               animation_clock_observed=True, animation_clock_status='observed',
               animation_internal_id=body, animation_elapsed_seconds=.1,
               animation_duration_seconds=2., animation_speed=1., animation_clock_companion=None)
    return dict(sequence=sequence, read_ended=rt.clock(), external_gap=False,
                slots=[own, {**own, 'local_id': 2}], input=rt.snapshot())


def observe(rt, body=10020210, *, sequence=10, advance=0., defect=None):
    with rt._state_lock:
        rt.clock.t += advance
        sample = row(rt, body, sequence=sequence)
        if defect:
            defect(sample)
        result = rt.observe_stop_light_observation(sample, control_available=True)
    with rt._cv:
        rt._cv.notify_all()
    return result


def prepare(rt, body=10020210, *, held=('w', 'space')):
    with rt._state_lock:
        for key in held:
            rt.backend.press(key)
        observe(rt, body)
    return ActionRequest('stop-light', tactic=2, sampled_log_prob=-1.23, policy_version='frozen',
        stop_light_source=dict(version=VERSION, actor_id=1, sequence=10,
                               sampled_at=rt.clock(), body_animation_id=body))


def start(rt, **kwargs):
    action = prepare(rt, **kwargs)
    rt.submit(action)
    until(lambda: rt.snapshot()['stop_light_pending'] is not None)
    return action


def fire(rt, body=10022200):
    observe(rt, body, sequence=11, advance=NEUTRAL_STOP_S)
    until(lambda: bool(light_presses(rt)))


@pytest.mark.parametrize('body', sorted(SOURCE_BODY_IDS))
def test_source_stops_wasd_keeps_space_and_fires_at_33ms(runtime, body):
    rt = runtime
    action = start(rt, body=body, held=('w', 'a', 'space'))
    assert rt.snapshot()['held'] == ['space']
    assert rt.snapshot()['pending'] == {'light': action.request_id}
    assert not light_presses(rt)
    observe(rt, 10022200, sequence=11, advance=.030)
    assert not light_presses(rt)
    observe(rt, 10022200, sequence=12, advance=NEUTRAL_STOP_S - .030)
    until(lambda: bool(light_presses(rt)))
    event, = events(rt, 'stop_light_fired')
    assert event['actual_light_at'] - event['stop_at'] == pytest.approx(1 / 30)
    assert event['actual_light_at'] == event['scheduled_light_at']
    assert event['source'] == action.stop_light_source
    assert rt.snapshot()['stop_light_pending'] is None
    assert set(rt.snapshot()['held']) == {'space', 'light'}
    assert not any(e['key'] == 'space' for e in events(rt, 'key_event'))
    assert events(rt, 'action_sampled')[-1]['request'] == asdict(action)
    # The real scheduler owns release; movement stays locked until Light1 is seen.
    with pytest.raises(RuntimeError, match='commitment'):
        rt.submit(ActionRequest('too-early-direction', direction=2))
    assert rt.snapshot()['stop_light_commitment']['stage'] == 'fired'
    observe(rt, 27032000, sequence=13, advance=.1)
    assert rt.snapshot()['stop_light_commitment'] is None
    rt.submit(ActionRequest('next-direction', direction=2))
    until(lambda: 'a' in rt.snapshot()['held'])
    rt.clock.t += rt.tap_s
    with rt._cv:
        rt._cv.notify_all()
    until(lambda: not rt.snapshot()['pending'])
    assert set(rt.snapshot()['held']) == {'a', 'space'}
    assert len(light_presses(rt)) == 1


@pytest.mark.parametrize('body', sorted((SOURCE_BODY_IDS | STOP_BODY_IDS) - {10020210,10022100,10000000}))
def test_fresh_source_or_measured_stop_body_can_dispatch(runtime, body):
    rt = runtime
    start(rt, held=('w',))
    fire(rt, body)
    assert 'space' not in rt.snapshot()['held']


def test_none_keeps_neutral_without_resubmitting_light(runtime):
    rt = runtime
    start(rt)
    rt.submit(ActionRequest('keep-neutral'))
    until(lambda: len(events(rt, 'action_dispatched')) == 2)
    assert rt.snapshot()['held'] == ['space']
    assert rt.snapshot()['stop_light_pending'] is not None
    fire(rt)
    assert len(light_presses(rt)) == 1


def unavailable_clock(sample):
    own = sample['slots'][0]
    own.update(animation_clock_observed=False, animation_clock_status='unavailable',
               animation_internal_id=None, animation_elapsed_seconds=None, animation_duration_seconds=None,
               animation_a=10020111, animation_b=10020111,
               read_errors={'animation_clock': 'ring indices inconsistent: read=1, write=1'})


def test_transient_clock_gap_recovers_before_original_dispatch_deadline(runtime):
    rt = runtime
    start(rt)
    target = rt.snapshot()['stop_light_pending']['scheduled_light_at']
    observe(rt, sequence=11, advance=.010, defect=unavailable_clock)
    assert rt.snapshot()['stop_light_pending']['scheduled_light_at'] == target
    assert rt._stop_light_execution.latest['kind'] == 'unknown'
    assert not light_presses(rt)
    observe(rt, 10022200, sequence=12, advance=.015)
    assert rt._stop_light_execution.latest['kind'] == 'allowed'
    with rt._state_lock:
        rt.clock.t = target
    with rt._cv:
        rt._cv.notify_all()
    until(lambda: bool(light_presses(rt)))
    event, = events(rt, 'stop_light_fired')
    assert event['actual_light_at'] == target
    assert event['scheduled_light_at'] == target
    assert not events(rt, 'stop_light_cancelled')


def test_unknown_at_deadline_cancels_without_reusing_older_ready_proof(runtime):
    rt = runtime
    start(rt)
    target = rt.snapshot()['stop_light_pending']['scheduled_light_at']
    observe(rt, sequence=11, advance=.010, defect=unavailable_clock)
    assert rt.snapshot()['stop_light_pending'] is not None
    with rt._state_lock:
        rt.clock.t = target
    with rt._cv:
        rt._cv.notify_all()
    until(lambda: rt.snapshot()['stop_light_pending'] is None)
    observe(rt, 10022200, sequence=12, advance=.001)
    assert not light_presses(rt)
    assert events(rt, 'stop_light_cancelled')[-1]['monotonic'] == target


def test_late_clock_recovery_cannot_extend_deadline_even_if_scheduler_not_yet_dispatched(runtime):
    rt = runtime
    start(rt)
    observe(rt, sequence=11, advance=.010, defect=unavailable_clock)
    with rt._state_lock:
        observe(rt, 10022200, sequence=12, advance=.024)
        assert rt.snapshot()['stop_light_pending'] is None
    assert not light_presses(rt)
    assert events(rt, 'stop_light_cancelled')[-1]['cancel_reason'] == 'clock_recovered_after_stop_light_deadline'


@pytest.mark.parametrize('public_field', ['animation_a', 'animation_b'])
@pytest.mark.parametrize('identifier', [5000, 5300, 10019500, 60502, 27032000])
def test_known_public_hurt_or_other_body_during_clock_gap_cancels_immediately(runtime, public_field, identifier):
    rt = runtime
    start(rt)
    def defect(sample):
        unavailable_clock(sample)
        sample['slots'][0][public_field] = identifier
    observe(rt, sequence=11, advance=.010, defect=defect)
    assert rt.snapshot()['stop_light_pending'] is None
    assert not light_presses(rt)
    assert events(rt, 'stop_light_cancelled')[-1]['monotonic'] == rt.clock()


def test_conflicting_submit_cannot_cancel_due_press_before_queued_direction_dispatch(runtime):
    rt = runtime
    start(rt)
    with rt._state_lock:
        rt.clock.t += NEUTRAL_STOP_S
        rt.observe_stop_light_observation(row(rt, 10022200, sequence=11), control_available=True)
        with pytest.raises(RuntimeError, match='commitment'):
            rt.submit(ActionRequest('new-direction-at-deadline', direction=3))
        assert rt.snapshot()['stop_light_pending'] is not None
    until(lambda: bool(light_presses(rt)))
    assert 's' not in rt.snapshot()['held']


def test_source_copy_and_late_callback_do_not_revive_cancelled_wait(runtime):
    rt = runtime
    action = start(rt)
    action.stop_light_source['actor_id'] = 99
    assert rt.snapshot()['stop_light_pending']['source']['actor_id'] == 1
    rt.request_stop('F10')
    rt.clock.t += 1
    with rt._state_lock:
        rt._stop_light_execution.scheduled('stop_light_press', action.request_id)
    assert not light_presses(rt)
    assert rt.snapshot()['held'] == []


@pytest.mark.parametrize('kwargs', [dict(direction=2), dict(sprint=1), dict(sprint=2), dict(tactic=1),
                                    dict(tactic=3), dict(tactic=2)])
def test_later_conflict_is_rejected_without_rewriting_sample_or_light(runtime, kwargs):
    rt = runtime
    start(rt)
    with pytest.raises(RuntimeError, match='stop-Light'):
        rt.submit(ActionRequest('new-sample', **kwargs))
    assert rt.snapshot()['stop_light_pending'] is not None
    assert not events(rt, 'stop_light_cancelled')
    fire(rt)
    assert len(light_presses(rt)) == 1


@pytest.mark.parametrize('defect', ['hurt', 'jump', 'attack', 'guard_layer', 'actor', 'dead', 'peer_dead',
                                   'invalid', 'unknown', 'stale_slot', 'gap', 'control', 'epoch',
                                   'stop', 'pause', 'lease', 'no_refresh', 'late_dispatch', 'physical'])
def test_no_delayed_light_after_invalid_source_or_stop(runtime, defect):
    rt = runtime
    start(rt)
    if defect in ('hurt', 'jump', 'attack'):
        observe(rt, {'hurt': 5000, 'jump': 10024000, 'attack': 27032000}[defect], advance=.01)
    elif defect in ('guard_layer', 'actor', 'dead', 'peer_dead', 'invalid', 'unknown', 'stale_slot', 'gap'):
        def alter(sample):
            own = sample['slots'][0]
            if defect == 'guard_layer':
                own['animation_clock_companion'] = dict(animation_id=10019000)
            elif defect == 'actor':
                own['local_id'] = 7
            elif defect == 'dead':
                own['hp'] = 0
            elif defect == 'peer_dead':
                sample['slots'][1]['death_animation'] = True
            elif defect == 'invalid':
                own['valid'] = False
            elif defect == 'unknown':
                own['animation_clock_observed'] = False
            elif defect == 'stale_slot':
                own['sample_ended'] -= .030
            elif defect == 'gap':
                sample['external_gap'] = True
        observe(rt, advance=.01, defect=alter)
    elif defect == 'control':
        rt.observe_stop_light_observation(row(rt), control_available=False)
    elif defect == 'epoch':
        rt.interrupt_tactics('hurt-release', observed_at=rt.clock())
    elif defect == 'stop':
        rt.request_stop('F10')
    elif defect == 'pause':
        rt.pause_policy()
    elif defect == 'lease':
        rt.lease_status = lambda: (False, 'lost', None)
        observe(rt, advance=NEUTRAL_STOP_S)
    elif defect == 'physical':
        rt.backend.press('w')
        observe(rt, advance=NEUTRAL_STOP_S)
    elif defect == 'no_refresh':
        rt.clock.t += NEUTRAL_STOP_S
        with rt._cv:
            rt._cv.notify_all()
    elif defect == 'late_dispatch':
        observe(rt, advance=.065)
    until(lambda: rt.snapshot()['stop_light_pending'] is None)
    rt.clock.t += .1
    with rt._cv:
        rt._cv.notify_all()
    assert not light_presses(rt)
    assert 'light' not in rt.snapshot()['pending']
    assert events(rt, 'stop_light_cancelled')


@pytest.mark.parametrize('defect', ['stale', 'actor', 'missing_proof', 'changed_body'])
def test_prequeue_rejects_unreliable_source_without_stopping_movement(runtime, defect):
    rt = runtime
    action = prepare(rt)
    if defect == 'stale':
        rt.clock.t += .076
    elif defect == 'actor':
        action = replace(action, stop_light_source={**action.stop_light_source, 'actor_id': 7})
    elif defect == 'missing_proof':
        rt._stop_light_execution.latest = None
    else:
        observe(rt, 5000, sequence=11, advance=.001)
    rt.submit(action)
    assert rt.snapshot()['held'] == ['space', 'w']
    assert rt.snapshot()['stop_light_pending'] is None
    assert events(rt, 'stop_light_cancelled')
    assert not rt._queue


@pytest.mark.parametrize('defect', ['none', 'roll', 'heavy', 'move', 'sprint', 'release', 'version',
                                   'hurt', 'attack', 'stop_body', 'extra', 'nan', 'overlap'])
def test_only_exact_sampled_light_and_known_source_can_opt_in(runtime, defect):
    action = prepare(runtime)
    source = deepcopy(action.stop_light_source)
    if defect in ('none', 'roll', 'heavy'):
        action = replace(action, tactic={'none': 0, 'roll': 1, 'heavy': 3}[defect])
    elif defect == 'move':
        action = replace(action, direction=1)
    elif defect in ('sprint', 'release'):
        action = replace(action, sprint=1 if defect == 'sprint' else 2)
    elif defect == 'version':
        source['version'] = 1
    elif defect in ('hurt', 'attack', 'stop_body'):
        source['body_animation_id'] = {'hurt': 5000, 'attack': 27032000, 'stop_body': 10022200}[defect]
    elif defect == 'extra':
        source['future_attack_at'] = 1001
    elif defect == 'nan':
        source['sampled_at'] = float('nan')
    elif defect == 'overlap':
        action = replace(action, guard_reset_light_source={})
    with pytest.raises(ValueError):
        runtime.submit(replace(action, stop_light_source=source))
    assert not light_presses(runtime)


def test_local_fast_observer_wakes_for_stop_light_and_feeds_both_consumers():
    game = LocalGame.__new__(LocalGame)
    game.stopped = threading.Event()
    game.sampler = SimpleNamespace(mode='combat')
    game.maintenance = SimpleNamespace(input=SimpleNamespace(inputs_permitted=False))
    calls = []
    state = dict(enabled=True, fault_reason=None, guard_reset_light=None, stop_light_pending={'request_id': 's'})
    game.runtime = SimpleNamespace(snapshot=lambda: state,
        observe_guard_reset_source=lambda sample, **kw: calls.append(('guard', kw)),
        observe_stop_light_observation=lambda sample, **kw: calls.append(('stop', kw)))
    assert game._guard_execution_pending()
    game._observe_guard_execution(dict(mode='combat', input=dict(control_owner='policy')))
    assert calls == [('guard', dict(control_available=True, consume_result=False)),
                     ('stop', dict(control_available=True))]
    state['stop_light_pending'] = None
    assert not game._guard_execution_pending()


def test_results_are_cut_off_at_observation_time(runtime):
    rt = runtime
    start(rt)
    cutoff = rt.clock()
    fire(rt)
    assert [e['event'] for e in rt.drain_stop_light_results(observed_at=cutoff)] == ['stop_light_scheduled']
    assert [e['event'] for e in rt.drain_stop_light_results(observed_at=rt.clock())] == ['stop_light_fired']


@pytest.mark.parametrize('body,reason', [
    (27032000, 'light1_animation_observed'),
    (5000, 'hurt_or_death_observed'),
    (27034000, 'incompatible_animation_observed'),
])
def test_fired_light_retains_neutral_until_observed_outcome(runtime, body, reason):
    rt = runtime
    start(rt)
    fire(rt)
    assert rt.snapshot()['stop_light_commitment']['stage'] == 'fired'
    observe(rt, 10022200, sequence=12, advance=.05)
    with pytest.raises(RuntimeError, match='commitment'):
        rt.submit(ActionRequest('early-move', direction=1))
    assert not [event for event in events(rt, 'action_sampled')
                if event['request']['request_id'] == 'early-move']
    observe(rt, body, sequence=13, advance=.05)
    assert rt.snapshot()['stop_light_commitment'] is None
    released = events(rt, 'stop_light_commitment_released')[-1]
    assert released['reason'] == reason
    assert released['light_pressed'] is True
    assert released['status'] == ('confirmed' if body == 27032000 else 'released')
    rt.submit(ActionRequest('move-after-evidence', direction=1))
    until(lambda: 'w' in rt.snapshot()['held'])


def test_public_b_light1_confirms_before_internal_clock_catches_up(runtime):
    rt = runtime
    start(rt)
    fire(rt)
    observe(rt, 10022200, sequence=12, advance=.05,
            defect=lambda sample: sample['slots'][0].update(animation_b=27032000))
    assert events(rt, 'stop_light_commitment_released')[-1]['reason'] == 'light1_animation_observed'


def test_old_public_light1_at_submit_cannot_confirm_new_pulse(runtime):
    rt = runtime
    action = prepare(rt)
    observe(rt, 10020210, sequence=11,
            defect=lambda sample: sample['slots'][0].update(animation_a=27032000))
    rt.submit(action)
    until(lambda: rt.snapshot()['stop_light_pending'] is not None)
    assert 27032000 in rt.snapshot()['stop_light_commitment']['source_public_ids']
    fire(rt)
    observe(rt, 10022200, sequence=12, advance=.05,
            defect=lambda sample: sample['slots'][0].update(animation_a=27032000))
    assert rt.snapshot()['stop_light_commitment']['stage'] == 'fired'
    assert not events(rt, 'stop_light_commitment_released')
    observe(rt, 27032000, sequence=13, advance=.05)
    assert events(rt, 'stop_light_commitment_released')[-1]['status'] == 'confirmed'


def test_unknown_after_fired_light_waits_only_until_bounded_timeout(runtime):
    rt = runtime
    start(rt)
    fire(rt)
    observe(rt, sequence=12, advance=.05, defect=unavailable_clock)
    assert rt.snapshot()['stop_light_commitment']['stage'] == 'fired'
    observe(rt, sequence=13, advance=.301, defect=unavailable_clock)
    assert rt.snapshot()['stop_light_commitment'] is None
    released = events(rt, 'stop_light_commitment_released')[-1]
    assert released['reason'] == 'confirmation_timeout_unknown'
    assert released['light_pressed'] is True
    assert not events(rt, 'stop_light_cancelled')


def test_F10_after_firing_releases_all_keys_and_records_fired(runtime):
    rt = runtime
    start(rt)
    fire(rt)
    rt.request_stop('F10')
    assert rt.snapshot()['held'] == []
    assert rt.snapshot()['stop_light_commitment'] is None
    released = events(rt, 'stop_light_commitment_released')[-1]
    assert released['reason'] == 'F10' and released['light_pressed'] is True


def test_queued_commitment_cancelled_by_new_observation_cannot_dispatch(runtime):
    rt = runtime
    action = prepare(rt)
    with rt._state_lock:
        rt.submit(action)
        assert rt.snapshot()['stop_light_commitment']['stage'] == 'queued'
        observe(rt, 5000, sequence=11, advance=.001)
        assert rt.snapshot()['stop_light_commitment'] is None
    until(lambda: bool([e for e in events(rt, 'stop_light_cancelled')
                       if e.get('cancel_reason') == 'commitment_cancelled_before_dispatch']))
    assert not light_presses(rt)


def test_fired_death_releases_before_timeout_and_preserves_key_history(runtime):
    rt = runtime
    start(rt)
    fire(rt)
    observe(rt, sequence=12, advance=.05,
            defect=lambda sample: sample['slots'][0].update(hp=0))
    released = events(rt, 'stop_light_commitment_released')[-1]
    assert released['reason'] == 'hurt_or_death_observed'
    assert released['light_pressed'] is True
    assert len(light_presses(rt)) == 1
