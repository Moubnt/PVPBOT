"""Offline runtime checks with the shared fake key backend and fake clock."""
from dataclasses import replace
from unittest.mock import PropertyMock, patch

import pytest

from pvpbot2.guard_reset_execution import (
    BLOCK_PHASES, DIRECTIONAL_VERSION, OPTION_VERSION, VERSION, observation,
)
from pvpbot2.input_runtime import ActionRequest, DIRECTIONS
from tests.test_guard_reset_execution084 import events, light_presses, runtime, until
from tests.test_guard_reset_option289 import actual


def setup_guard(rt, direction, animation=27032000, *, enable=True):
    rt._guard_reset_execution.allow_directional = enable
    rt.submit(ActionRequest('guard', direction=direction, sprint=1, tactic=10))
    until(lambda: rt.snapshot()['held_tactics'].get('guard') == 'guard')
    phase = BLOCK_PHASES[animation] - .040
    actual(rt, animation, phase, 1)
    source = dict(version=DIRECTIONAL_VERSION, direction=direction, actor_id=1,
                  sequence=1, sampled_at=rt.clock(), guard_request_id='guard',
                  source_animation_id=animation, source_started_at=rt.clock()-phase)
    return ActionRequest('light', direction=direction, tactic=2, guard_reset_light_source=source)


@pytest.mark.parametrize('direction', range(1, 9))
@pytest.mark.parametrize('animation', sorted(BLOCK_PHASES))
def test_directional_reset_keeps_keys_and_waits_for_roll_guard(runtime, direction, animation):
    rt = runtime
    request = setup_guard(rt, direction, animation)
    expected = set(DIRECTIONS[direction]) | {'space', 'guard'}
    assert set(rt.snapshot()['held']) == expected
    rt.submit(request)
    until(lambda: rt.snapshot()['guard_reset_light'] is not None)
    rt.submit(ActionRequest('keep', direction=direction))
    until(lambda: any(e['request_id'] == 'keep' for e in events(rt, 'action_dispatched')))
    assert not light_presses(rt)
    rt.clock.t += .025
    actual(rt, animation, BLOCK_PHASES[animation]-.015, 2)
    if animation == 27032300:
        assert not light_presses(rt)
    else:
        until(lambda: bool(light_presses(rt)))
    rt.clock.t += .020
    actual(rt, 10020113, 0., 3,
           companion=dict(animation_id=10019000, elapsed_seconds=0., duration_seconds=1.))
    until(lambda: bool(light_presses(rt)))
    assert set(rt.snapshot()['held']) == expected | {'light'}
    rt.clock.t += .015
    actual(rt, 27032000, 0., 4)
    until(lambda: bool(events(rt, 'guard_reset_light_completed')))
    result, = events(rt, 'guard_reset_light_completed')
    proof = result['guard_receipt']
    assert proof == observation(proof['observed_row'], proof['sampled_at'], True,
                                finite_option=True, direction=direction)
    if direction != 1:
        assert observation(proof['observed_row'], proof['sampled_at'], True,
                           finite_option=True)['kind'] == 'invalid'
    assert result['source'] == request.guard_reset_light_source
    assert result['guard_observed'] and result['new_light']['clock']['animation_id'] == 27032000
    assert len(light_presses(rt)) == 1 and not rt.snapshot()['pending']
    assert set(rt.snapshot()['held']) == expected - {'guard'}


@pytest.mark.parametrize('version', [VERSION, OPTION_VERSION])
def test_legacy_sources_still_require_w(runtime, version):
    req = setup_guard(runtime, 7)
    legacy = dict(req.guard_reset_light_source, version=version)
    with pytest.raises(ValueError):
        runtime.submit(replace(req, guard_reset_light_source=legacy))
    del legacy['direction']
    with pytest.raises(ValueError):
        runtime.submit(replace(req, guard_reset_light_source=legacy))
    runtime.submit(replace(req, direction=1, guard_reset_light_source=legacy))
    until(lambda: bool(events(runtime, 'guard_reset_light_cancelled')))
    assert not light_presses(runtime)


@pytest.mark.parametrize('direction', [1, 4, 6])
def test_directional_requires_opt_in(runtime, direction):
    assert runtime._guard_reset_execution.allow_directional is False
    req = setup_guard(runtime, direction, enable=False)
    with pytest.raises(ValueError, match='disabled'):
        runtime.submit(req)
    assert not light_presses(runtime)


def test_preselection_observation_never_reads_backend_during_mouse_dispatch(runtime):
    rt = runtime
    req = setup_guard(rt, 6)
    row = dict(sequence=2, read_ended=rt.clock(), input=rt.snapshot(),
               slots=[dict(local_id=i, valid=True, hp=100, sample_ended=rt.clock(),
                           animation_clock_observed=True, animation_clock_status='observed',
                           animation_internal_id=27032000, animation_elapsed_seconds=.70,
                           animation_duration_seconds=2., animation_speed=1., read_errors={})
                      for i in (1, 2)])
    with rt._state_lock, patch.object(type(rt.backend), 'held', new_callable=PropertyMock,
                                      side_effect=AssertionError('backend read blocked')):
        rt.observe_guard_reset_source(row, control_available=True, consume_result=False)
        assert rt._guard_reset_execution.latest['direction'] == req.direction


@pytest.mark.parametrize('value', [False, True, 0, -1, 9, 3.0, None, '3', 1])
def test_source_direction_is_an_exact_nonzero_index_matching_request(runtime, value):
    req = setup_guard(runtime, 3)
    source = dict(req.guard_reset_light_source, direction=value)
    with pytest.raises(ValueError):
        runtime.submit(replace(req, guard_reset_light_source=source))
    del source['direction']
    with pytest.raises(ValueError):
        runtime.submit(replace(req, guard_reset_light_source=source))
    assert not light_presses(runtime)


@pytest.mark.parametrize('defect', ['wrong_owner', 'physical', 'proof', 'later', 'hurt', 'expired'])
def test_directional_never_recreates_missing_hold_or_uses_mismatched_proof(runtime, defect):
    rt = runtime
    req = setup_guard(rt, 7)
    if defect == 'wrong_owner':
        req = replace(req, guard_reset_light_source=dict(req.guard_reset_light_source,
                                                         guard_request_id='other'))
    if defect == 'physical':
        rt.backend.release('d')
    if defect == 'proof':
        rt.backend.release('d')
        req = replace(req, direction=3,
                      guard_reset_light_source=dict(req.guard_reset_light_source, direction=3))
    rt.submit(req)
    if defect in ('later', 'hurt', 'expired'):
        until(lambda: rt.snapshot()['guard_reset_light'] is not None)
        if defect == 'later':
            rt.submit(ActionRequest('change', direction=3))
        elif defect == 'hurt':
            rt.interrupt_tactics('hurt', observed_at=rt.clock())
        else:
            rt.clock.t += .055
            with rt._cv:
                rt._cv.notify_all()
    until(lambda: bool(events(rt, 'guard_reset_light_cancelled')))
    assert not light_presses(rt) and not rt.snapshot()['pending']
    if defect in ('physical', 'proof', 'later'):
        assert set(rt.snapshot()['held']) == {'s', 'space', 'guard'}
