"""089 finite Space-already-up regression; fake keys, no live device access."""
from copy import deepcopy
from dataclasses import asdict, replace
import json

import pytest

from pvpbot2.guarded_roll import VERSION, VERSION_V2, guarded_roll_source
from pvpbot2.input_runtime import ActionRequest
from pvpbot2.roll_timing_gate import RollTimingConfig, evaluate_roll_timing
from tests.test_guarded_roll import source
from tests.test_guard_roll_walk_runtime import runtime, request, observation, advance, pulses
from tests.test_input_runtime import until
from tests.test_roll_timing_gate import frames


def v2_action(rt, *, space_up=True, guard_id=10019002):
    base = request(rt)
    if space_up:
        rt.backend.release('space')
        rt.backend.release('guard')
    return replace(base, guard_roll_walk_source={**base.guard_roll_walk_source,
        'version':VERSION_V2, 'guard_animation_id':guard_id})


def waiting(rt, **kwargs):
    action = v2_action(rt, **kwargs)
    rt.submit(action)
    until(lambda: rt.snapshot()['guard_roll_walk'] is not None)
    return action


def test_v2_source_keeps_exact_six_fields_and_v1_space_held_compatibility():
    row = source()
    assert guarded_roll_source(row, 10., VERSION)['version'] == VERSION
    assert guarded_roll_source(row, 10., VERSION_V2)['version'] == VERSION_V2
    row['input']['held'] = ['a','s']
    row['slots'][0]['animation_clock_companion']['animation_id'] = 10019002
    proof = guarded_roll_source(row, 10., VERSION_V2)
    assert set(proof) == {'version','actor_id','sequence','sampled_at','body_animation_id','guard_animation_id'}
    assert guarded_roll_source(row, 10., VERSION) is None


@pytest.mark.parametrize('change', ['no_direction','space_pending','other_guard','no_guard','unknown_body','stale','dead'])
def test_space_up_extension_is_limited_to_actual_direction_release_layer_and_valid_source(change):
    row = source(); row['input']['held']=['a','s']
    row['slots'][0]['animation_clock_companion']['animation_id']=10019002
    if change=='no_direction':row['input']['held']=[]
    if change=='space_pending':row['input']['pending']={'space':'old'}
    if change=='other_guard':row['slots'][0]['animation_clock_companion']['animation_id']=10019000
    if change=='no_guard':row['slots'][0]['animation_clock_companion']=None
    if change=='unknown_body':row['slots'][0]['animation_internal_id']=10026030
    if change=='stale':row['slots'][0]['sample_ended']=9.
    if change=='dead':row['slots'][1]['hp']=0
    assert guarded_roll_source(row, 10., VERSION_V2) is None


def test_v2_space_up_never_represses_until_actual_walk_without_release_layer(runtime):
    action = waiting(runtime)
    wait = runtime.snapshot()['guard_roll_walk']
    assert wait['source']['version']==VERSION_V2
    assert wait['space_reference_kind']=='already_up_verified_at_dispatch'
    assert runtime.snapshot()['held']==['a','s'] and not pulses(runtime)
    assert not [e for e in runtime._audit if e['event']=='key_event' and e['key']=='space']
    first=observation(runtime, body=10020210, companion=10019002)
    assert runtime.observe_guard_roll_walk(first,control_available=True)['status']=='waiting'
    second=observation(runtime,seq=12,body=10020112,companion=10019002)
    assert runtime.observe_guard_roll_walk(second,control_available=True)['reason']=='Guard_release_layer_still_present'
    third=observation(runtime,seq=13,body=10020112,companion=None)
    assert runtime.observe_guard_roll_walk(third,control_available=True)['status']=='ready_queued'
    until(lambda:len(pulses(runtime))==1)
    assert runtime.snapshot()['pending']=={'space':action.request_id}
    advance(runtime,.059)
    assert 'space' in runtime.snapshot()['held']
    advance(runtime,.002)
    until(lambda:not runtime.snapshot()['pending'])
    keys=[(e['operation'],e['key']) for e in runtime._audit if e['event']=='key_event']
    assert keys==[('press','space'),('release','space')]
    assert [e['request'] for e in runtime._audit if e['event']=='action_sampled']==[asdict(action)]
    result=runtime.observe_guard_roll_walk({},control_available=True)
    assert result['event']=='guard_roll_walk_pulse_started' and result['version']==VERSION_V2


def test_v2_still_accepts_original_space_held_path(runtime):
    waiting(runtime,space_up=False,guard_id=10019001)
    assert runtime.snapshot()['guard_roll_walk']['space_reference_kind']=='physical_keyup'
    assert runtime.snapshot()['held']==['a','guard','s']
    runtime.observe_guard_roll_walk(observation(runtime),control_available=True)
    until(lambda:len(pulses(runtime))==1)


@pytest.mark.parametrize('version,guard_id', [(VERSION,10019002),(VERSION_V2,10019000)])
def test_space_up_never_bypasses_legacy_or_nonrelease_source_validation(runtime,version,guard_id):
    action=v2_action(runtime,guard_id=guard_id)
    action=replace(action,guard_roll_walk_source={**action.guard_roll_walk_source,'version':version})
    runtime.submit(action)
    until(lambda:any(e['event']=='guard_roll_walk_cancelled' for e in runtime._audit))
    assert not runtime.snapshot()['pending'] and not pulses(runtime)


@pytest.mark.parametrize('change', ['sampled_direction','actual_direction','hurt_source','actor','stop','timeout'])
def test_v2_pending_single_request_cancels_on_direction_source_or_control_change(runtime,change):
    waiting(runtime)
    if change=='sampled_direction':
        runtime.submit(ActionRequest('next_none',direction=3,sprint=0,tactic=0))
        until(lambda:runtime.snapshot()['guard_roll_walk'] is None)
    elif change=='actual_direction':
        runtime.backend.release('a')
        runtime.observe_guard_roll_walk(observation(runtime,companion=None),control_available=True)
    elif change in ('hurt_source','actor'):
        row=observation(runtime,companion=None)
        if change=='hurt_source':row['slots'][0]['animation_internal_id']=5000
        else:row['slots'][0]['local_id']=99
        runtime.observe_guard_roll_walk(row,control_available=True)
    elif change=='stop':runtime.request_stop('user_stop')
    else:
        advance(runtime,.251)
        until(lambda:runtime.snapshot()['guard_roll_walk'] is None)
    assert not pulses(runtime) and not runtime.snapshot()['pending']
    assert any(e['event']=='guard_roll_walk_cancelled' and e['version']==VERSION_V2 for e in runtime._audit)


def test_v2_onset_uses_configured_transition_calibration_and_preserves_too_early_rejection(frames):
    row=source();row['external_gap']=False;row['input']['held']=['a','s']
    row['slots'][0]['animation_clock_companion']['animation_id']=10019002
    row['slots'][1].update(animation_clock_observed=True,animation_clock_status='observed',
        animation_internal_id=27032000,animation_elapsed_seconds=.2,animation_duration_seconds=2.,animation_speed=1.)
    configuration=dict(guarded_roll_transition_version=VERSION_V2,guarded_roll_onset_bounds_s=[.04,.34],
        locomotion_dodge_fallbacks=[dict(animation_id=10020210,
            evidence_sha256='3e6bd4ee6f0c71560679641fefd908df10a5f42075b44a8d53e5531d622f38ab',
            standing_latency_bounds_s=[.04,.14])])
    config=RollTimingConfig(**configuration)
    json.dumps(configuration)
    proof=evaluate_roll_timing(frames,row,10.,config)
    assert proof['guarded_roll_source']['version']==VERSION_V2
    assert proof['predicted_roll_onset_bounds']['latest_at']==pytest.approx(10.34)
    assert proof['guarded_roll_wait_deadline_s']==.250
    assert not proof['allowed']  # Ordinary RUN .14 would wrongly look timely.
    later=deepcopy(row);later['slots'][1].update(animation_internal_id=27032020,animation_elapsed_seconds=.08)
    proof=evaluate_roll_timing(frames,later,10.,config)
    assert proof['allowed']


def ring_observation(rt, previous, *, unknown=False, dt=.01):
    advance(rt,dt)
    row=deepcopy(previous)
    row.update(sequence=previous['sequence']+1,read_ended=rt.clock(),input=rt.snapshot())
    for slot in row['slots']:slot['sample_ended']=rt.clock()
    if unknown:
        row['slots'][0].update(animation_clock_observed=False,animation_clock_status='unavailable',
            animation_internal_id=None,animation_elapsed_seconds=None,animation_duration_seconds=None,
            animation_clock_companion=None,read_errors={'animation_clock':
                'RuntimeError: slot 0 animation clock unavailable after 3 attempts: '
                'animation clock ring indices are inconsistent: read=1, write=1'})
    return row


def begin_ring_case(rt):
    waiting(rt)
    reliable=observation(rt,companion=10019002)
    assert rt.observe_guard_roll_walk(reliable,control_available=True)['status']=='waiting'
    return reliable


def test_v2_single_093_ring_read_race_waits_without_keys_then_requires_real_ready_source(runtime):
    reliable=begin_ring_case(runtime)
    deadline=runtime.snapshot()['guard_roll_walk']['deadline']
    missing=ring_observation(runtime,reliable,unknown=True)
    result=runtime.observe_guard_roll_walk(missing,control_available=True)
    assert result['reason']=='single_ring_clock_read_retry' and not pulses(runtime)
    assert runtime.snapshot()['guard_roll_walk']['deadline']==deadline
    recovered=ring_observation(runtime,reliable)
    recovered['sequence']=missing['sequence']+1
    assert runtime.observe_guard_roll_walk(recovered,control_available=True)['status']=='waiting'
    assert not pulses(runtime)  # Reliable 19002 is still not a ready source.
    ready=ring_observation(runtime,recovered)
    ready['slots'][0]['animation_clock_companion']=None
    assert runtime.observe_guard_roll_walk(ready,control_available=True)['status']=='ready_queued'
    until(lambda:len(pulses(runtime))==1)
    assert pulses(runtime)[0]['request_id']=='roll:original'
    advance(runtime,.061)
    until(lambda:not runtime.snapshot()['pending'])
    assert len(pulses(runtime))==1


@pytest.mark.parametrize('change',['second_unknown','other_error','hp_change','direction_change',
    'unknown_cause','space_down','slow_speed','hurt_on_recovery','damage_on_recovery',
    'late_recovery','stop','ready_queued','v1','unequal_indices'])
def test_ring_read_retry_never_relaxes_other_safety_boundaries(runtime,change):
    reliable=begin_ring_case(runtime)
    missing=ring_observation(runtime,reliable,unknown=True)
    if change=='v1':runtime._guard_roll_walk['source']['version']=VERSION
    elif change=='other_error':missing['slots'][0]['read_errors']['position']='bad'
    elif change=='hp_change':missing['slots'][0]['hp']-=1
    elif change=='direction_change':missing['input']['held']=['s']
    elif change=='unknown_cause':missing['slots'][0]['read_errors']['animation_clock']='unknown'
    elif change=='unequal_indices':
        missing['slots'][0]['read_errors']['animation_clock']='animation clock ring indices are inconsistent: read=1, write=2'
    elif change=='space_down':
        runtime.backend.press('space');missing['input']=runtime.snapshot()
    elif change=='slow_speed':missing['slots'][0]['animation_speed']=.5
    elif change=='ready_queued':runtime._guard_roll_walk['ready']={'stale':True}
    first=runtime.observe_guard_roll_walk(missing,control_available=True)
    if change in {'second_unknown','hurt_on_recovery','damage_on_recovery','late_recovery','stop'}:
        assert first['status']=='waiting'
        if change=='stop':runtime.request_stop('user_stop')
        else:
            following=ring_observation(runtime,reliable,unknown=change=='second_unknown',
                                       dt=.07 if change=='late_recovery' else .01)
            following['sequence']=missing['sequence']+1
            if change=='hurt_on_recovery':following['slots'][0]['animation_internal_id']=5000
            if change=='damage_on_recovery':following['slots'][0]['hp']-=1
            assert runtime.observe_guard_roll_walk(following,control_available=True)['status']=='cancelled'
    else:assert first['status']=='cancelled'
    assert not pulses(runtime) and not runtime.snapshot()['pending']
