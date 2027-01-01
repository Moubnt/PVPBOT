"""Real shared scheduler with fake keys/clocks; no game, node or policy."""
from copy import deepcopy
from dataclasses import asdict,replace

import pytest

from pvpbot2.input_runtime import ActionRequest,InputRuntime
from pvpbot2.guard_reset_execution import VERSION,FIRE_PHASE_S
from tests.test_input_runtime import FakeBackend,FakeLock,until


class Clock:
    t=1000.
    def __call__(self):return self.t


@pytest.fixture
def runtime():
    r=InputRuntime(FakeBackend(),exclusive_lock=FakeLock(),full_tactics=True,
                   clock=Clock(),heartbeat_timeout_s=10.)
    r.start()
    yield r
    r.close()


def observe(rt,seq,phase,kind='light1',*,advance=0.,control=True,guard_body=10020210,guard_layer=10019000):
    rt.clock.t+=advance
    own=dict(valid=True,hp=100,local_id=1,sample_ended=rt.clock(),read_errors={},
        animation_clock_observed=kind!='unknown',animation_clock_status='observed',
        animation_internal_id=27032000 if kind in('light1','unknown') else guard_body if kind=='guard' else 5000,
        animation_elapsed_seconds=phase,animation_duration_seconds=2.,animation_speed=1.,
        animation_clock_companion=dict(animation_id=guard_layer,elapsed_seconds=phase,duration_seconds=1.)if kind=='guard'else None)
    row=dict(sequence=seq,read_ended=rt.clock(),external_gap=False,
             slots=[own,{**own,'local_id':2}],input=rt.snapshot())
    out=rt.observe_guard_reset_source(row,control_available=control)
    with rt._cv:rt._cv.notify_all()
    return out


def prepare(rt,phase=.68):
    rt.submit(ActionRequest('guard-original',direction=1,sprint=1,tactic=10))
    until(lambda:rt.snapshot()['held_tactics'].get('guard')=='guard-original')
    observe(rt,10,phase)
    return ActionRequest('light-selected',direction=1,sprint=0,tactic=2,
        policy_version='frozen',sampled_log_prob=-1.234,
        guard_reset_light_source=dict(version=VERSION,actor_id=1,guard_request_id='guard-original',
            sequence=10,sampled_at=rt.clock(),source_animation_id=27032000,
            source_started_at=rt.clock()-phase))


def start(rt):
    original=prepare(rt);rt.submit(original)
    until(lambda:rt.snapshot()['guard_reset_light']is not None)
    return original


def events(rt,name):return[e for e in rt._audit if e['event']==name]
def light_presses(rt):return[e for e in events(rt,'key_event')if e['key']=='light'and e['operation']=='press']


def fire(rt):
    observe(rt,11,.70,advance=.02)
    observe(rt,12,.72,advance=.02)
    until(lambda:bool(light_presses(rt)))


def test_one_sampled_light_keeps_original_guard_and_runs_until_observed_new_light(runtime):
    rt=runtime;original=start(rt)
    assert not light_presses(rt)
    assert rt.snapshot()['pending']=={'light':'light-selected'}
    fire(rt)
    assert {'guard','w','space','light'}==set(rt.snapshot()['held'])
    observe(rt,13,0.,'guard',advance=.01)
    assert 'guard'in rt.snapshot()['held']
    assert rt.snapshot()['guard_reset_light']['guard_receipt']['kind']=='guard'
    observe(rt,14,0.,'light1',advance=.01)
    until(lambda:rt.snapshot()['guard_reset_light']is None)
    assert rt.snapshot()['held']==['space','w'] and not rt.snapshot()['pending']
    done,=events(rt,'guard_reset_light_completed')
    assert done['light_pressed'] and done['guard_observed']
    assert done['new_light']['clock']['animation_id']==27032000
    assert len(light_presses(rt))==1
    assert events(rt,'action_sampled')[-1]['request']==asdict(original)
    assert done['guard_release_at']>=done['new_light']['sampled_at']


@pytest.mark.parametrize('body,layer',[(10020110,10019000),(10020110,10019001),(10020210,10019001)])
def test_observed_walk_or_run_guard_receipt_does_not_cancel_selected_reset(runtime,body,layer):
    rt=runtime;start(rt);fire(rt)
    observe(rt,13,0.,'guard',advance=.01,guard_body=body,guard_layer=layer)
    assert rt.snapshot()['guard_reset_light']['guard_receipt']['kind']=='guard'
    observe(rt,14,0.,'light1',advance=.01)
    until(lambda:rt.snapshot()['guard_reset_light']is None)
    assert events(rt,'guard_reset_light_completed')[-1]['guard_observed']
    assert not events(rt,'guard_reset_light_cancelled')
    assert set(rt.snapshot()['held'])=={'space','w'}


@pytest.mark.parametrize('body,layer',[(10020110,10029108),(10020110,0),(5000,10019000)])
def test_unrelated_body_or_companion_is_not_promoted_to_guard(runtime,body,layer):
    rt=runtime;start(rt);fire(rt)
    observe(rt,13,0.,'guard',advance=.01,guard_body=body,guard_layer=layer)
    assert rt.snapshot()['guard_reset_light'] is None
    assert not events(rt,'guard_reset_guard_observed')


def test_none_never_creates_light_and_can_cancel_queued_selected_light_by_moving(runtime):
    rt=runtime;original=prepare(rt)
    rt.submit(ActionRequest('none-before',direction=1,sprint=0,tactic=0))
    until(lambda:len(events(rt,'action_dispatched'))>=2)
    assert not light_presses(rt) and rt.snapshot()['guard_reset_light']is None
    rt.submit(original);until(lambda:rt.snapshot()['guard_reset_light']is not None)
    rt.submit(ActionRequest('chosen-move',direction=2,tactic=0))
    until(lambda:rt.snapshot()['guard_reset_light']is None)
    observe(rt,11,.78,advance=.1)
    assert not light_presses(rt)
    cancelled,=events(rt,'guard_reset_light_cancelled')
    assert not cancelled['light_pressed'] and cancelled['sampled_action_unchanged']
    assert set(rt.snapshot()['held'])=={'a','space','guard'}


@pytest.mark.parametrize('bad', ['none','roll','direction','sprint_release','same_guard_id','shape','version','sourceid','nan'])
def test_optin_validation_never_turns_other_action_into_light(runtime,bad):
    a=prepare(runtime);s=deepcopy(a.guard_reset_light_source)
    if bad=='none':a=replace(a,tactic=0)
    elif bad=='roll':a=replace(a,tactic=1)
    elif bad=='direction':a=replace(a,direction=5)
    elif bad=='sprint_release':a=replace(a,sprint=2)
    elif bad=='same_guard_id':s['guard_request_id']=a.request_id
    elif bad=='shape':s['new_field']='forbidden'
    elif bad=='version':s['version']='future'
    elif bad=='sourceid':s['source_animation_id']=27032010
    elif bad=='nan':s['sampled_at']=float('nan')
    with pytest.raises(ValueError):runtime.submit(replace(a,guard_reset_light_source=s))
    assert not light_presses(runtime)


@pytest.mark.parametrize('defect',['too_early','wrong_owner','missing_w','missing_space','stale_latest'])
def test_initial_source_failure_cancels_without_pressing_or_forcing_keys(runtime,defect):
    rt=runtime;a=prepare(rt,phase=.60 if defect=='too_early'else .68)
    if defect=='wrong_owner':rt._held_tactics['guard']='another-guard'
    elif defect=='missing_w':rt.backend.release('w')
    elif defect=='missing_space':rt.backend.release('space')
    elif defect=='stale_latest':rt.clock.t+=.03
    rt.submit(a)
    until(lambda:bool(events(rt,'guard_reset_light_cancelled')))
    assert not light_presses(rt) and not rt.snapshot()['pending']
    if defect=='missing_w':assert 'w'not in rt.snapshot()['held']
    if defect=='missing_space':assert 'space'not in rt.snapshot()['held']


@pytest.mark.parametrize('defect',['hurt','restart','unknown_at_fire','no_refresh','epoch','physical_change','pause','stop','lease'])
def test_no_stale_selected_light_after_invalidating_source(runtime,defect):
    rt=runtime;start(rt)
    if defect=='hurt':observe(rt,11,0.,'hurt',advance=.01)
    elif defect=='restart':observe(rt,11,0.,advance=.01)
    elif defect=='unknown_at_fire':observe(rt,11,0.,'unknown',advance=.04)
    elif defect=='epoch':rt.interrupt_tactics('hurt-cleanup',observed_at=rt.clock())
    elif defect=='physical_change':
        rt.backend.release('w');observe(rt,11,.72,advance=.04)
    elif defect=='pause':rt.pause_policy()
    elif defect=='stop':rt.request_stop('test-stop')
    elif defect=='lease':
        rt.lease_status=lambda:(False,'test-lost',None)
        observe(rt,11,.72,advance=.04)
    elif defect=='no_refresh':
        rt.clock.t+=.051
        with rt._cv:rt._cv.notify_all()
    until(lambda:rt.snapshot()['guard_reset_light']is None)
    assert not light_presses(rt) and 'light'not in rt.snapshot()['pending']


def test_short_unknown_does_not_infer_guard_and_can_recover_before_fire(runtime):
    rt=runtime;start(rt)
    observe(rt,11,0.,'unknown',advance=.01)
    assert rt.snapshot()['guard_reset_light']['guard_receipt']is None
    observe(rt,12,.70,advance=.01)
    observe(rt,13,.72,advance=.02)
    until(lambda:bool(light_presses(rt)))
    observe(rt,14,0.,advance=.01) # missed Guard must remain unknown
    until(lambda:rt.snapshot()['guard_reset_light']is None)
    e=events(rt,'guard_reset_light_completed')[-1]
    assert e['light_pressed'] and not e['guard_observed']
    assert e['does_not_claim_guard_animation']
    assert e['guard_receipt'] is None
    assert set(rt.snapshot()['held'])=={'space','w'}
    assert not rt.snapshot()['pending']


def test_result_timeout_retains_no_pending_key_and_never_claims_animation(runtime):
    rt=runtime;start(rt);fire(rt)
    observe(rt,13,.76,advance=.04)
    until(lambda:'light'not in rt.snapshot()['held'])
    assert rt.snapshot()['pending']=={'light':'light-selected'}
    rt.clock.t+=.25
    with rt._cv:rt._cv.notify_all()
    until(lambda:rt.snapshot()['guard_reset_light']is None)
    assert not rt.snapshot()['pending']
    e=events(rt,'guard_reset_light_cancelled')[-1]
    assert e['light_pressed'] and e['does_not_claim_guard_or_light_animation']


def test_late_selection_can_fire_but_records_lateness(runtime):
    rt=runtime;a=prepare(rt,phase=FIRE_PHASE_S+.01);rt.submit(a)
    until(lambda:bool(light_presses(rt)))
    fired,=events(rt,'guard_reset_light_fired')
    assert fired['late_s']>=.0099 and fired['target_fire_at']<fired['fired_at']


def test_quantized_source_start_cannot_press_before_observed_phase(runtime):
    import time
    rt=runtime;start(rt)
    # Scheduled wall-time is due, but the actual game phase is still .700.
    observe(rt,11,.700,advance=.038)
    time.sleep(.006)
    assert not light_presses(rt)
    observe(rt,12,FIRE_PHASE_S,advance=.005)
    until(lambda:bool(light_presses(rt)))
    e,=events(rt,'guard_reset_light_fired')
    assert e['latest_proof']['clock']['elapsed_s']>=FIRE_PHASE_S-1e-5


def test_phase_just_below_real_boundary_does_not_claim_window_open(runtime):
    import time
    rt=runtime;start(rt)
    observe(rt,11,FIRE_PHASE_S-0.000002,advance=.040)
    time.sleep(.006)
    assert not light_presses(rt)
    observe(rt,12,FIRE_PHASE_S+.000002,advance=.005)
    until(lambda:bool(light_presses(rt)))


def test_wait_for_phase_is_bounded_without_inventing_an_input(runtime):
    rt=runtime;start(rt)
    observe(rt,11,.700,advance=.038)
    observe(rt,12,.710,advance=.014)
    until(lambda:rt.snapshot()['guard_reset_light']is None)
    assert not light_presses(rt)
    assert events(rt,'guard_reset_light_cancelled')[-1]['reason']=='selected_Light_phase_not_reached_within_50ms'


def test_expired_proof_waits_for_next_33ms_read_without_firing_stale_phase(runtime):
    import time
    rt=runtime;a=prepare(rt,phase=.7000007);rt.clock.t+=.012;rt.submit(a)
    until(lambda:rt.snapshot()['guard_reset_light']is not None)
    rt.clock.t+=.014
    with rt._cv:rt._cv.notify_all()
    time.sleep(.006)
    assert rt.snapshot()['guard_reset_light'] is not None and not light_presses(rt)
    observe(rt,11,.733334,advance=.007333)
    until(lambda:bool(light_presses(rt)))
    assert events(rt,'guard_reset_light_fired')[-1]['latest_proof']['sequence']==11


def test_execution_only_newer_read_with_same_policy_sequence_updates_proof(runtime):
    rt=runtime;start(rt)
    observe(rt,10,.72,advance=.04)
    until(lambda:bool(light_presses(rt)))
    fired=events(rt,'guard_reset_light_fired')[-1]
    assert fired['latest_proof']['sequence']==10
    assert fired['latest_proof']['sampled_at']>fired['source']['sampled_at']


def test_fresh_guard_cannot_extend_selected_input_past_dispatch_deadline(runtime):
    rt=runtime;start(rt)
    observe(rt,11,0.,'guard',advance=.051)
    until(lambda:rt.snapshot()['guard_reset_light'] is None)
    assert not light_presses(rt)


def test_execution_observer_does_not_consume_policy_result_queue(runtime):
    rt=runtime;start(rt)
    with rt._state_lock:
        before=list(rt._guard_reset_execution.results)
        assert before
        assert rt.observe_guard_reset_source({},control_available=True,consume_result=False) is None
        assert list(rt._guard_reset_execution.results)==before


def test_attack_before_guard_key_is_retained_when_next_policy_read_is_already_guard(runtime):
    rt=runtime
    rt.submit(ActionRequest('run',direction=1,sprint=1,tactic=0))
    until(lambda:set(rt.snapshot()['held'])=={'w','space'})
    observe(rt,10,.7)
    source_started=rt.clock()-.7
    assert rt._guard_reset_execution.last_light['kind']=='light1_before_guard'
    rt.submit(ActionRequest('guard-original',direction=1,tactic=10))
    until(lambda:rt.snapshot()['held_tactics'].get('guard')=='guard-original')
    observe(rt,11,0.,'guard',advance=1/30)
    selected=ActionRequest('selected-after-guard',direction=1,tactic=2,
        guard_reset_light_source=dict(version=VERSION,actor_id=1,guard_request_id='guard-original',
            sequence=11,sampled_at=rt.clock(),source_animation_id=27032000,source_started_at=source_started))
    rt.submit(selected)
    until(lambda:bool(light_presses(rt)))
    assert events(rt,'guard_reset_light_fired')[-1]['guard_observed']
