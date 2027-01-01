"""Regress the observed post-turn transient RUN -> Idle -> 26030 timeline."""
import time
import pytest
from tests.test_stop_light_execution264 import runtime, start, observe, events, light_presses, until
from pvpbot2.stop_light_execution import MAX_STOP_PREFIX_S, TRANSITION_LIGHT_CANCEL_S
from pvpbot2.input_runtime import ActionRequest


def phase(rt, body, elapsed, seq, advance):
    observe(rt, body, sequence=seq, advance=advance,
            defect=lambda r:r['slots'][0].update(animation_elapsed_seconds=elapsed))
    time.sleep(.004)  # let the real scheduler consume its fake-clock deadline


@pytest.mark.parametrize('stop_body', [10026020, 10026030])
def test_observed_transition_waits_for_cancel_window_and_presses_once(runtime, stop_body):
    rt=runtime;start(rt)
    phase(rt,10020210,.05,11,1/30)
    until(lambda:bool(events(rt,'stop_light_phase_deferred')))
    assert not light_presses(rt)
    phase(rt,10000000,0.,12,.01)
    assert not light_presses(rt)
    phase(rt,stop_body,.0167,13,.01)
    phase(rt,stop_body,.0667,14,.01)
    phase(rt,stop_body,.099,15,.01)
    assert not light_presses(rt)
    phase(rt,stop_body,.1167,16,.01)
    until(lambda:len(light_presses(rt))==1)
    assert rt.snapshot()['stop_light_commitment']['stage']=='fired'
    phase(rt,stop_body,.13,17,.01)
    assert rt.snapshot()['stop_light_commitment']['stage']=='fired'
    phase(rt,27032000,.0,18,.01)
    assert rt.snapshot()['stop_light_commitment'] is None
    assert events(rt,'stop_light_commitment_released')[-1]['status']=='confirmed'
    assert len(light_presses(rt))==1


@pytest.mark.parametrize('interruption',['hurt','F10','stuck'])
def test_deferred_stop_never_outlives_damage_stop_or_bound(runtime,interruption):
    rt=runtime;start(rt);phase(rt,10020210,.1,11,1/30)
    until(lambda:bool(events(rt,'stop_light_phase_deferred')))
    if interruption=='hurt':phase(rt,5000,0.,12,.01)
    elif interruption=='F10':rt.request_stop('F10')
    else:
        for i in range(30):
            phase(rt,10020210,.1,12+i,.01)
            if rt.snapshot()['stop_light_pending'] is None:break
        assert events(rt,'stop_light_cancelled')[-1]['reason']=='stop_transition_not_ready_before_bound'
    assert not light_presses(rt) and rt.snapshot()['stop_light_pending'] is None


@pytest.mark.parametrize('stop_body', [10026020, 10026030])
def test_transition_window_matches_bound_frame_catalog(stop_body):
    from pvpbot2.frame_data import FrameData
    f=FrameData.load()
    w=next(c for c in f.describe(stop_body)['cancels'] if c['kind']=='RightAttack')
    assert w['regular']['start_seconds']==TRANSITION_LIGHT_CANCEL_S


def test_actual271_intermediate22100_does_not_consume_selected_light(runtime):
    rt=runtime;start(rt)
    phase(rt,10022100,0.,11,.04)
    until(lambda:bool(events(rt,'stop_light_phase_deferred')))
    assert not light_presses(rt)
    phase(rt,10026030,.0667,12,.01)
    assert not light_presses(rt)
    phase(rt,10026030,.1167,13,.01)
    until(lambda:len(light_presses(rt))==1)
    phase(rt,27032000,0.,14,.04)
    assert events(rt,'stop_light_commitment_released')[-1]['status']=='confirmed'
    assert len(light_presses(rt))==1


def test_settled_standing_light_has_no_added_stop_wait(runtime):
    from tests.test_stop_light_execution264 import prepare
    rt=runtime;request=prepare(rt,body=10000000,held=('space',))
    rt.submit(request)
    until(lambda:len(light_presses(rt))==1)
    event=events(rt,'stop_light_fired')[-1]
    assert event['direct_idle'] and event['actual_light_at']==event['stop_at']
    assert rt.clock.t==1000. and event['sampled_action_unchanged']


def test_old_idle_revisited_during_stop_is_not_attack_ready(runtime):
    rt=runtime;start(rt)
    phase(rt,10020210,.01,11,1/30)
    phase(rt,10000000,.2,12,.015)
    assert not light_presses(rt)
    phase(rt,10026030,0.,13,.016)
    assert not light_presses(rt)
    for i in range(1,13):
        phase(rt,10026030,i*.01,13+i,.01)
    until(lambda:len(light_presses(rt))==1)
    assert events(rt,'stop_light_fired')[-1]['latest_proof']['body_animation_id']==10026030


def test_moving_source_can_fire_after_observed_continuous_idle(runtime):
    rt=runtime;start(rt)
    phase(rt,10000000,.2,11,1/30)
    assert not light_presses(rt)
    phase(rt,10000000,.2167,12,.0167)
    assert not light_presses(rt)
    phase(rt,10000000,.2334,13,.0167)
    until(lambda:len(light_presses(rt))==1)


def test_legal_roll_with_physical_neutral_heading_supersedes_fired_light(runtime):
    from tests.test_stop_light_execution264 import fire
    rt=runtime;start(rt);fire(rt)
    roll=ActionRequest('legal-defensive-roll',direction=6,sprint=0,tactic=1,sampled_log_prob=-1.5)
    rt.submit(roll)
    until(lambda:any(e['event']=='action_sampled' and e['request']['request_id']==roll.request_id for e in rt._audit))
    assert rt.snapshot()['stop_light_commitment'] is None
    assert events(rt,'stop_light_commitment_released')[-1]['reason']=='superseded_by_sampled_roll'
    sampled=events(rt,'action_sampled')[-1]['request']
    assert (sampled['direction'],sampled['sprint'],sampled['tactic'])==(6,0,1)
    assert sampled['sampled_log_prob']==-1.5 and len(light_presses(rt))==1
