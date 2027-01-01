from types import SimpleNamespace
import numpy as np
import pytest
from pvpbot2.guard_reset_option import GuardResetOption
from pvpbot2.guard_reset_execution import OPTION_VERSION, BLOCK_PHASES
from tests.test_full_tactics_manager import manager, frames, row
from tests.test_guard_reset_execution084 import runtime, until, events, light_presses
from pvpbot2.input_runtime import ActionRequest


def prepare(m, ident=27032000):
    m.guard_reset_option=GuardResetOption(m)
    r=row(ident, at=100.,phase=BLOCK_PHASES[ident]-.045)
    m.observe(r,control_available=True)
    m.gates['actions']['guard_hold']['allowed']=True
    return r


@pytest.mark.parametrize('ident',list(BLOCK_PHASES))
def test_finite_sources_only_open_earliest_cancel(manager,ident):
    r=prepare(manager,ident); option=manager.guard_reset_option
    assert option.entry()['allowed']
    r['slots'][0]['animation_elapsed_seconds']=BLOCK_PHASES[ident]-1/60
    assert not option.entry()['allowed']  # next decision would be too late
    r['slots'][0]['animation_elapsed_seconds']=BLOCK_PHASES[ident]+.001
    assert not option.entry()['allowed']
    r['slots'][0]['animation_internal_id']=27032020
    assert not option.entry()['allowed']  # third swing still mechanically unknown


def test_commitment_offers_Light_or_legal_Roll_then_only_pending_maintenance(manager):
    r=prepare(manager); option=manager.guard_reset_option
    sample=SimpleNamespace(action_id='g',sampled_action=(3,0,10),log_probability=-2.)
    option.begin(sample)
    r['input'].update(held=['w','space','guard'],held_tactics={'guard':'g'})
    mask=np.ones(27,bool);mask[13]=False
    m=option.mask(mask)
    assert np.flatnonzero(m).tolist()==[1,9,14]
    mask[13]=True
    assert np.flatnonzero(option.mask(mask)).tolist()==[1,9,13,14]
    option.selected(SimpleNamespace(action_id='l',sampled_action=(1,0,2)))
    assert np.flatnonzero(option.mask(mask)).tolist()==[1,9,12,13]
    option.selected(SimpleNamespace(action_id='r',sampled_action=(1,0,1)))
    assert option.active is None
    assert option.last_result['reason']=='policy_selected_legal_Roll'
    released=[]
    manager.backend.local=SimpleNamespace(runtime=SimpleNamespace(release_owned_guard=lambda *a,**kw:released.append((a,kw))))
    r['slots'][0]['animation_internal_id']=27110
    option.observe(r,True)
    assert released[0][0]==('g',) and option.roll_cleanup is None


def test_release_reset_Guard_never_changes_newer_Guard_owner(runtime):
    rt=runtime
    rt.submit(ActionRequest('g',direction=1,sprint=1,tactic=10))
    until(lambda:rt.snapshot()['held_tactics'].get('guard')=='g')
    assert not rt.release_owned_guard('old',request_id='cleanup')['released']
    assert 'guard' in rt.snapshot()['held']
    assert rt.release_owned_guard('g',request_id='cleanup')['released']
    assert set(rt.snapshot()['held'])=={'w','space'}


def test_measured_Block_constants_still_match_bound_frame_catalog(frames):
    for ident,block in BLOCK_PHASES.items():
        cancels=frames.describe(ident)['cancels']
        actual=min(c['regular']['start_seconds'] for c in cancels if c['kind']=='Block' and c.get('regular'))
        assert actual==pytest.approx(block)


def test_bounded_abort_releases_tactics_without_invented_animation(manager):
    r=prepare(manager); option=manager.guard_reset_option
    option.begin(SimpleNamespace(action_id='g',sampled_action=(0,0,10),log_probability=-1.))
    released=[]
    manager.backend.local=SimpleNamespace(runtime=SimpleNamespace(interrupt_tactics=lambda *a,**kw:released.append((a,kw))))
    r['read_ended']+=1.
    option.observe(r,True)
    assert option.active is None and len(released)==1
    assert option.last_result['status']=='aborted'


def test_origin_before_any_movement_keys_is_history_not_dispatch_permission(runtime):
    rt=runtime
    actual(rt,27032000,.70,1)
    assert rt._guard_reset_execution.latest['kind']=='invalid'
    assert rt._guard_reset_execution.last_light['kind']=='historical_attack_only'
    start=rt.clock()-.70
    rt.submit(ActionRequest('g',direction=1,sprint=1,tactic=10))
    until(lambda:rt.snapshot()['held_tactics'].get('guard')=='g')
    rt.clock.t+=.0333
    actual(rt,10020110,0.,2,companion=dict(animation_id=10019000,elapsed_seconds=0.,duration_seconds=1.))
    rt.submit(ActionRequest('l',direction=1,tactic=2,guard_reset_light_source=dict(
        version=OPTION_VERSION,actor_id=1,guard_request_id='g',sequence=2,sampled_at=rt.clock(),
        source_animation_id=27032000,source_started_at=start)))
    until(lambda:bool(light_presses(rt)))


def actual(rt,ident,phase,seq,*,companion=None):
    r=row(ident,at=rt.clock(),phase=phase,held=rt.snapshot()['held'],companion=companion)
    r['input']=rt.snapshot();r['sequence']=seq
    for i,s in enumerate(r['slots']):
        s.update(local_id=i+1,animation_speed=1.,hp=100,sample_ended=rt.clock(),read_errors={})
    rt.observe_guard_reset_source(r,control_available=True,consume_result=False)
    with rt._cv:rt._cv.notify_all()


@pytest.mark.parametrize('ident',[27032010,27032210,27032300])
@pytest.mark.parametrize('body',[10020210,10020111,10020112,10020113])
def test_finite_scheduler_targets_new_Light1_and_roll_requires_actual_Guard(runtime,ident,body):
    rt=runtime;block=BLOCK_PHASES[ident]
    rt.submit(ActionRequest('g',direction=1,sprint=1,tactic=10))
    until(lambda:rt.snapshot()['held_tactics'].get('guard')=='g')
    phase=block-.04;actual(rt,ident,phase,1)
    source=dict(version=OPTION_VERSION,actor_id=1,guard_request_id='g',sequence=1,
        sampled_at=rt.clock(),source_animation_id=ident,source_started_at=rt.clock()-phase)
    rt.submit(ActionRequest('l',direction=1,tactic=2,guard_reset_light_source=source))
    until(lambda:rt.snapshot()['guard_reset_light'] is not None)
    rt.clock.t+=.025;actual(rt,ident,phase+.025,2)
    if ident==27032300:
        assert not light_presses(rt)
    else:
        until(lambda:bool(light_presses(rt)))
    rt.clock.t+=.02
    actual(rt,body,.0,3,companion=dict(animation_id=10019000,elapsed_seconds=0.,duration_seconds=1.))
    until(lambda:bool(light_presses(rt)))
    rt.clock.t+=.015;actual(rt,27032000,0.,4)
    until(lambda:bool(events(rt,'guard_reset_light_completed')))
    done=events(rt,'guard_reset_light_completed')[-1]
    assert done['guard_observed'] and done['new_light']['clock']['animation_id']==27032000
    assert len(light_presses(rt))==1 and 'guard' not in rt.snapshot()['held']
