"""Non-live tests for the optional V2227 revision."""
from types import SimpleNamespace
import pytest
from pvpbot2.profile2227r1 import (unsafe,review,correction,LIGHT,ROLL_L,SKILL_DRAW,
                                   ProfileGuard,GuardResetOption,attach,STILL)
from pvpbot2.space_table import Scene,IDLE,RUN_H
from pvpbot2.guard_reset_option import INTENT_VERSION


def row():
    common=dict(max_hp=2612,max_stamina=155,hp=2000,valid=True,animation_clock_observed=True,
        animation_speed=1.,sample_ended=4.,position_y=0.,position_z=0.,current_poise=95.)
    us=dict(common,position_x=1.15,locked=True,lock_target_observed=True,lock_target_handle=2,
            roll_iframe_effect_observed=True,roll_iframe_effect_present=False,animation_internal_id=ROLL_L,
            animation_elapsed_seconds=18/30.)
    them=dict(common,position_x=0.,facing_x=1.,facing_z=0.,local_id=2,
              animation_internal_id=LIGHT,animation_elapsed_seconds=0.)
    return dict(read_ended=4.002,external_gap=False,slots=[us,them],sequence=872)


@pytest.mark.parametrize('i,key,val',[
    (0,'current_poise',200),(0,'max_stamina',135),(0,'animation_internal_id',LIGHT),
    (0,'position_x',4.),(0,'position_y',.14),(0,'roll_iframe_effect_present',True),
    (0,'endure_effect_present',True),(0,'locked',False),(0,'lock_target_handle',7),
    (1,'animation_internal_id',LIGHT+10),(1,'animation_internal_id',5000),
    (1,'facing_x',-1.),(1,'animation_clock_observed',False),(1,'sample_ended',3.95),
    (1,'valid',False),(1,'animation_speed',.0),(1,'hp',0),(1,'animation_elapsed_seconds',.55)])
def test_brake_scope(i,key,val):
    r=row()
    assert unsafe(r)
    r['slots'][i][key]=val
    assert not unsafe(r)


@pytest.mark.parametrize('version,due,expected',[(2223,True,False),(2226,True,False),
                                         (2227,True,True),(2227,False,False)])
def test_no_release_of_keys_or_rewrite(version,due,expected):
    events=[]
    def emit(e,**k):events.append((e,k))
    b=SimpleNamespace(policy_version=version,emit=emit)
    m=b.full_tactic_manager=SimpleNamespace(backend=b)
    m.guard_reset_option=GuardResetOption(m,version=INTENT_VERSION)
    attach(b)
    a=m.guard_reset_option
    assert type(a) is ProfileGuard
    a.active=dict(guard_dispatched=not due)
    a.prefix_due=lambda:due
    assert review(m,row())==expected
    assert bool(events)==expected and bool(a.active)!=expected


def test_walking_stop_does_not_carry_sprint_speed():
    for d in (5.988,6.022):
        s=Scene(d,10020110,LIGHT,1.,0.,our_speed=.13)
        assert correction(s)==(False,True)
    assert correction(Scene(4.04,IDLE,10026020,2.,2.))==(False,True)
    assert correction(Scene(STILL-.01,IDLE,10026020,2.,2.))==(False,False)
    assert correction(Scene(4.46,10020113,27111,4.,21.,enemy_speed=-.08))==(False,False)


def test_skill_draw_and_actual_lunge():
    assert correction(Scene(5.21,10020110,SKILL_DRAW,4.,4.,our_speed=.134,enemy_speed=.036))==(True,True)
    assert correction(Scene(6.83,10020111,RUN_H,.1,6.5,our_speed=-.052,enemy_speed=.013))==(False,False)
    assert correction(Scene(2.,IDLE,LIGHT,1.,0.,committed=True))==(False,False)

@pytest.mark.parametrize('d,phase,cos,block',[(3.906,15.5,.957,True),(4.052,14.57,.995,True),
        (3.,15.5,.96,False),(3.91,20.,1.,False),(4.1,14.5,.75,False)])
def test_projected_backroll_on_reset(d,phase,cos,block):
    from pvpbot2.profile2227r2 import escaping
    r=row()
    a,b=r['slots']
    a.update(animation_internal_id=RUN_H,animation_elapsed_seconds=32.5/30.,position_x=d)
    b.update(animation_internal_id=27111,animation_elapsed_seconds=phase/30.,facing_x=cos)
    assert escaping(r)==block
    b.update(animation_internal_id=27110)
    assert not escaping(r)
    b.update(animation_internal_id=27111,animation_clock_observed=False)
    assert not escaping(r)
