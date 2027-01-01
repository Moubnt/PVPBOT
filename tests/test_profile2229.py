"""No game process, remote node or post-decision observations required."""
from dataclasses import replace
import pytest
from pvpbot2 import profile2229 as p
from pvpbot2.space_table import Scene, IDLE, RUN, RUN_H, RUN_L, ROLL_L, LIGHT

@pytest.mark.parametrize("move", [LIGHT,RUN_L,RUN_H,ROLL_L,LIGHT+10,p.DRAW])
def test_no_stationary_or_moving_phantom_reach(move):
    s=Scene(6.7,RUN,IDLE,3.,8.,our_speed=.21)
    assert p.margin(s,move,(0.,0.))<0
    assert p.margin(replace(s,distance=4.25,enemy=RUN,enemy_speed=-.19),move,(.19,0.))<0
    assert p.margin(replace(s,distance=1.4),move,(0.,0.))>0

def test_runaway_is_not_gap_velocity():
    s=Scene(4.256,RUN,RUN,8.,9.,our_speed=.202,enemy_speed=-.19,enemy_side=.042)
    assert s.our_speed+s.enemy_speed>0
    assert p.margin(s,RUN_H,(.19,0.))<0
    assert p.margin(replace(s,distance=1.26),RUN_H,(.19,0.))>0
    # A local heading difference alone must not change the distance veto.
    assert p.margin(s,RUN_H,(.19,0.))==p.margin(replace(s,our_cos=-1),RUN_H,(.19,0.))

def test_idle_edge_probe_and_account_for_exit_after_stun():
    assert p.margin(Scene(3.694,IDLE,IDLE,19.,3.),LIGHT,(0.,0.))<0
    assert p.margin(Scene(1.91,5001,ROLL_L,6.,14.5),LIGHT,(0.,0.))<0
    assert p.margin(Scene(1.35,5001,ROLL_L,6.,14.5),LIGHT,(0.,0.))>0
    assert p.margin(Scene(1.75,LIGHT,5304,19.,14.),LIGHT+10,(0.,0.))>0

def test_deferred_guard_prefix_rechecks_before_physical_commitment():
    a=dict(valid=True,locked=True,lock_target_handle=12,position_x=0.,position_z=0.)
    b=dict(valid=True,local_id=12,animation_internal_id=RUN_L,animation_elapsed_seconds=14/30.,
           position_x=1.58,position_z=0.)
    row=dict(slots=[a,b])
    assert p.guard_brake(row)=='reset_incoming'
    b['animation_internal_id']=IDLE
    assert not p.guard_brake(row)
    b['position_x']=3.7
    assert p.guard_brake(row)=='reset_too_far'
    b['local_id']=56
    assert p.guard_brake(row)=='reset_unverified_target'

def test_no_premature_hard_roll(monkeypatch):
    s=Scene(4.03,IDLE,LIGHT,4.,7.,enemy_cos=.738)
    monkeypatch.setattr(p,'_approach',lambda *args:(4.11,.58,6.))
    monkeypatch.setattr(p,'_consistent',lambda *args:True)
    assert p.turn_threat(s,None,None)
    assert not p.turn_threat(replace(s,distance=5.),None,None)
    assert not p.turn_threat(replace(s,enemy_cos=.51),None,None)
    monkeypatch.setattr(p,'_consistent',lambda *args:False)
    assert not p.turn_threat(s,None,None)

def test_diagonal_step_cannot_reset_escape():
    s=Scene(3.84,RUN,10020112,7.,2.3,our_speed=.051,enemy_speed=-.024,enemy_side=.086)
    assert p.margin(s,RUN_H,(.024,0.))<0.
    assert p.margin(replace(s,distance=1.3),RUN_H,(.024,0.))>0.

def test_tip_during_recovery(monkeypatch):
    s=Scene(4.231,LIGHT+10,LIGHT,24.5,7.5,enemy_cos=.581,enemy_side=.010)
    monkeypatch.setattr(p,'_approach',lambda *args:(4.253,.495,5.5))
    monkeypatch.setattr(p,'_consistent',lambda *args:True)
    assert p.turn_threat(s,None,None)
    assert not p.turn_threat(replace(s,enemy_cos=.50),None,None)

@pytest.mark.parametrize('actor,d,phase,radial,lateral',[
    (27112,.954,5.5,-.13,.14), (27113,1.474,7.5,-.11,.15),
    (27110,1.04,3.5,-.16,.01)])
def test_roll_endpoint_before_chain(actor,d,phase,radial,lateral):
    s=Scene(d,LIGHT,actor,17.,phase,enemy_cos=-.4 if actor==27110 else .8,
            enemy_speed=radial,enemy_side=lateral)
    assert p.margin(s,LIGHT+10,(-radial,0.))<0

def test_side_roll_outgoing_and_incoming_hit_cannot_borrow_future_advance():
    s=Scene(2.738,27113,LIGHT+20,19.,7.,our_speed=-.118,our_cos=.167,enemy_cos=.918)
    assert p.margin(s,ROLL_L,(0.,0.))<0
    assert p.margin(replace(s,distance=1.55),ROLL_L,(0.,0.))>0
    assert p.margin(replace(s,us=27111,our_cos=.99),ROLL_L,(0.,0.))>0

def test_fresh_thrust_rules_respect_release_and_light_two(monkeypatch):
    from collections import defaultdict
    import numpy as np
    c=defaultdict(int, facing_valid=1,enemy_frame_phase_known=1,held_skill=2)
    r=[0,1,0]
    a=np.zeros(20)
    s=Scene(3.90,IDLE,LIGHT,3.,5.5,enemy_cos=.28)
    p.first_contact(s,r,c,a,LIGHT)
    assert a[10]==a[11]==1
    a[:]=0
    p.first_contact(s,[0,1,1],c,a,LIGHT)
    assert not a.any()
    p.first_contact(replace(s,enemy=ROLL_L,enemy_f=0.,distance=1.6,enemy_cos=-.8),r,c,a,LIGHT)
    assert a[0]==1
    a[:]=0
    monkeypatch.setattr(p.prev.base.original,'lost_hp',lambda *args:False)
    p.first_contact(replace(s,enemy=LIGHT+10,distance=1.5,enemy_cos=1.),r,c,a,LIGHT)
    assert a[0]==0

def test_early_contact_catch_does_not_inherit_sprint():
    # First legal chain at phase 15 in the fifth human bout (sample 2197).
    s=Scene(1.197,LIGHT+10,27110,15.,2.5,enemy_cos=-.977,
            our_cos=.971,our_speed=-.11,enemy_speed=-.032,enemy_side=.091)
    assert p.margin(s,LIGHT+20,(.03,0.))>=0.

def test_spear_does_not_count_projectile_against_closing_pause():
    s=Scene(2.295,10026020,10020113,4.,7.2,enemy_speed=.004,enemy_side=.005)
    assert p.margin(s,p.DRAW,(0.,0.))<0.
    assert p.margin(replace(s,distance=1.5),p.DRAW,(0.,0.))>0.
    assert p.margin(replace(s,distance=2.18,enemy=10020112,enemy_speed=.037),
                    p.DRAW,(0.,0.))<0.
    assert p.margin(replace(s,distance=2.6,enemy_speed=.10),p.DRAW,(0.,.055))>0.

def test_contact_mask_uses_live_remaining_poise_only_for_fresh_r1s():
    import numpy as np
    a=dict(valid=True, locked=True, lock_target_observed=True, lock_target_handle=15,
           hp=2442,max_hp=2612,max_stamina=155,current_poise=24.8,animation_speed=1.,
           position_x=0.,position_z=0.,position_y=0.,animation_clock_observed=True,
           sample_ended=.99,animation_internal_id=27110,animation_elapsed_seconds=19/30.,
           roll_iframe_effect_observed=True,roll_iframe_effect_present=False,endure_effect_present=False)
    b=dict(a,position_x=2.5,local_id=15,animation_internal_id=LIGHT+10,animation_elapsed_seconds=6/30.)
    row=dict(read_ended=1.,slots=[a,b])
    class Manager:
        def mask(self,legacy):return legacy.copy()
    m=Manager()
    m.row=row
    mask=np.ones(28,dtype=bool)
    assert np.flatnonzero(p._combat_mask(m,mask)!=mask).tolist()==[14]
    mask[12]=False
    assert np.array_equal(p._combat_mask(m,mask),mask)
    for change in [dict(current_poise=70.4),dict(current_poise=None),
                   dict(current_poise=float('nan')),dict(roll_iframe_effect_present=True),
                   dict(sample_ended=.88),dict(locked=False),dict(endure_effect_present=True),
                   dict(animation_internal_id=LIGHT),dict(lock_target_handle=33)]:
        assert not p.unsafe_roll_exit(dict(row,slots=[dict(a,**change),b]))
    assert not p.unsafe_roll_exit(dict(row,external_gap=True))
    for change in [dict(animation_elapsed_seconds=14/30.),dict(position_x=4.),
                   dict(animation_internal_id=LIGHT),dict(animation_clock_observed=False)]:
        assert not p.unsafe_roll_exit(dict(row,slots=[a,dict(b,**change)]))

@pytest.mark.parametrize('distance,drift',[(2.453,-.046),(2.386,-.045)])
def test_real_early_followups(distance,drift):
    s=Scene(distance,ROLL_L,5001,17.5,6.5,our_speed=-.001,enemy_speed=drift)
    assert p.follow_thrust(s,LIGHT+10,False)
    assert p.margin(s,LIGHT+10,(.075,0))>0
    assert p.margin(replace(s,distance=2.531,our_f=19.,enemy_f=9.),LIGHT+10,(.03,0))<0
    assert not p.follow_thrust(s,LIGHT+10,True)
    assert not p.follow_thrust(replace(s,enemy_speed=-.13),LIGHT+10,False)
    assert p.margin(replace(s,distance=3.75),LIGHT+10,(.03,0))<0

def test_close_lock_keeps_turning_r1_only_for_a_settled_opponent():
    s=Scene(2.23,10026020,IDLE,3.,2.5,our_cos=.87)
    assert p.settled_turn(s,(.005,0.))
    assert p.margin(s,LIGHT,(.005,0.))>0
    assert not p.settled_turn(replace(s,enemy=RUN),(.005,0.))
    assert not p.settled_turn(s,(.08,0.))
    assert not p.settled_turn(replace(s,enemy_side=.09),(.005,0.))
    assert not p.settled_turn(replace(s,distance=3.9),(.005,0.))

def test_rolling_poke_facing_away_still_requires_a_legal_roll():
    import numpy as np
    from collections import defaultdict
    c=defaultdict(int, facing_valid=1,enemy_frame_phase_known=1)
    s=Scene(1.19,RUN_H,ROLL_L,33.,.5,enemy_cos=-.72,enemy_side=.03)
    a=np.zeros(20)
    p.first_contact(s,[0,1],c,a,LIGHT)
    assert a[10] and a[11]
    a[:]=0
    p.first_contact(replace(s,committed=True),[0,1],c,a,LIGHT)
    assert not a.any()

def test_side_roll_tail_travel_while_chasing_with_r1():
    s=Scene(2.049,p.DRAW+1,27113,29.02,5.5,enemy_speed=-.062,enemy_side=.077,
            our_cos=.725,enemy_cos=.926)
    assert p.margin(s,LIGHT,(.065,0.))<0
