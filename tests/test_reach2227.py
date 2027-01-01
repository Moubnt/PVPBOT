"""Decision-only regression probes for the V2227 mirror range branch."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from pvpbot2.reach2227 import observation_advice,reach_advice,SKILL_BUDGET
from pvpbot2.space_table import Scene,LIGHT,ROLL_L,RUN,RUN_H,IDLE


def gate(d, us=IDLE, enemy=IDLE, f=0., g=0., **fields):
    return reach_advice(Scene(d,us,enemy,f,g,**fields))


@pytest.mark.parametrize('enemy',[0,IDLE,5400,27111,27033071,LIGHT,ROLL_L,884040000])
@pytest.mark.parametrize('us',[IDLE,RUN,5104,LIGHT,ROLL_L,27110,27111,884040001])
def test_far_target_has_no_state_exemption(us,enemy):
    assert all(gate(14.,us,enemy,19.,11.).block)


def test_no_change_if_in_range():
    for i in range(0,60,10):
        x=gate(1.2,LIGHT+i,IDLE,18.,0.)
        assert not any(x.block+x.risk)


@pytest.mark.parametrize('branch,move,dist',[(0,IDLE,5.),(1,RUN,7.1),(2,RUN,7.),(0,27111,4.6)])
def test_only_real_incoming_speed_can_bridge_a_shortfall(branch,move,dist):
    s=Scene(dist,move,IDLE,20.,0.)
    for speed in (0.,.006,.02):
        assert reach_advice(replace(s,enemy_speed=speed)).block[branch]
    approaching=replace(s,enemy_speed=.11)
    d=reach_advice(approaching,opening_mpf=-.11)
    assert not d.block[branch] and d.risk[branch]
    assert reach_advice(approaching,opening_mpf=0.).block[branch]
    assert reach_advice(replace(approaching,distance=10.)).block[branch]
    near=reach_advice(replace(approaching,distance=2.8))
    assert not near.risk[branch] and not near.block[branch]


def test_roll_light_checks_remaining_signed_roll_travel():
    # Round four #2335: forward roll pointed away at the cancel gate.
    r=Scene(4.018,27110,RUN_H,20.,30.5,-.991,.976,-.049,.016,.01,0.)
    assert reach_advice(r).block[:2]==(True,True)
    assert not gate(3.48,27110,RUN_H,20.,30.5,our_speed=-.05).block[0]
    assert not gate(5.,27110,IDLE,4.,0.,our_speed=.18).block[0]
    assert gate(5.,27110,IDLE,4.,0.,our_speed=-.18).block[0]
    assert gate(4.2,27112,IDLE,4.,0.,our_side=.18).block[0]


def test_combo_after_knockdown_and_guard_reset():
    # Round four #2931, #2952. Gate as the correct animation, not a raw button.
    assert gate(3.606,5104,5400,12.5,11.,enemy_speed=-.174).block[0]
    assert gate(4.256,LIGHT,5400,19.5,32.,enemy_speed=-.062).block[0]
    assert gate(4.256,LIGHT,5400,19.5,32.).block[0]
    s=Scene(4.256,LIGHT,IDLE,19.5,0.)
    assert not reach_advice(s,reset_light=True).block[0]
    assert not gate(4.007,ROLL_L,884040000,17.,10.).block[0]


def test_running_taps_use_radial_retreat_even_while_chasing():
    # Round two #2671. The gap shrinks because we are closing even faster.
    s=Scene(5.647,RUN,10020112,1.2,11.5,our_speed=.132,enemy_speed=-.076,enemy_side=.156)
    assert reach_advice(s,opening_mpf=-.06).block[2]
    straight=replace(s,enemy_side=0.,enemy_cos=1.,our_side=0.)
    assert reach_advice(straight)==reach_advice(s)
    assert not any(reach_advice(replace(s,distance=4.)).block[1:3])
    oblique=Scene(4.44,RUN,10022200,1.4,8.5,.548,-.548,.1125,-.02035,.02556,.15875)
    assert not any(reach_advice(oblique).block[1:3])


def test_unknown_skill_state_and_committed_lunge():
    assert gate(4.712,884040001,884040000,40.,.5,enemy_speed=-.06).block[0]
    assert gate(7.114,RUN,ROLL_L,9.3,20.5,our_speed=-.099,enemy_speed=.008).block[0]
    # Round five #4763: a launching enemy running heavy covers the gap.
    d=gate(6.531,RUN,RUN_H,.4,.5,our_cos=-.99,enemy_cos=.483,our_speed=-.147,enemy_speed=.219)
    assert not d.block[0] and not d.risk[0]
    assert gate(6.531,RUN,RUN_H,.4,31.).block[0]


def test_backroll_and_credible_catches():
    assert gate(5.6,RUN,27111,1.,3.,enemy_speed=-.15).block[2]
    assert not gate(1.8,RUN,27111,1.,3.,enemy_speed=-.15).block[2]
    assert not gate(1.2,LIGHT,27111,17.,7.,enemy_speed=-.17).block[0]
    assert not gate(4.462,10020113,27111,4.3,21.5,enemy_speed=-.089).block[0]
    assert gate(4.5,IDLE,27111,4.,8.,enemy_speed=-.18).block[0]


def test_fixed_skill_cap_and_bad_samples():
    assert gate(SKILL_BUDGET+.1,enemy_speed=.18).block[3]
    assert not gate(2.).block[3]
    assert not any(reach_advice(None).block)
    assert not any(gate(16.,committed=True).block)
    assert not any(gate(float('nan')).block)


def test_retreat_over_full_windup_not_just_nine_ticks():
    # Only these historical opening rates and visible movement are inputs.
    chain=Scene(2.942,LIGHT,10020110,17.,14.52,our_speed=.039,enemy_speed=-.116)
    fleeing=Scene(2.633,IDLE,RUN,2.,6.5,enemy_speed=-.164)
    walking=Scene(3.613,884040001,10020111,28.5,4.,enemy_speed=-.061)
    assert reach_advice(chain,opening_mpf=.084).block[0]
    assert reach_advice(fleeing,opening_mpf=.168).block[0]
    d=reach_advice(walking,opening_mpf=.031)
    assert d.risk[0] and not d.block[0]
    assert not reach_advice(replace(walking,distance=2.1),opening_mpf=.031).risk[0]
    assert not reach_advice(replace(fleeing,enemy=5001),opening_mpf=.168).block[0]


def test_fallback_on_missing_clock_and_guard():
    fields='sample_present self_valid enemy_valid position_valid control_available control_state_observed self_lock_observed self_locked maintenance_active facing_valid self_frame_phase_known enemy_frame_phase_known distance_over_20 height_over_5 age_fraction self_guard_reset_attack_ready held_guard self_guard_active'.split()
    width=len(fields)
    c={name:2*width+i for i,name in enumerate(fields)}
    x=[0.]*(3*width)+[3.,4.]
    for k in fields[:8]:x[c[k]]=1.
    x[c['distance_over_20']]=7./20
    x[c['held_guard']]=1.
    signals=SimpleNamespace(cols=c,tokens=(-2,-1),width=width,
                            clock=SimpleNamespace(ids=[None,None,None,27110,RUN_H],history_secs=1.))
    assert all(observation_advice(signals,x,None).block)
    x[c['distance_over_20']]=4.2/20
    assert not observation_advice(signals,x,(None,None,False)).block[0]
    x[c['self_locked']]=0.
    assert not any(observation_advice(signals,x,None).block)
