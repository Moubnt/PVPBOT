"""The observing player may see a wind-up, not a later hit, turn or whiff."""
from dataclasses import replace

import pytest

from pvpbot2.defense2227 import DefenseAdvice, defense_advice, contract
from pvpbot2.interrupt_guard2226 import _TABLE
from pvpbot2.space_table import IDLE, LIGHT, ROLL_L, RUN, RUN_H, Scene


FREE = (False,)*4
CLEAR = DefenseAdvice(False,FREE,False)
CLOSE = Scene(1.1,IDLE,LIGHT,2.,8.)


def decide(s, *, prior=None, held=0, charged=False, height=0., **kw):
    lo,hi = _TABLE.a.get(s.enemy,_TABLE.a[LIGHT])['active']
    data = dict(self_max_stamina_over_250=155/250, self_max_hp_over_5000=2612/5000,
                self_hp_valid=1, self_locked=1, self_lock_observed=1,
                self_roll_iframe_effect_known=1, self_roll_iframe_effect_present=0,
                self_endure_effect_present=0, self_frame_hyperarmour_active=0,
                self_frame_superarmour_active=0, self_charge_active=0,
                held_guard=0, self_guard_active=0, pending_roll=0, pending_light=0,
                pending_heavy=0, enemy_frame_attacks_known=1, enemy_frame_phase_known=1,
                enemy_frame_attack0_present=1, enemy_frame_attack0_active=0,
                enemy_frame_attack1_present=0, enemy_frame_attack0_start_over_3=(lo-s.enemy_f)/90,
                enemy_frame_attack0_end_over_3=(hi-s.enemy_f)/90, held_space=held,
                self_stamina_raw_valid=1,self_stamina_raw_fraction=.8,
                animation_history_29_enemy_animation_internal_id_valid=1,
                animation_history_29_enemy_animation_internal_id_token=50,
                animation_history_30_enemy_animation_internal_id_token=50,
                animation_history_30_enemy_internal_restarted=0)
    data.update(kw)
    d,c,f = prior or (0.,0.,0.)
    past = dict(sample_present=int(prior is not None), enemy_valid=1, position_valid=1,
                facing_valid=1, self_locked=1, self_lock_observed=1,
                enemy_frame_phase_known=1, age_fraction=.022,
                distance_over_20=d/20., enemy_toward_self=c,
                enemy_frame_phase_s_over_3=f/90., last_action_age_over_3=0)
    names = list(past)+[k for k in data if k not in past]
    cols = {k:i+len(past) for i,k in enumerate(names)}
    obs = list(past.values())+[data.get(k,0.) for k in names]
    return defense_advice(s,height=height,charged=charged,observed=obs,cols=cols)


def test_contact_guard_protects_but_does_not_open_a_roll_mask():
    assert len(contract())==64
    assert decide(CLOSE)==DefenseAdvice(True,(True,)*4,True)
    assert decide(replace(CLOSE,distance=3.8))==CLEAR
    assert not decide(replace(CLOSE,enemy=RUN_H,distance=3.),charged=True).roll
    assert decide(replace(CLOSE,enemy=RUN_H,distance=3.),charged=False).roll
    assert not decide(replace(CLOSE,distance=2.8,our_speed=-.20)).roll


def test_head_on_sprint_would_not_pass_through_a_stationary_body():
    # Normal trial two. The guard-confirmation wait closed the *external*
    # rollout mask. Test the locomotion the guard would see after release.
    s = Scene(1.05,10020110,RUN_H,.5,7.5,1.,1.,.13,.28,.01,0.)
    assert decide(s).roll
    assert not decide(replace(s,enemy_cos=.75)).roll
    assert not decide(replace(s,our_side=.16)).roll
    assert not decide(replace(s,enemy_side=.18)).roll


@pytest.mark.parametrize('attack',[LIGHT+10,LIGHT+20,LIGHT+30,LIGHT+40])
def test_light_followups_can_require_dodging_without_proof_of_a_stagger(attack):
    assert decide(replace(CLOSE,enemy=attack))==DefenseAdvice(True,FREE,False)


def test_nonbreaking_cannot_block_even_a_neutral_stop():
    assert not decide(replace(CLOSE,enemy=LIGHT+10,us=RUN),prior=(1.3,1.,7.)).block_stop_light


def test_same_time_exchange_and_existing_skill_armour_are_not_vetoed():
    # Earliest candidate R1 frame is 13. A possible clash remains.
    assert not decide(replace(CLOSE,enemy_f=2.)).block[0]
    assert not decide(replace(CLOSE,enemy_f=3.)).block[3]
    assert decide(CLOSE,self_frame_hyperarmour_active=1)==CLEAR


def test_already_committed_versus_new_buffered_followup():
    s = replace(CLOSE,us=LIGHT+10,our_f=16.,enemy_f=10.5)
    assert decide(s).block==(True,False,False,False)
    assert not any(decide(replace(s,our_f=13.)).block)
    assert decide(s,pending_light=1)==CLEAR
    assert decide(replace(s,committed=True))==CLEAR


TURN = Scene(3.74144,RUN,LIGHT,.5,2.,.56867,-.13120,.09561,-.04246,.15881,0.,delay=2.)


def test_continue_three_first_attack_turning_during_our_sprint():
    # At sample 4448 there was no legal dodge yet. Reject only stopping
    # to swing. A turned-away body without any observed turn is insufficient.
    assert decide(TURN,prior=(3.7981,-.29467,1.),held=1)==DefenseAdvice(False,FREE,True)
    assert decide(TURN,prior=(3.7981,-.15,1.),held=1)==CLEAR
    assert decide(TURN,prior=(3.66,-.29467,1.),held=1)==CLEAR
    assert decide(TURN,held=1)==CLEAR


def test_continue_four_ready_brake_and_stationary_stop():
    # 5907. A fresh, incoming R1 started between history bins.
    brake=Scene(3.90473,10026030,LIGHT,4.5,1.5,1.,.72211,0.,.10906,.10443)
    assert decide(brake,held=1)==DefenseAdvice(False,FREE,True)
    assert decide(replace(brake,enemy_speed=.02),held=1)==CLEAR
    assert decide(replace(brake,enemy=LIGHT+10),held=1)==CLEAR
    # 6215. Stopping here risks interception but walking away remains viable.
    s=Scene(4.01641,RUN,LIGHT,1.396,6.,.61048,.59968,-.0095,.02909,.13890)
    assert decide(s,prior=(4.15810,.64974,4.))==DefenseAdvice(False,FREE,True)
    assert decide(replace(s,distance=4.9),prior=(5.,.64974,4.))==CLEAR


def test_no_blanket_veto_on_a_winning_stop_or_roll_catch():
    # 2644. At this later strike phase there was room to brake.
    s=Scene(4.09973,RUN,LIGHT,1.9,8.,.82,.899,.04,.03,.07,.03)
    assert decide(s,prior=(4.1765,.795,7.),held=1)==CLEAR
    assert decide(replace(CLOSE,us=27111,our_f=20.,distance=4.24,enemy_f=12.))==CLEAR
    assert decide(replace(CLOSE,enemy=27111))==CLEAR
    assert decide(replace(CLOSE,enemy=ROLL_L,enemy_f=8.))==CLEAR


@pytest.mark.parametrize('field',[
    dict(animation_history_29_enemy_animation_internal_id_valid=0),
    dict(animation_history_29_enemy_animation_internal_id_token=99),
    dict(animation_history_30_enemy_internal_restarted=1),
])
def test_restarts_are_not_turn_proof(field):
    assert decide(TURN,prior=(3.7981,-.29467,1.),held=1,**field)==CLEAR


@pytest.mark.parametrize('field',[
    dict(held_guard=1),dict(pending_roll=1),dict(self_locked=0),dict(self_charge_active=1),
    dict(self_roll_iframe_effect_present=1),dict(self_endure_effect_present=1),
    dict(self_stamina_raw_fraction=0),dict(self_stamina_raw_valid=0),dict(self_stamina_raw_fraction=-.04),
    dict(enemy_frame_attacks_known=0),dict(enemy_frame_attack0_active=1),dict(enemy_frame_attack1_present=1),
    dict(enemy_frame_attack0_start_over_3=.6),dict(self_max_stamina_over_250=.54),
    dict(height=.12),dict(held=float('nan')),
])
def test_no_new_rule_on_missing_or_inapplicable_evidence(field):
    assert decide(CLOSE,**field)==CLEAR
    assert defense_advice(None,height=0.,charged=False,observed=[],cols={})==CLEAR
