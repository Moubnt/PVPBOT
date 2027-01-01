"""Frozen retreat paper uses current observations, no devices or learner plans."""
from copy import deepcopy
import json

import pytest

from pvpbot2.random_mobile_opponent import (
    RandomMobileRetreatRollConfig,RandomMobileOpponent,RETREAT_VERSION,NONE,
)
from pvpbot2.frozen_opponents import FrozenOpponent,RANDOM_MOBILE_RETREAT_ROLL_STYLE,STYLES
from tests.test_random_mobile_opponent import slots,runtime
from tests.test_frozen_opponents import FakeFrames
from tests.test_game_worker_reactive import Harness


def subject(**options):
    config=dict(initial_tactic_delay_s=(.001,.001),tactic_interval_s=(.01,.01),
        move_interval_s=(.01,.01),run_interval_s=(.01,.01),run_probability=0.)
    config.update(options)
    result=RandomMobileOpponent(config=RandomMobileRetreatRollConfig(**config))
    result.reset(77,0.)
    return result


def observed(now,*,distance=1.2,own_x=0.,body=10020111):
    result=slots(now,distance=distance)
    result[0].update(position_x=own_x,stamina_raw=100,animation_internal_id=body)
    return result


def test_default_preferences_reuse_no_chase_motion_and_choose_retreat_Roll_majority():
    paper=subject()
    actions=[paper.act(observed(i*.01),i*.01,runtime()) for i in range(1,2001)]
    counts=paper.private_metadata()['planned_input_counts']
    assert counts['roll']>4*counts['light']>0
    assert counts['none']>0
    assert .74<sum(a[0] in (3,6,7) for a in actions)/len(actions)<.86
    assert all(a[0] in range(1,9) and a[1] in (0,1,2) and a[2] in (0,1,2) for a in actions)
    assert paper.version==RETREAT_VERSION
    assert paper.private_metadata()['config']['light_probability']==.12
    assert paper.private_metadata()['config']['roll_probability']==.73


def test_same_seed_near_and_far_or_injected_future_plans_produce_identical_actions():
    near,far=subject(),subject()
    for i in range(1,301):
        now=i*.01
        first=observed(now,distance=.8)
        second=observed(now,distance=80.)
        second[1].update(future_action='light',planned_attack_at=now+.05,learner_seed=98473)
        assert near.act(first,now,runtime())==far.act(second,now,runtime())
    assert near.private_metadata()['reorientation_audit']==[]


def test_stalled_observed_backward_ground_motion_gets_one_bounded_reorientation():
    paper=subject(light_probability=0.,roll_probability=0.)
    action=None
    for i in range(1,18):
        now=i*.05
        action=paper.act(observed(now),now,runtime(held=('s',)))
    evidence=paper.private_metadata()['reorientation_audit']
    assert len(evidence)==1 and action[0] in (1,2,4,5,8)
    record=evidence[0]
    assert record['own_displacement_m']==0. and record['actual_held']==['s']
    assert record['observed_at']-record['observed_since']>=.75
    direction=action[0]
    # Continue the bounded turn even once the new actual input is not S.
    assert paper.act(observed(.90),.90,runtime(held=('w',)))[0]==direction
    for i in range(19,31):
        now=i*.05
        paper.act(observed(now,own_x=.4),now,runtime(held=('w',)))
    assert paper._reorient_until is None and len(paper.private_metadata()['reorientation_audit'])==1
    assert paper.private_metadata()['reorientation_guarantees_escape'] is False


@pytest.mark.parametrize('body',(27032000,27110,5000,10000001,10300000,99999))
def test_attack_Roll_hurt_jump_crouch_and_unknown_bodies_never_become_stall_evidence(body):
    paper=subject(light_probability=0.,roll_probability=0.)
    for i in range(1,25):
        paper.act(observed(i*.05,body=body),i*.05,runtime(held=('s',)))
    assert paper.private_metadata()['reorientation_audit']==[]


def test_actual_motion_pending_keys_gap_and_unreliable_clock_prevent_false_stall():
    for condition in ('moving','pending','gap','clock'):
        paper=subject(light_probability=0.,roll_probability=0.)
        for i in range(1,25):
            now=i*(.10 if condition=='gap' else .05)
            row=observed(now,own_x=-i*.025 if condition=='moving' else 0.)
            if condition=='clock':row[0]['read_errors']={'animation_clock':'bad'}
            paper.act(row,now,runtime(held=('s',),pending={'space':'roll'} if condition=='pending' else {}))
        assert paper.private_metadata()['reorientation_audit']==[]


@pytest.mark.parametrize('stamina',(None,0,-3,float('nan'),float('inf'),False,'100'))
def test_Roll_requires_positive_reliable_signed_raw_stamina(stamina):
    paper=subject(roll_probability=1.,light_probability=0.)
    row=observed(.05);row[0]['stamina_raw']=stamina
    assert paper.act(row,.05,runtime())[2]==0
    assert paper.private_metadata()['roll_stamina_skips']==1


def test_positive_stamina_does_not_override_actual_pending_or_lost_lock():
    paper=subject(roll_probability=1.,light_probability=0.)
    assert paper.act(observed(.05),.05,runtime(pending={'space':'roll'}))[2]==0
    assert paper.act(observed(.10),.10,runtime())[2]==1
    row=observed(.15);row[0]['lock_target_handle']=999
    assert paper.act(row,.15,runtime())==NONE
    assert paper.act(observed(.2),.2,runtime(enabled=False))==NONE


def test_retreat_uses_existing_observed_Space_hold_and_release_lifecycle():
    paper=subject(run_probability=1.,minimum_sprint_hold_s=1.25,maximum_sprint_hold_s=1.25)
    assert paper.act(observed(.05),.05,runtime())[1:]==(1,0)
    assert paper.act(observed(.1),.1,runtime(held=('s','space')))[1:]==(1,0)
    assert paper.act(observed(1.4),1.4,runtime(held=('s','space')))==(0,2,0)
    assert paper.act(observed(1.45),1.45,runtime())==NONE


def test_adapter_and_worker_use_existing_runtime_and_keep_plan_metadata_private():
    from scripts.game_worker import REACTIVE_STYLES
    assert set(STYLES)==REACTIVE_STYLES
    assert RANDOM_MOBILE_RETREAT_ROLL_STYLE in REACTIVE_STYLES
    opponent=FrozenOpponent(RANDOM_MOBILE_RETREAT_ROLL_STYLE,FakeFrames())
    opponent.reset(99,0.)
    assert opponent.private_metadata()['random_mobile_retreat_roll']['private_only']
    h=Harness()
    assert h.start(RANDOM_MOBILE_RETREAT_ROLL_STYLE,frozen_config={
        'initial_tactic_delay_s':[.01,.01],'tactic_interval_s':[.05,.05],
        'move_interval_s':[.05,.05],'light_probability':0.,'roll_probability':1.,'run_probability':0.,
        'direction_weights':[1,2,14,2,1,7,7,1]})
    for _ in range(53):h.tick(mutate=lambda row:row['slots'][0].update(stamina_raw=100))
    assert any(action.tactic==1 for action in h.runtime.actions)
    assert not h.runtime.script_actions
    audit=[row for row in h.private if row.get('event')=='random_mobile_retreat_roll_finished']
    assert len(audit)==1
    assert audit[0]['frozen_metadata']['random_mobile_retreat_roll']['tactic_distance_gated'] is False
    assert 'reorientation_audit' not in json.dumps(h.core.status([]))


@pytest.mark.parametrize('options',({'direction_weights':[1]*8},{'direction_weights':(0,)*8},
    {'stall_window_s':0.},{'stall_progress_m':1.},{'reorient_duration_s':2.}))
def test_invalid_frozen_retreat_parameters_fail_offline(options):
    with pytest.raises(ValueError):RandomMobileRetreatRollConfig(**options)
