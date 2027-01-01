"""Real next-window terminal HP and bounded negative cases; CPU/no devices."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import pytest

from pvpbot2.trajectory import (CombatFrame,DeathBoundaryConfig,DrainProof,RewardConfig,SampledAction,
    TrajectoryRecorder,TrajectoryError,PREVIOUS_WINDOW_FLOOR_REFILL_MECHANISM)
from tests.test_trajectory import action

ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'runs/analysis/f_historical_gpu_002_terminal_front_edge_001'


def fixture():
    rows=json.loads((RAW/'raw_control_13016_13024.json').read_text(encoding='utf-8'))
    old=json.loads((RAW/'raw_last_transitions.json').read_text(encoding='utf-8'))[-1]
    eid=old['before']['episode_id']
    selected=[deepcopy(r) for r in rows if 13018<=r['sequence']<=13021]
    return selected,old,eid


def frame(raw,eid):return CombatFrame.from_sample(raw,episode_id=eid,mode='combat')


def ledger(first,version,*,enabled=True,mechanism=PREVIOUS_WINDOW_FLOOR_REFILL_MECHANISM):
    r=TrajectoryRecorder(max_gap_s=.075,
        reward=RewardConfig(win_bonus=.5,loss_bonus=-.5,verified_mod_terminal_settlement=enabled,
                            mechanism_id=mechanism if enabled else None),
        death_boundary=DeathBoundaryConfig(mode='drain_original_lives',threat_coverage_id='fixture'))
    r.begin_episode(first,policy_version=version)
    return r


def start(rows,old,eid,**kwargs):
    first=frame(rows[0],eid);r=ledger(first,old['action']['policy_version'],**kwargs)
    t=r.record(SampledAction(**old['action']),frame(rows[1],eid))
    return r,t


def test_real_front_edge_keeps_first_reward_then_settles_next_actual_window_despite_idle():
    rows,old,eid=fixture();raw=deepcopy(rows)
    r,first=start(rows,old,eid)
    assert first.trainable and first.reward==0 and first.hp_events==()
    assert first.dead_latched==first.newly_dead==(False,True)
    assert first.terminal_hp_pending==(False,True) and not first.terminal_hp_incomplete
    assert r.draining and r.original_life_active==(True,True)
    assert first.effective_original_life_hp[1]==first.after.enemy_hp==232
    assert first.after.raw_full_hp[1]==1 and not first.terminated and not first.truncated
    assert first.action==SampledAction(**old['action'])
    snapshot=first.to_dict()
    next_frame=frame(rows[2],eid)
    assert next_frame.enemy_animation_clock['internal_id']==10000000
    second=r.record(action(first.after,maintenance=True,version=r.policy_version),next_frame)
    assert second.trainable and second.reward==pytest.approx(232/2375)
    assert [(e.kind,e.amount,e.scope,e.source) for e in second.hp_events]==[
        ('damage',231,'combat','hp_micro'),('damage',1,'combat','terminal_settlement'),
        ('healing',2374,'post_terminal','hp_micro')]
    assert all(e.interval_end>first.after.sampled_at for e in second.hp_events)
    assert second.dead_latched==(False,True) and second.newly_dead==(False,False)
    assert second.terminal_hp_pending==(False,False) and r.original_life_active==(True,False)
    assert second.effective_original_life_hp[1]==0 and second.after.enemy_hp==2375
    assert not second.terminated and second.outcome is None
    assert first.to_dict()==snapshot and rows==raw
    last=r.record(action(second.after,maintenance=True,version=r.policy_version),frame(rows[3],eid))
    assert last.trainable and last.reward==0 and not last.newly_dead[1]
    assert not any(e.source=='terminal_settlement' for e in last.hp_events)


@pytest.mark.parametrize('fault',['raw_hp_not_terminal','read_started_missing','read_precedes_micro',
    'old_death_clock','clock_speed','boolean_speed','public_only','first_micro_incomplete'])
def test_pending_entry_requires_fresh_independent_terminal_measurement(fault):
    rows,old,eid=fixture();s=rows[1]['slots'][1]
    if fault=='raw_hp_not_terminal':s['hp']=2
    elif fault=='read_started_missing':s.pop('read_started');s.pop('sample_started')
    elif fault=='read_precedes_micro':s['read_started']=rows[1]['hp_micro']['end']['enemy']['at']-.001
    elif fault=='old_death_clock':
        rows[0]['slots'][1]['animation_internal_id']=60502
    elif fault=='clock_speed':s['animation_speed']=2.
    elif fault=='boolean_speed':s['animation_speed']=True
    elif fault=='public_only':s.update(animation_a=60502,animation_internal_id=10000000)
    else:rows[1]['hp_micro']['complete']=False
    if fault=='old_death_clock':
        with pytest.raises(TrajectoryError):start(rows,old,eid)
    else:
        r,t=start(rows,old,eid)
        assert not any(t.terminal_hp_pending)
        assert not t.trainable


@pytest.mark.parametrize('fault',['missing_edge','late_interval','identity_changed','stream_changed',
    'micro_gap','micro_incomplete','control_gap','wrong_episode','disabled_profile','wrong_profile',
    'partial_heal','continued_action'])
def test_next_window_failure_never_backdates_or_replays_initial_transition(fault):
    rows,old,eid=fixture();kwargs={}
    if fault=='disabled_profile':kwargs['enabled']=False
    if fault=='wrong_profile':kwargs['mechanism']='other'
    r,first=start(rows,old,eid,**kwargs);saved=first.to_dict();row=rows[2];m=row['hp_micro']
    if fault=='missing_edge':m['events']=[];m['end']['enemy']['hp']=232
    elif fault=='late_interval':
        m['events'][0]['previous_sample_at']=first.after.sampled_at+.0001
    elif fault=='identity_changed':row['slots'][1]['local_id']+=1
    elif fault=='stream_changed':m['stream_id']='other'
    elif fault=='micro_gap':m['max_gap_s']=.021
    elif fault=='micro_incomplete':m['complete']=False
    elif fault=='control_gap':row['external_gap']=True
    elif fault=='partial_heal':m['events'][1]['new']=100;m['end']['enemy']['hp']=100
    nf=frame(row,eid if fault!='wrong_episode' else eid+'other')
    a=action(first.after,maintenance=fault!='continued_action',version=r.policy_version)
    bad=r.record(a,nf)
    assert not bad.trainable and bad.reward is None and bad.boundary_kind=='external_interrupt'
    assert first.to_dict()==saved and not any(e.source=='terminal_settlement' for e in bad.hp_events)


def test_premature_final_proof_cannot_award_bonus_while_HP_pending():
    rows,old,eid=fixture();r=ledger(frame(rows[0],eid),old['action']['policy_version']);f=frame(rows[1],eid)
    proof=DrainProof('premature',eid,f.sampled_at,{'learner':'quiet1','partner':'quiet2'},
        {'enemy':'death_complete'},'fixture','clear',sample_id=f.sample_id)
    result=r.record(SampledAction(**old['action']),f,drain_proof=proof)
    assert not result.trainable and result.reward is None and not result.terminated
    assert result.interruption_reason=='drain_proof_before_terminal_HP_settlement'


@pytest.mark.parametrize('raw_hp',[0,1])
def test_next_actual_zero_does_not_add_a_second_last_point_without_profile(raw_hp):
    rows,old,eid=fixture();rows[1]['slots'][1]['hp']=raw_hp
    r,first=start(rows,old,eid,enabled=False)
    m=rows[2]['hp_micro'];m['events'][0]['new']=0;m['events'][1]['old']=0
    second=r.record(action(first.after,maintenance=True,version=r.policy_version),frame(rows[2],eid))
    assert second.trainable and second.reward==pytest.approx(232/2375)
    assert not any(e.source=='terminal_settlement' for e in second.hp_events)
    assert second.hp_events[0].amount==232 and second.hp_events[1].scope=='post_terminal'


def test_raw_zero_cannot_be_settled_from_a_later_floor_one():
    rows,old,eid=fixture();rows[1]['slots'][1]['hp']=0
    r,first=start(rows,old,eid)
    assert first.trainable and first.terminal_hp_pending==(False,True)
    second=r.record(action(first.after,maintenance=True,version=r.policy_version),frame(rows[2],eid))
    assert not second.trainable and second.reward is None
    assert second.interruption_reason=='terminal_hp_pending_contradictory_first_terminal_HP'


def test_intermediate_HP_above_already_observed_floor_cannot_be_original_life_chain():
    rows,old,eid=fixture();r,first=start(rows,old,eid);m=rows[2]['hp_micro']
    middle=deepcopy(m['events'][0]);m['events'][0]['new']=100
    middle.update(old=100,at=middle['at']+.001,previous_sample_at=middle['at'],
                  event_seq=260289,sample_sequence=middle['sample_sequence']+1)
    m['events'].insert(1,middle)
    second=r.record(action(first.after,maintenance=True,version=r.policy_version),frame(rows[2],eid))
    assert not second.trainable and second.reward is None
    assert second.interruption_reason=='terminal_hp_pending_contradictory_first_terminal_HP'


def test_floor_one_without_refill_can_settle_but_does_not_end_round():
    rows,old,eid=fixture();r,first=start(rows,old,eid)
    m=rows[2]['hp_micro'];m['events']=m['events'][:1];m['end']['enemy']['hp']=1
    second=r.record(action(first.after,maintenance=True,version=r.policy_version),frame(rows[2],eid))
    assert second.trainable and second.reward==pytest.approx(232/2375)
    assert not second.terminated and not any(second.terminal_hp_pending)


def add_current_event(row,actor,old,new,at,event_seq):
    m=row['hp_micro'];slot=row['slots'][('self','enemy').index(actor)]
    m['events'].append(dict(actor=actor,old=old,new=new,at=at,previous_sample_at=at-.001,
        max_hp=slot['max_hp'],identity=slot['local_id'],sample_sequence=130149,event_seq=event_seq,
        kind='damage' if old>new else 'healing',reliable_interval=True))
    m['events'].sort(key=lambda e:e['at']);m['end'][actor]['hp']=new


def test_new_life_hit_after_refill_is_excluded_while_other_actor_trade_counts():
    rows,old,eid=fixture();r,first=start(rows,old,eid);row=rows[2]
    add_current_event(row,'self',608,600,first.after.sampled_at+.01,260290)
    add_current_event(row,'enemy',2375,2300,row['hp_micro']['events'][-1]['at']+.002,260301)
    second=r.record(action(first.after,maintenance=True,version=r.policy_version),frame(row,eid))
    assert second.trainable and second.reward==pytest.approx(232/2375-8/2470)
    assert [(e.amount,e.scope) for e in second.hp_events if e.actor=='enemy' and e.kind=='damage']==[
        (231,'combat'),(1,'combat'),(75,'post_terminal')]


def test_other_actor_simultaneous_zero_counts_once_without_early_outcome():
    rows,old,eid=fixture();r,first=start(rows,old,eid);row=rows[2]
    add_current_event(row,'self',608,0,first.after.sampled_at+.01,260290)
    second=r.record(action(first.after,maintenance=True,version=r.policy_version),frame(row,eid))
    assert second.trainable and second.reward==pytest.approx(232/2375-608/2470)
    assert second.dead_latched==(True,True) and second.newly_dead==(True,False)
    assert not second.terminated and second.outcome is None
