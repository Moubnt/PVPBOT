"""Temporal, HP coverage and evidence-classification tests; no game/model I/O."""
from copy import deepcopy
import math

import pytest

from pvpbot2.reactive_roll_metric import (
    MetricConfig, _geometry, build_operational_evidence, classify_evidence,
    collect_candidates, extract_attack_existence, group_observed_attack_chains,
    merge_one_input_chain, onset_interval, strict_order, animation_coverage,
)


def evidence():
    return {'family':'R1','onset_known':True,'attack_interval':[1.,1.05],
        'target_complete':True,'outcome_complete':True,'damage':0.,
        'rolls':[{'interval':[1.15,1.2],'pre_roll_threat':{'valid':True,'distance_m':1.2,'facing_cosine':.9},
                  'request_after_observation':True,'request_binding_unique':True,'cache_excluded':True,'iframe_overlap':True}]}


def test_strict_interval_order_not_point_nearest_matching():
    assert strict_order((0,.1),(.2,.3))
    for a,b in [((.2,.3),(0,.1)),((0,.2),(.1,.3)),((0,.1),(.1,.2)),((0,float('nan')),(.2,.3)),(None,(1,2)),((1,),(.2,.3))]:
        assert not strict_order(a,b)


def test_enemy_first_and_old_recovery_does_not_negate_new_protection():
    e=evidence();e['old_roll_recovery_at_enemy_onset']=True
    assert classify_evidence(e)['bucket']=='confirmed_reactive_iframe'
    e['preemptive_iframe_protection']=True
    assert classify_evidence(e)['bucket']=='unknown_mixed_protection'
    e['rolls']=[]
    assert classify_evidence(e)['bucket']=='preemptive_roll'


@pytest.mark.parametrize('interval',[(1.02,1.07),(.8,.9)])
def test_overlapping_or_earlier_roll_never_reactive(interval):
    e=evidence();e['rolls'][0]['interval']=interval
    assert classify_evidence(e)['bucket']=='unknown_order'


def test_same_sample_protective_roll_and_attack_remain_unknown_order():
    e=evidence();e['rolls']=[];e['overlapping_onset_protection']=True
    assert classify_evidence(e)['bucket']=='unknown_order'


@pytest.mark.parametrize('field',['request_after_observation','cache_excluded'])
def test_later_request_cannot_relabel_unknown_older_buffer(field):
    e=evidence();e['rolls'][0][field]=False
    assert classify_evidence(e)['bucket']=='unknown_cached_input'


def test_multiple_all_after_observation_origins_do_not_require_unique_owner():
    e=evidence();e['rolls'][0]['request_binding_unique']=False
    assert classify_evidence(e)['confirmed_reactive']


def test_delayed_damage_and_multiple_threats_do_not_create_no_damage_success():
    e=evidence();e['damage']=100
    assert classify_evidence(e)['bucket']=='injured'
    e['other_attack_in_outcome']=True
    assert classify_evidence(e)['bucket']=='unknown_multiple_threat_damage'
    e['damage']=0
    assert classify_evidence(e)['confirmed_reactive']
    e['outcome_complete']=False
    assert classify_evidence(e)['bucket']=='unknown_coverage'


def test_displacement_uses_near_pre_roll_threat_not_post_roll_nearness():
    e=evidence();roll=e['rolls'][0];roll['iframe_overlap']=False;roll['displacement_proxy']=True
    roll['post_roll_distance_m']=2.5
    assert classify_evidence(e)['bucket']=='confirmed_reactive_displacement'
    roll['pre_roll_threat']['distance_m']=2.4;e['distance_whiff_proxy']=True
    assert classify_evidence(e)['bucket']=='distance_whiff_proxy'


def test_only_same_input_whiff_to_backstab_chain_merges():
    events=[{'current':{'id':aid}} for aid in (27031719,27031710)]
    assert len(merge_one_input_chain(events))==1
    assert merge_one_input_chain(events)[0]['merged_whiff_backstab']
    assert len(merge_one_input_chain(events[::-1]))==2
    assert len(merge_one_input_chain([{'current':{'id':27032000}},{'current':{'id':27032010}}]))==2


@pytest.mark.parametrize('value',[math.nan,math.inf,-math.inf,True])
def test_invalid_proxy_configuration_rejected(value):
    with pytest.raises(ValueError):MetricConfig(threat_distance_m=value)


def fixture(old=False,new=True,roll_at=10.25):
    rows=[]
    for i in range(45):
        at=round(10+i*.05,6)
        enemy_id=27032000 if 10.1<=at<=10.6 else 10000000
        def slot(idx,aid,phase):
            return {'valid':True,'local_id':idx+1,'read_started':at-.001,'sample_ended':at-(.0002 if idx==0 else .0001),
                'animation_internal_id':aid,'animation_a':aid,'animation_b':aid,
                'animation_clock_observed':True,'animation_elapsed_seconds':phase,'animation_duration_seconds':3.,
                'position_x':idx,'position_z':0,'facing_x':-1.,'facing_z':0.,
                'roll_iframe_effect_present':False,'dodging_action_flag':False}
        rows.append({'read_ended':at,'sequence':i,'slots':[slot(0,27110 if at>=roll_at else 10000000,max(0,at-roll_at)),slot(1,enemy_id,max(0,at-10.1))]})
    edges=[];inputs=[]
    for i,(a,b) in enumerate(zip(rows,rows[1:])):
        rolling=(old and i==0) or (new and i==3)
        action={'action_id':f'a{i}','from_sample_id':f's{i}','sampled_at':a['read_ended']+.001,'sampled_action':[0,0,int(rolling)]}
        edges.append({'transition_id':f't{i}','before':{'episode_id':'ep','sampled_at':a['read_ended'],'valid':True},
              'after':{'episode_id':'ep','sampled_at':b['read_ended'],'valid':True},'action':action,'trainable':True,'hp_events':[]})
        if rolling:
            inputs.extend({'event':'key_event','request_id':f'a{i}','key':'space','operation':op,'monotonic':a['read_ended']+dt}
                          for op,dt in (('press',.01),('release',.04)))
    attack={'id':27032000,'at':10.1,'sequence':2}
    trial={'episode':{'episode_id':'ep','started_at':10.},'observed':{'enemy_attack_onsets':[attack],'roll_onsets':[{'id':27110,'at':roll_at,'sequence':int(round((roll_at-10)/.05))}]}}
    describe=lambda aid: {'iframes':[{'start_seconds':0.,'end_seconds':.43,'optional':False}]} if aid==27110 else {'attack_windows':[{'start_seconds':.2,'end_seconds':.3}]}
    return trial,rows,edges,inputs,describe


def test_raw_fixture_forward_requests_history_and_cache_exclusion():
    args=fixture();item=collect_candidates(*args)[0]
    ev=build_operational_evidence(item,args[0],args[1],args[3],args[4],clean_reset_baseline=True)
    assert classify_evidence(ev)['confirmed_reactive']
    assert item['temporal_full_outcome_no_damage_candidate']
    args=fixture(old=True);item=collect_candidates(*args)[0]
    ev=build_operational_evidence(item,args[0],args[1],args[3],args[4],clean_reset_baseline=True)
    assert item['temporal_full_outcome_no_damage_candidate']
    assert classify_evidence(ev)['bucket']=='unknown_cached_input'
    args=fixture(old=True,new=False);item=collect_candidates(*args)[0]
    assert item['after_order_and_physical_request_candidates']==0
    args=fixture(old=True,new=False,roll_at=10.05);item=collect_candidates(*args)[0]
    assert not item['following_actual_roll_candidates']


def test_real_HP_gap_or_later_injury_prevents_fixture_success():
    args=fixture();args[2][30]['trainable']=False
    item=collect_candidates(*args)[0]
    assert not item['outcome_followup']['complete']
    args=fixture();args[2][30]['hp_events']=[{'actor':'self','scope':'combat','kind':'damage','amount':100}]
    item=collect_candidates(*args)[0]
    assert item['hp_damage']==0 and item['outcome_followup']['damage']==100


def test_short_requested_followup_still_covers_complete_target_attack():
    args=fixture();args[2][7]['hp_events']=[{'actor':'self','scope':'combat','kind':'damage','amount':100}]
    item=collect_candidates(*args,outcome_seconds=.1)[0]
    assert item['outcome_followup']['window'][1]>=item['target_attack_complete']['at']
    assert item['outcome_followup']['damage']==100


def test_unknown_clock_preserves_attack_existence_without_fabricating_onset():
    _,rows,_,_,_=fixture()
    rows[1]['slots'][1]['animation_clock_observed']=False
    events,censored=extract_attack_existence(rows,1)
    assert len(events)==1 and not events[0]['strict_onset']
    assert censored[0]['extra_attack_lower_bound']==1
    rows[5]['slots'][1]['animation_clock_observed']=False
    events,censored=extract_attack_existence(rows,1)
    assert len(events)==1 and censored[-1]['extra_attack_lower_bound']==0


def test_geometry_unknown_and_nonfinite_are_not_valid_zero():
    _,rows,_,_,_=fixture();row=deepcopy(rows[0]);assert _geometry(row)['valid']
    row['slots'][1]['facing_x']=math.nan;assert not _geometry(row)['valid']
    row=deepcopy(rows[0]);row['slots'][0]['sample_ended']-=.2
    assert not _geometry(row)['valid']


def test_non_atomic_previous_read_cannot_supply_late_lower_bound():
    _,rows,_,_,_=fixture()
    rows[0]['slots'][1]['read_started']=9.99
    interval=onset_interval(rows[0],rows[1],1)
    assert interval[0]==9.99 and interval[1]==rows[1]['slots'][1]['sample_ended']
    assert not strict_order([9.98,9.995],interval)


def test_cross_press_critical_progression_keeps_ambiguous_chain_lower_bound():
    a={'id':27031719,'identity':1,'slot_sampled_at':1.,'sequence':1}
    b={'id':27031710,'identity':1,'slot_sampled_at':1.3,'sequence':2}
    stages=[{'current':a,'previous_reliable':{'id':0}}, {'current':b,'previous_reliable':a}]
    groups=group_observed_attack_chains(stages,[{'monotonic':.9},{'monotonic':1.15}])
    assert len(groups)==1 and groups[0]['chain_count_upper_bound']==2
    assert groups[0]['intervening_light_pulses']==[{'monotonic':1.15}]
    assert not groups[0]['same_input_binding_proven']
    stages[1]['previous_reliable']={'id':10000000,'identity':1}
    assert len(group_observed_attack_chains(stages,[]))==2


def test_old_after_attack_request_before_prior_roll_is_still_origin_audited():
    args=fixture();trial,rows,edges,inputs,describe=args
    trial['observed']['roll_onsets'].append({'id':27110,'at':10.45,'sequence':9})
    for row in rows:
        if row['read_ended']>=10.45:row['slots'][0]['animation_elapsed_seconds']=row['read_ended']-10.45
    edges[7]['action']['sampled_action'][2]=1
    inputs.extend({'event':'key_event','request_id':'a7','key':'space','operation':op,'monotonic':10.35+dt}
                  for op,dt in (('press',.01),('release',.04)))
    desc=lambda aid: describe(aid) if aid==27110 else {'attack_windows':[{'start_seconds':.3,'end_seconds':.45}]}
    item=collect_candidates(trial,rows,edges,inputs,desc)[0]
    ev=build_operational_evidence(item,trial,rows,inputs,desc,clean_reset_baseline=True)
    later=next(r for r in ev['rolls'] if r['roll_sequence']==9)
    assert {p['request_id'] for p in later['all_physical_pulses_since_reset_bout_baseline']}=={'a3','a7'}
    assert later['all_possible_input_origins_after_observation']
    assert later['cache_excluded']  # Both possible origins actually saw the enemy first.
    edges[3]['before']['sampled_at']=10.05  # Old pulse now has an unseen/pre-observation origin.
    item=collect_candidates(trial,rows,edges,inputs,desc)[0]
    ev=build_operational_evidence(item,trial,rows,inputs,desc,clean_reset_baseline=True)
    assert not next(r for r in ev['rolls'] if r['roll_sequence']==9)['cache_excluded']


def test_non_attack_clock_gap_still_blocks_identity_correspondence():
    _,rows,_,_,_=fixture()
    assert animation_coverage(rows,1)['complete_for_identity_correspondence']
    rows[40]['slots'][1]['animation_clock_observed']=False
    assert not animation_coverage(rows,1)['complete_for_identity_correspondence']
