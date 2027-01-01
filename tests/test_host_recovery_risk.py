"""Synthetic evidence on one clock. No session recordings are required."""
from io import BytesIO
import json

import pytest

from scripts.desk import host_recovery_risk as hr


def test_pending_one_hp_requires_same_hit_actor_and_pending_observation():
    core = dict(actor='enemy', identity=11, max_hp=2887)
    prev = dict(core, source='hp_micro', interval_start=6.1, interval_end=6.11,
                amount=205, event_sequence=33)
    raw = dict(core, old=206, new=1, at=6.11, kind='damage', reliable_interval=True, event_seq=33)
    pending = dict(core, measurement='observed_death_pending_next_micro_detection',
                   episode_id='match', observed_at=6.105, unsettled_original_hp=206)
    proof = dict(measurement='verified_mod_effective_remaining_hp',
                 variant='pending_death_before_micro_terminal_edge',
                 logical_old=1, original_life_remaining=1, logical_new=0,
                 pending_evidence=pending, raw_terminal_event=raw)
    debit = dict(core, source='terminal_settlement', interval_start=6.11, interval_end=6.11,
                 amount=1, event_sequence=33, proof=proof)
    assert hr._pending_remainder(prev, debit, 'match')
    assert not hr._pending_remainder(prev, debit, 'another')
    for change in (dict(identity=8), dict(event_sequence=34), dict(amount=205),
                   dict(interval_end=6.12), dict(proof=dict(proof, raw_terminal_event={})),
                   dict(proof=dict(proof, pending_evidence=dict(pending, observed_at=6.2)))):
        assert not hr._pending_remainder(prev, dict(debit, **change), 'match')


def _fixture():
    ep = dict(episode_id='g',steps=6,terminal=True,truncated=False,policy_version='v',
              opponent_style='human335_v1',damage_taken=300,damage_dealt=0)
    frames = []
    for i,(animation,phase) in enumerate([(0,0),(27032000,.02),(27032000,.45),
                                           (27032000,.54),(27032000,.61),(5010,.01),(5010,.04)]):
        frames.append(dict(episode_id='g',sample_id=f'g:{100+i}',sampled_at=i*.03,
                           valid=True,external_gap=False,hp_micro=dict(complete=True),
                           self_identity=1,enemy_identity=2,self_max_hp=2000,enemy_max_hp=3000,
                           self_animation_clock=dict(internal_id=animation,elapsed_s=phase,observed=True),
                           enemy_animation_clock=dict(internal_id=27032000 if i>=2 else 0,
                                                      elapsed_s=.45,observed=True)))
    ts = [dict(before=f,after=frames[i+1],trainable=True,terminated=i==5,hp_events=[],
               action=dict(action_id=str(i),sampled_at=f['sampled_at']+.001,
                           from_sample_id=f['sample_id'],policy_version='v',sampled_action=[0,0,2],
                           actual_mask=[True]*28)) for i,f in enumerate(frames[:-1])]
    ts[4]['hp_events']=[dict(scope='combat',actor='self',kind='damage',amount=300,
                            event_sequence=2,interval_start=.122,interval_end=.129,identity=1,
                            source='hp_micro',max_hp=2000)]
    ts[5]['combat_preference_audit']=[dict(kind='light_whiff',decision_action_id='0',status='whiff')]
    confirm = {(.03,27032000):dict(action_id='0',source_at=0,submitted_at=.002,
                                   observed_at=.03,tactic=2)}
    return ep,ts,confirm


def _one(ep,ts,c):
    row,=hr._audit(ep,1,ts,c)
    return row


def test_landing_in_recovery_is_not_an_opponent_decision_after_the_whiff():
    row=_one(*_fixture())
    assert row['valid'] and row['kind']=='recovery_punish'
    assert row['first_sequence']==101 and row['decision_sequence']==100
    assert row['active_sequences']==[102,103] and row['taken_sequence']==104
    assert row['enemy_start_vs_active']=='during'
    assert row['net']==pytest.approx(-.15)


def test_no_decision_inferred_from_nearest_input():
    ep,ts,c=_fixture()
    assert _one(ep,ts,{})['decision_sequence'] is None
    ts[0]['action']['actual_mask'][14]=False
    row=_one(ep,ts,c)
    assert not row['valid'] and row['decision_sequence'] is None and row['net'] is None


def test_duplicate_confirmation_disqualifies_both(monkeypatch):
    record=dict(event='tactic_confirmed',status='confirmed',tactic_name='light',
                expected_match=True,action_id='0',onset_kind='same_id_phase_restart',
                observed_at=.03,result_clock=dict(animation_id=27032000))
    line=json.dumps(dict(event='tactic_confirmation',record=record)).encode()+b'\n'
    monkeypatch.setattr(hr.Path,'open',lambda *a:BytesIO(line*2))
    assert hr._records(hr.Path('events.jsonl'))=={}


def test_hurt_without_active_window_and_trade():
    ep,ts,c=_fixture()
    ts[5]['combat_preference_audit']=[]
    for i in (2,3,4):
        ts[i]['before']['self_animation_clock']['elapsed_s']=.05*i
    assert _one(ep,ts,c)['kind']=='startup_interrupted'
    ts[3]['before']['self_animation_clock']['elapsed_s']=.45
    ts[4]['before']['self_animation_clock']['elapsed_s']=.50
    ep['damage_dealt']=450
    ts[3]['hp_events']=[dict(ts[4]['hp_events'][0],actor='enemy',amount=450,identity=2,
                             max_hp=3000,interval_start=.092,interval_end=.099)]
    row=_one(ep,ts,c)
    assert row['kind']=='trade' and row['net']==pytest.approx(0)


def test_restart_and_damage_do_not_overlap():
    ep,ts,c=_fixture()
    ts[4]['before']['self_animation_clock']['elapsed_s']=.01
    first,second=hr._audit(ep,1,ts,c)
    assert first['kind']=='safe_whiff' and first['taken']==0
    assert second['taken']==300 and not second['valid']
    assert second['first_sequence']==104 and second['decision_sequence'] is None


def test_unobserved_or_disputed_damage_never_becomes_training_evidence():
    ep,ts,c=_fixture()
    ts[4]['before']['enemy_animation_clock']['elapsed_s']=.01
    assert not _one(ep,ts,c)['valid']
    ts[4]['before']['enemy_animation_clock']['elapsed_s']=.45
    ep['damage_taken']+=1
    assert not _one(ep,ts,c)['valid']
    ts[4]['hp_events']*=2
    with pytest.raises(ValueError,match='duplicate'):
        _one(ep,ts,c)


def test_verified_last_point_is_accounted_once_but_not_called_a_clean_hit():
    ep,ts,c=_fixture()
    raw=dict(actor='self',event_seq=2,identity=1,max_hp=2000,old=301,new=1,
             reliable_interval=True,at=.129)
    extra=dict(ts[4]['hp_events'][0],source='terminal_settlement',amount=1,
               interval_start=.129,interval_end=.130,proof=dict(variant='death_floor_one',
               measurement='verified_mod_effective_remaining_hp',raw_micro_event=raw))
    ts[4]['hp_events'].append(extra)
    ep['damage_taken']+=1
    row=_one(ep,ts,c)
    assert row['accounted'] and row['taken']==301 and not row['valid']
    raw['new']=2
    with pytest.raises(ValueError,match='duplicate'):
        _one(ep,ts,c)
    raw['new']=1
    ts[4]['hp_events'].append(extra)
    with pytest.raises(ValueError,match='duplicate'):
        _one(ep,ts,c)


def test_missing_observation_is_neither_a_restart_nor_a_safe_swing():
    ep,ts,c=_fixture()
    ts[3]['before']['self_animation_clock']['observed']=False
    assert not _one(ep,ts,c)['valid']
    ts[3]['before']['self_animation_clock']['observed']=True
    ts[4]['after']['hp_micro']['complete']=False
    assert not _one(ep,ts,c)['valid']


def _running_fixture(anim=27032200, missing=(8,19)):
    tactic = 2 if anim == 27032200 else 3
    ep = dict(episode_id='g',steps=25,terminal=True,truncated=False,policy_version=10,
              opponent_style='human335_v1',damage_taken=0,damage_dealt=331)
    frames = []
    for i in range(26):
        key = anim if 1 <= i <= 23 else 10020210
        clock = dict(animation_a=key,animation_b=key,animation_a_observed=True,speed=1.,
                     internal_id=key,elapsed_s=max(i-1,0)/30.,duration_s=2.333,
                     observed=True,status='observed')
        if i in missing:
            clock.update(observed=False,status='unavailable',internal_id=None,elapsed_s=None,duration_s=None)
        frames.append(dict(episode_id='g',sample_id=f'g:{i}',sampled_at=i/30.,valid=True,external_gap=False,
                           self_identity=1,enemy_identity=2,self_max_hp=2612,enemy_max_hp=2887,
                           hp_micro=dict(complete=True,events=[]),self_animation_clock=clock,
                           enemy_animation_clock=dict(observed=True,internal_id=10000000,elapsed_s=.1)))
    ts = [dict(before=f,after=frames[i+1],trainable=True,terminated=i==24,hp_events=[],round_phase='combat',
               action=dict(action_id=str(i),sampled_at=f['sampled_at']+.001,from_sample_id=f['sample_id'],
                           policy_version=10,sampled_action=[1,0,tactic if not i else 0],actual_mask=[True]*28))
          for i,f in enumerate(frames[:-1])]
    t = 19/30.
    ts[19]['hp_events']=[dict(scope='combat',actor='enemy',kind='damage',amount=331,
                            event_sequence=7,interval_start=t+.010,interval_end=t+.015,identity=2,
                            source='hp_micro',max_hp=2887)]
    edge=dict(actor='enemy',kind='damage',old=1300,new=969,at=t+.015,previous_sample_at=t+.010,
              event_seq=7,identity=2,max_hp=2887,reliable_interval=True)
    target=dict(valid=True,identity=2,max_hp=2887)
    frames[20]['hp_micro'].update(events=[edge],start={'enemy':dict(target,hp=1300)},
                                  end={'enemy':dict(target,hp=969)})
    ts[7]['combat_preference_audit']=[dict(kind='light_whiff' if tactic==2 else 'attack_whiff',
            decision_action_id='0',status='unknown',reason='unreliable_animation_clock')]
    confirm = {(1/30.,anim):dict(action_id='0',source_at=0,submitted_at=.002,expected_match=True,
              onset_kind='animation_id_entry',observed_at=1/30.,tactic=tactic,
              result_clock=dict(animation_id=anim,elapsed_s=0.,duration_s=2.333))}
    return ep,ts,confirm


@pytest.mark.parametrize('anim',[27032200,27032210])
def test_running_hit_requires_a_real_active_frame_even_when_debit_clock_missing(anim):
    ep,ts,c=_running_fixture(anim)
    r=_one(ep,ts,c)
    assert r['kind']=='clean_hit' and r['valid'] and r['decision_sequence']==0
    assert r['net']==pytest.approx(331/2887) and r['damage_sequences']==[19]
    assert r['verified_running_clock_gaps']==[8,19] and 18 in r['active_sequences']
    assert 19 not in r['active_sequences'] and r['status']=='unknown'
    assert ts[19]['before']['self_animation_clock']['elapsed_s'] is None
    assert not _one(*_running_fixture(anim,(18,19)))['valid']
    assert not _one(*_running_fixture(anim,(7,8,9,10,11)))['valid']


def test_public_run_to_attack_handover_is_limited_to_startup():
    ep,ts,c=_running_fixture(27032210,(5,6,7,8,14,20))
    for j in range(4):
        ts[j]['before']['self_animation_clock'].update(animation_a=10026030,animation_b=10020210)
    ts[4]['before']['self_animation_clock']['animation_b']=10020210
    for j in range(5,9):
        ts[j]['before']['self_animation_clock']['animation_a']=10020210
    assert _one(ep,ts,c)['valid']
    ts[6]['before']['self_animation_clock']['animation_b']=10020210
    assert not _one(ep,ts,c)['valid']
    ts[6]['before']['self_animation_clock']['animation_b']=27032210
    ts[20]['before']['self_animation_clock']['animation_a']=10020210
    assert not _one(ep,ts,c)['valid']


@pytest.mark.parametrize('change',[
    'other_id','public_conflict','unknown_phase','restart','jump','bad_speed','wrong_source','fake_onset',
    'gap','different_actor','extra_event','bad_stream','missing_hit','wrong_stamp','wrong_amount',
    'wrong_target','wrong_edge','duplicate_verdict','unrelated_unknown','invalid_start','another_hit'
])
def test_running_clock_gap_never_overrides_conflicting_evidence(change):
    ep,ts,c=_running_fixture()
    record=next(iter(c.values()))
    hole=ts[8]['before']
    micro=ts[19]['after']['hp_micro']
    raw=micro['events'][0]
    verdict=ts[7]['combat_preference_audit'][0]
    if change=='other_id':hole['self_animation_clock']['animation_a']=27032210
    if change=='public_conflict':hole['self_animation_clock']['animation_b']=5000
    if change=='unknown_phase':hole['self_animation_clock']['status']='bad'
    if change=='restart':ts[9]['before']['self_animation_clock']['elapsed_s']=.12
    if change=='jump':ts[9]['before']['self_animation_clock']['elapsed_s']=.38
    if change=='bad_speed':hole['self_animation_clock']['speed']=1.5
    if change=='wrong_source':ts[0]['action']['actual_mask'][14]=False
    if change=='fake_onset':record['result_clock']['animation_id']=27032210
    if change=='gap':hole['external_gap']=True
    if change=='different_actor':hole['enemy_identity']=11
    if change=='extra_event':hole['hp_micro']['events']=[dict(raw)]
    if change=='bad_stream':raw['reliable_interval']=False
    if change=='missing_hit':micro['events']=[]
    if change=='wrong_stamp':raw['at']+=.001
    if change=='wrong_amount':raw['old']+=1
    if change=='wrong_target':raw['identity']=1
    if change=='wrong_edge':raw['event_seq']=8
    if change=='duplicate_verdict':ts[7]['combat_preference_audit'].append(dict(verdict,status='whiff'))
    if change=='unrelated_unknown':verdict['reason']='missing_ownership'
    if change=='invalid_start':ts[0]['before']['valid']=False
    if change=='another_hit':
        ep['damage_taken']=331
        ts[19]['hp_events'].append(dict(ts[19]['hp_events'][0],actor='self',identity=1,max_hp=2612))
    row=_one(ep,ts,c)
    assert not row['valid'] and row['net'] is None and 'verified_running_clock_gaps' not in row
