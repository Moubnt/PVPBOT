"""Offline checks for decision/animation/HP timing. No controller or policy."""
import json
from pathlib import Path

import pytest

from scripts.desk import audit_recovery
from scripts.desk.host_running_threats import RUNNING_HEAVY, threats


def clock(anim, phase):
    return dict(observed=True,internal_id=anim,elapsed_s=phase)


def fight(monkeypatch, *, hit=True, roll=False, before=10000000):
    def entry(anim):
        return dict(labels=['Hitstun'] if anim==5204 else [],
                    attack_windows=[dict(end_seconds=.2)] if anim==27032000 else [])
    monkeypatch.setattr(audit_recovery,'entry',entry)
    frames=[]
    for i in range(26):
        own=27112 if roll and i>=9 else before
        frames.append(dict(sample_id=f'live:D:2:{i+100}',episode_id='live:D:2',sampled_at=1+i/30,
            valid=True,external_gap=False,mode='combat',hp_micro=dict(complete=True,events=[]),
            self_identity=77,enemy_identity=99,
            self_animation_clock=clock(own,.3+i/30 if own==before else (i-9)/30),
            enemy_animation_clock=clock(RUNNING_HEAVY,(i-1)/30) if 1<=i<=23 else clock(10000000,0)))
    rows=[]
    for i,(b,a) in enumerate(zip(frames,frames[1:])):
        tactic=(1 if roll else 2) if i==6 else 0
        mask=[True]*28
        mask[13]=i in (5,6)
        action=dict(from_sample_id=b['sample_id'],sampled_at=b['sampled_at']+.01,
                    actual_mask=mask,sampled_action=[0,0,tactic])
        t=dict(event='transition',before=b,after=a,action=action,trainable=True,truncated=False,
               hp_events=[],round_phase='combat')
        if i==16 and hit:
            at=a['sampled_at']-.002
            a['hp_micro']['events'].append(dict(actor='self',kind='damage',old=888,new=500,
                identity=77,reliable_interval=True,event_seq=88,at=at))
            t['hp_events'].append(dict(actor='self',kind='damage',amount=388,
                event_sequence=88,scope='combat',source='hp_micro',interval_start=at-.005,interval_end=at))
        rows.append(t)
    episode=dict(episode_id='live:D:2',terminal=True,truncated=False,boundary_kind='death',steps=len(rows))
    return episode,rows


def audit(path:Path,episode,rows):
    for name,data in [('episodes',[episode]),('transitions',rows)]:
        (path/f'{name}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in data),encoding='utf8')
    return threats(path)


def test_host_before_sequences_not_after_or_pair_indices(monkeypatch,tmp_path):
    episode,rows=fight(monkeypatch)
    # A second attempted light is sampled after the actual HP debit.
    rows[16]['action']['sampled_action'][2]=2
    rows[16]['action']['sampled_at']=rows[16]['after']['sampled_at']-.001
    [t]=audit(tmp_path,episode,rows)
    assert (t['valid'],t['round'],t['first_sequence'],t['damage'])==(True,2,101,388)
    assert t['roll_ready_sequences']==[105,106] and t['host_attack_sequences']==[106]
    assert t['attack_tactics']==[2] and t['kind']=='roll_available_hit'
    assert not t['actual_roll_sequences']


@pytest.mark.parametrize('hit',[False,True])
def test_confirmed_roll_and_damage_are_separate(monkeypatch,tmp_path,hit):
    episode,rows=fight(monkeypatch,hit=hit,roll=True)
    [t]=audit(tmp_path,episode,rows)
    assert t['roll_chosen_sequences']==[106] and t['actual_roll_sequences']==[109]
    assert t['active_roll_observed'] and t['valid']
    assert t['kind']==('rolled_hit' if hit else 'rolled_no_hit')
    rows[6]['action']['sampled_action'][2]=0
    [t]=audit(tmp_path,episode,rows)
    assert t['actual_roll_sequences']==[109] and not t['roll_chosen_sequences']


def test_trade_on_switch_frame_and_forced_action(monkeypatch,tmp_path):
    episode,rows=fight(monkeypatch,before=27032000)
    for r in rows[17:]:
        r['before']['enemy_animation_clock']=clock(5204,0)
    rows[6]['action']['actual_mask'][12:]=[False,False,True]+[False]*13
    rows[5]['action']['actual_mask'][13]=False
    [t]=audit(tmp_path,episode,rows)
    assert t['damage']==388 and t['valid'] and t['recovery_sequences']
    assert t['forced_attack_sequences']==[106] and not t['host_attack_sequences']


@pytest.mark.parametrize('fault',['skill','gap','clock','unreliable','wrong_hp','interruption','illegal'])
def test_ambiguous_damage_is_not_admissible(monkeypatch,tmp_path,fault):
    episode,rows=fight(monkeypatch,before=5204)
    if fault=='skill': rows[0]['before']['enemy_animation_clock']=clock(884040001,.4)
    if fault=='gap': rows[8]['before']['external_gap']=True
    if fault=='clock': rows[1]['before']['enemy_animation_clock']['elapsed_s']=.14
    if fault=='unreliable': rows[16]['after']['hp_micro']['events'][0]['reliable_interval']=False
    if fault=='wrong_hp': rows[16]['hp_events'][0]['amount']=700
    if fault=='interruption': rows[2]['interruption_reason']='lost_observation'
    if fault=='illegal': rows[6]['action']['actual_mask'][14]=False
    t=audit(tmp_path,episode,rows)[0]
    assert not t['valid'] and t['hitstun_sequences']


def test_no_partial_bout_and_no_credit_for_interrupted_windup(monkeypatch,tmp_path):
    episode,rows=fight(monkeypatch,hit=False)
    assert not audit(tmp_path,episode,rows[:-1])
    assert not audit(tmp_path,dict(episode,truncated=True),rows)
    for r in rows[8:]:
        r['before']['enemy_animation_clock']=clock(5204,0)
    [t]=audit(tmp_path,episode,rows)
    assert t['kind']=='interrupted' and not t['actual_roll_sequences']
