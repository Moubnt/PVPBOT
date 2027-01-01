from dataclasses import replace
from types import SimpleNamespace
import pytest
from pvpbot2.damage_reward_shaping import DamagePreferences, VERSION
from pvpbot2.trajectory import CombatFrame, HPEvent, RewardConfig
from pvpbot2.frame_data import FrameData

CFG = dict(version=VERSION,recovery_multiplier=1.25,roll_catch_multiplier=1.25,nonstagger_multiplier=.75)

@pytest.fixture(scope='module')
def frames():
    return FrameData.load()

def clock(aid,phase,t):
    return dict(observed=True,internal_id=aid,elapsed_s=phase,duration_s=4.,speed=1.,
                status='observed',sampled_at=t,read_started=t)

def frame(i,own_start=.1,enemy_start=.1,enemy=27032000,hurt=False,missing=False):
    t=i/30
    aid=27032000 if own_start<=t<.9 else 10000000
    eid=enemy if enemy_start<=t<.95 else 10000000
    if hurt and .6<=t<.85:eid=5000
    return CombatFrame(str(i),'ep',t,2000,2000,2000,2000,True,'combat',
                       self_animation_clock=clock(aid,max(0,t-own_start) if aid==27032000 else t,t),
                       enemy_animation_clock=None if missing else clock(eid,max(0,t-enemy_start) if eid==enemy else 0.1,t))

def run(frames,*,enemy=27032000,enemy_start=.1,hurt=True,loss_at=None,gap_at=None,
        missing_at=None,hit_at=18,terminal_at=None,heal=False,multi=False,unknown_hit_at=None):
    tracker=DamagePreferences(CFG,frames);config=RewardConfig(damage_reward_shaping=CFG)
    audit=[];total=0.;previous=frame(0,enemy_start=enemy_start,enemy=enemy,hurt=hurt)
    for i in range(1,42):
        after=frame(i,enemy_start=enemy_start,enemy=enemy,hurt=hurt,missing=i==missing_at)
        events=[]
        if i==hit_at or multi and i==hit_at+1 or i==unknown_hit_at:
            events.append(HPEvent('enemy','healing' if heal else 'damage',200,2000,(i-1)/30,i/30,'combat',event_sequence=i))
        if i==loss_at:events.append(HPEvent('self','damage',100,2000,(i-1)/30,i/30,'combat'))
        delta,items=tracker.advance(previous,after,events,config,reliable=i!=gap_at,terminal=i==terminal_at)
        total+=delta;audit.extend(items);previous=after
    return total,audit

def test_active_hit_clean_gets_bonus_without_postactive_requirement(frames):
    total,items=run(frames)
    assert total==pytest.approx(.025)
    hit=items[0];assert hit['category']=='recovery' and hit['stagger']=='stagger'
    assert hit['phase_interval'][1]<17/30  # Actual enemy attack is still active.

@pytest.mark.parametrize('loss_at',[8,18,19])
def test_entire_enemy_attack_and_settlement_trade_prevents_clean_bonus(frames,loss_at):
    total,items=run(frames,loss_at=loss_at)
    assert total==0 and not items[0]['enemy_attack_clean_through_settlement']

def test_no_stagger_requires_continuing_animation_and_multiplies_damage_only(frames):
    total,items=run(frames,hurt=False)
    assert total==pytest.approx(.1*(1.25*.75-1))
    assert items[0]['stagger']=='no_stagger'

def test_roll_catch_does_not_require_clean_or_attack_damage_window(frames):
    total,items=run(frames,enemy=27110,loss_at=18)
    assert total==pytest.approx(.025) and items[0]['category']=='roll_catch'

@pytest.mark.parametrize('kwargs',[{'gap_at':19},{'missing_at':18},{'terminal_at':18}])
def test_unknown_never_invents_success_or_nonstagger_penalty(frames,kwargs):
    total,items=run(frames,**kwargs)
    assert total==0
    assert items

def test_past_dodge_cancel_and_healing_do_not_get_tactical_bonus(frames):
    total,items=run(frames,enemy_start=-.2)
    assert total==0 and items[0]['category']=='ordinary'
    assert run(frames,heal=True)==(0.,[])

def test_multiple_damage_edges_one_attack_not_multiple_bonus_copies(frames):
    total,items=run(frames,hurt=False,multi=True)
    assert len(items)==2 and len({i['own_instance'] for i in items})==1
    assert total==pytest.approx(.2*(1.25*.75-1))


def test_unknown_damage_within_same_attack_prevents_whole_attack_reduction(frames):
    total,items=run(frames,hurt=False,unknown_hit_at=8)
    assert total==pytest.approx(.025)
    assert len(items)==2
    settled=next(i for i in items if i['status']=='settled')
    assert not settled['whole_attack_damage_evidence_complete']
    assert settled['nonstagger_multiplier']==1.

def test_configuration_rejects_nan_and_unknown_fields():
    for cfg in ({**CFG,'recovery_multiplier':float('nan')},{**CFG,'hidden_force':1}):
        with pytest.raises(ValueError):RewardConfig(damage_reward_shaping=cfg)


def test_ledger_keeps_raw_damage_once_and_delays_only_adjustment(frames):
    from pvpbot2.trajectory import TrajectoryRecorder
    from tests.test_trajectory import action
    ledger=TrajectoryRecorder(reward=RewardConfig(damage_reward_shaping=CFG))
    prev=frame(0,hurt=True);ledger.begin_episode(prev,policy_version='p1')
    for i in range(1,42):
        after=replace(frame(i,hurt=True),enemy_hp=1800 if i>=18 else 2000)
        ledger.record(action(prev),after,combat_preference_context={'frames':frames});prev=after
    ts=ledger.transitions
    assert sum(e.amount for t in ts for e in t.hp_events if e.kind=='damage')==200
    assert sum(t.reward for t in ts)==pytest.approx(.125)
    assert ts[17].reward==pytest.approx(.1)
    assert sum(t.damage_reward_shaping_adjustment for t in ts)==pytest.approx(.025)
