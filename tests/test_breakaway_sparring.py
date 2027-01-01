from types import SimpleNamespace
import pytest
from pvpbot2.breakaway_opponent import BreakawayOpponent, CONFIG, WALL_CONFIG, ESCAPE_CONFIG, PRESSURE_CONFIG
from scripts.desk.tactical_review import retreats


def test_breakaway_roll_or_run_never_uses_plain_back_walk():
    rule=BreakawayOpponent(CONFIG)
    rule.reset(seed=1,round_id=1,emit=lambda row:None)
    own=dict(animation_internal_id=10000000,animation_clock_observed=True)
    rule.observe(dict(slots=[own,{}],input=dict(held=[])),None)
    engine=SimpleNamespace(_distance=lambda row:2.8)
    mask=[True]*28
    assert rule.choose(engine,mask,now=1)==(3,0,1)
    mask[13]=False;mask[14]=False
    assert rule.choose(engine,mask,now=2)==(3,1,0)
    own['animation_internal_id']=10020210;rule.row['input']['held']=['space','s']
    assert rule.choose(engine,mask,now=2.2)==(3,0,0)
    assert rule.choose(engine,mask,now=4)==(0,2,0)
    rule.row['input']['held']=[];mask[10]=False
    assert rule.choose(engine,mask,now=5)==(0,0,0)


def test_retreat_requires_observed_motion_as_well_as_separation():
    def measure(body,move,enemy):
        frames=[dict(sample_id=i,sampled_at=i*.04,valid=True,external_gap=False,
                self_animation_clock=dict(observed=True,internal_id=body,elapsed_s=i*.04)) for i in range(9)]
        pos={i:((move*i,0),(3+enemy*i,0)) for i in range(9)}
        return [k for _,_,k in retreats(frames,pos,'self')]
    assert measure(27111,-.15,0)==['后滚']
    assert measure(27110,-.15,0)==['前滚']
    assert measure(10020210,-.15,0)==['后跑']
    assert not measure(10020111,-.15,0)
    assert not measure(10020210,0,.15)


def test_obstructed_rolling_changes_bearing_and_runs_along_wall():
    events=[]
    rule=BreakawayOpponent(WALL_CONFIG)
    rule.reset(seed=8,round_id=1,emit=events.append)
    engine=SimpleNamespace(_distance=lambda row:1.8)
    mask=[True]*28
    def observe(at,x,body):
        own=dict(valid=True,position_x=x,position_z=1.,animation_internal_id=body,animation_clock_observed=True)
        rule.observe(dict(read_ended=at,slots=[own,{}],input=dict(held=[])),None)
    observe(1.,0,10000000)
    assert rule.choose(engine,mask,now=1.)==(3,0,1)
    observe(1.05,0,27111);observe(1.31,.04,27111)
    diagonal=rule.choose(engine,mask,now=1.32)
    assert diagonal[0] in (6,7) and diagonal[1:]==(0,1)
    mask[13]=mask[14]=False
    assert rule.choose(engine,mask,now=1.8)==(diagonal[0],1,0)
    assert sum(row['event']=='retreat_travel_obstructed' for row in events)==1


@pytest.mark.parametrize('config',[ESCAPE_CONFIG,PRESSURE_CONFIG])
def test_blocked_roll_turns_then_sprints_despite_another_roll_being_legal(config):
    events=[]
    rule=BreakawayOpponent(config)
    rule.reset(seed=8,round_id=1,emit=events.append)
    mask=[True]*28
    engine=SimpleNamespace(_distance=lambda row:2.8,_roll_timing_proof={},_remote_bullet_proof={})
    def step(now,body,phase,held=()):
        rule.observe(dict(read_ended=now,slots=[dict(valid=True,position_x=0.,position_z=0.,
            animation_internal_id=body,animation_clock_observed=True,animation_elapsed_seconds=phase),{}],
            input=dict(held=held)),None)
        return rule.choose(engine,mask,now=now)
    step(1,10000000,0)
    step(1.1,27111,.10);step(1.36,27111,.36)
    diag=rule.turn_request[0]
    assert diag in (6,7)
    step(1.48,27110,.03);step(2.18,27110,.74)
    assert rule.run_after_roll
    assert step(2.23,10000000,.03)==(diag,1,0)
    assert step(2.27,10020110,.03)==(diag,0,0)
    assert step(2.53,10020210,.06,('space',))==(diag,0,0)
    assert step(2.93,10020210,.46,('space',))==(0,2,0)
    assert sum(row['event']=='retreat_travel_obstructed' for row in events)==1


def test_pressure_counters_same_frame_recovery_but_keeps_threat_and_wall_rules():
    events=[]
    rule=BreakawayOpponent(PRESSURE_CONFIG)
    rule.reset(seed=1,round_id=1,emit=events.append)
    desc=dict(animation_known=True,attack_windows=[dict(start_seconds=.05,end_seconds=.2)],bullet_spawn_windows=[])
    clock=dict(animation_id=27032000,phase_s=.3)
    engine=SimpleNamespace(frames=SimpleNamespace(describe=lambda _:desc),_distance=lambda row:2.5,
        current=SimpleNamespace(sample_id='round:2'),_roll_timing_proof={'source_at':1.,'enemy_clock':clock},
        _remote_bullet_proof={'source_at':1.,'allowed':False},_punish_light_source={'version':'observed'},
        full_tactic_manager=SimpleNamespace(sprint_proof={'sample_id':'round:2'}))
    own=dict(valid=True,animation_clock_observed=True,animation_internal_id=10020210)
    enemy=dict(valid=True,animation_clock_observed=True,animation_internal_id=27032000,animation_elapsed_seconds=.3)
    row=dict(slots=[own,enemy],read_ended=1.,input=dict(held=['s','space']))
    rule.observe(row,None)
    mask=[True]*28
    rule.run_since=.8
    assert rule.choose(engine,mask,now=1.)==(0,0,2)
    assert events[-1]['reason']=='counter'
    engine._remote_bullet_proof.update(active_until_at=1.15)
    assert rule.choose(engine,mask,now=1.)==(3,0,1)
    engine._remote_bullet_proof.clear()
    assert rule.choose(engine,mask,now=1.)==(3,0,1)
    engine._remote_bullet_proof.update(source_at=1.)
    desc['attack_windows'].append(dict(start_seconds=.4,end_seconds=.5))
    assert rule.choose(engine,mask,now=1.)==(3,0,1)
    desc['attack_windows'].pop()
    desc['bullet_spawn_windows'].append(dict(start_seconds=.4,end_seconds=.5))
    assert rule.choose(engine,mask,now=1.)==(3,0,1)
    desc['bullet_spawn_windows'].clear()
    row['input']['held']=[];mask[13]=False
    engine._distance=lambda row:3.8
    assert rule.choose(engine,mask,now=1.)==(1,0,0)
