"""Optional Roll request cost stays separate from real HP/terminal accounting."""
import json
import math

import pytest

from pvpbot2.trajectory import CombatFrame, RewardConfig, SampledAction, TrajectoryError, TrajectoryRecorder


def frame(index, *, hp=100, enemy=100, mode="combat", **kwargs):
    return CombatFrame(f"r:{index}", "r", index*.05, hp, enemy, 100, 100, mode=mode, **kwargs)


def action(before, tactic=0, maintenance=False):
    mask = (True,)*16 if not maintenance else (True,)+(False,)*8+(True,False,False)+(True,False,False,False)
    return SampledAction(f"a:{before.sample_id}", before.sample_id, before.sampled_at+.001,
                         (0,0,tactic), 0. if maintenance else -.7, mask, "p1")


def recorder(first=None, **config):
    result = TrajectoryRecorder(reward=RewardConfig(**config))
    result.begin_episode(first or frame(0),policy_version="p1")
    return result


def test_roll_cost_once_on_requested_edge_delayed_hp_stays_on_actual_edge(tmp_path):
    path=tmp_path/"transitions.jsonl"
    r=TrajectoryRecorder(reward=RewardConfig(roll_request_cost=.002),output=path)
    r.begin_episode(frame(0),policy_version="p1")
    request=action(frame(0),1)
    one=r.record(request,frame(1))
    with pytest.raises(TrajectoryError,match="already recorded"):
        r.record(request,frame(1))
    two=r.record(action(frame(1)),frame(2,hp=80))
    three=r.record(action(frame(2,hp=80)),frame(3,hp=80))
    assert [t.roll_request_cost_applied for t in (one,two,three)]==[.002,0,0]
    assert [t.reward_before_roll_request_cost for t in (one,two,three)]==[0,-.2,0]
    assert [t.reward for t in (one,two,three)]==[-.002,-.2,0]
    saved=[json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    assert saved[0]["reward_config"]["roll_request_cost"]==.002
    assert saved[1]["reward"]==one.reward
    assert saved[1]["reward_before_roll_request_cost"]==0
    assert saved[1]["roll_request_cost_applied"]==.002
    assert two.hp_events[0].amount==20 and two.hp_events[0].scope=="combat"


def test_roll_cost_never_swallows_final_damage_or_terminal_bonus():
    first=frame(0,hp=20,enemy=7)
    r=recorder(first,roll_request_cost=.002,simultaneous_death_bonus=-.1)
    t=r.record(action(first,1),frame(1,hp=0,enemy=0))
    assert t.terminated and t.outcome=="simultaneous_death"
    assert t.reward_before_roll_request_cost==pytest.approx(.07-.2-.1)
    assert t.reward==pytest.approx(.07-.2-.1-.002)
    assert sorted(e.amount for e in t.hp_events)==[7,20]
    reset=r.observe_reset(frame(2,mode="refresh"))
    assert reset["reward"] is None and not reset["trainable"]
    assert len(r.transitions)==1


def test_none_maintenance_reset_and_untrusted_edges_have_no_request_cost():
    first=frame(0,mode="maintenance_live")
    r=recorder(first,roll_request_cost=.002)
    t=r.record(action(first,maintenance=True),frame(1,hp=85,mode="maintenance_live"))
    assert t.trainable and t.reward==-.15 and t.roll_request_cost_applied==0
    for after in (frame(2),frame(1,mode="reset"),frame(1,hp=100,self_death_animation=True)):
        r=recorder(frame(0,hp=5),roll_request_cost=.002)
        # A two-tick edge is valid under default .1s; explicitly mark a gap.
        if after.sampled_at==.1:
            after=frame(3)
        t=r.record(action(frame(0,hp=5),1),after)
        assert not t.trainable and t.reward is None
        assert t.reward_before_roll_request_cost is None and t.roll_request_cost_applied==0


@pytest.mark.parametrize("normalize",[False,True])
def test_default_zero_preserves_original_reward_units(normalize):
    first=frame(0,hp=25,enemy=40)
    r=recorder(first,normalize_by_max_hp=normalize)
    t=r.record(action(first,1),frame(1,hp=20,enemy=30))
    expected=5/100 if normalize else 5
    assert t.reward==pytest.approx(expected)
    assert t.reward_before_roll_request_cost==t.reward and t.roll_request_cost_applied==0
    cost=recorder(first,normalize_by_max_hp=normalize,roll_request_cost=.002).record(action(first,1),frame(1,hp=20,enemy=30))
    assert cost.reward==pytest.approx(expected-.002)


@pytest.mark.parametrize("value",[-.001,.051,float("nan"),float("inf"),True,".002"])
def test_invalid_cost_rejected(value):
    with pytest.raises(ValueError,match="roll_request_cost"):
        RewardConfig(roll_request_cost=value)
