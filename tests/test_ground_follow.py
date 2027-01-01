"""Check chase and continuation without replacing direction or tactic masks."""
from pvpbot2.ground30 import follow, advise, contract, follow_contract
from pvpbot2.extend27_policy import Snapshot
from pvpbot2.space_table import Scene, RUN, LIGHT, ROLL_L, IDLE

def sample(us,enemy,d=3.1,held=('w','space'),energy=.84,height=0.,**kw):
    return Snapshot(Scene(d,us,enemy,16.,4.,**kw),height,frozenset(held)),energy,True


def test_old_and_new_seals_are_distinct():
    assert contract()['base'] == follow_contract()['base']
    assert contract()['source'] != follow_contract()['source']


def test_pulling_opponent_can_be_chased_without_stabbing():
    x=sample(IDLE,RUN,5.4,enemy_speed=-.03)
    assert follow(x,.01).press > advise(x,.01).press
    assert follow(x,.01).first > 0
    assert follow(sample(IDLE,RUN,5.4,energy=.12),.01).press == 0
    assert follow(sample(IDLE,LIGHT,5.4),.01).first == 0


def test_third_requires_real_separation():
    x=sample(LIGHT+10,IDLE,enemy_speed=-.08)
    assert follow(x,.12).reason == 'third_on_exit'
    assert follow(x,.001).first == 0
    assert follow(x,.1,stale=True).first == 0
    assert not follow(sample(LIGHT,IDLE,enemy_speed=-.08),.12).first
    assert not follow(sample(LIGHT+10,IDLE,2.,enemy_speed=-.08),.12).first
    assert not follow(sample(LIGHT+10,IDLE,enemy_speed=.08),.12).first
    assert not follow(sample(LIGHT+10,IDLE,enemy_speed=-.08,committed=True),.12).first


def test_prompted_roll_preserves_choice():
    x=sample(IDLE,ROLL_L,1.3)
    assert advise(x,.1).exposed < follow(x,.1).exposed < 1
    assert follow(x,.1).press == 0


def test_keep_run_step_and_never_retarget_grab():
    assert follow(sample(RUN,10022200,5.1),.18).press>1
    assert follow(sample(RUN,IDLE,5.1),.18).first==0
    for enemy in (27110,27111,27112,27113):
        x=sample(IDLE,enemy,4.8)
        assert follow(x,.11)==advise(x,.11)
