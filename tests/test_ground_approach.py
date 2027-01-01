from pvpbot2.ground30 import approach, follow, approach_contract, follow_contract
from pvpbot2.extend27_policy import Snapshot
from pvpbot2.space_table import Scene, RUN, LIGHT, IDLE


def readout(us=IDLE, enemy=IDLE, d=5.5, height=0., energy=55, held=(), stale=False, **kw):
    s=Scene(d,us,enemy,4.,3.5,**kw)
    row=Snapshot(s,height,frozenset(held)),energy/135,False
    before=follow(row,.08,stale=stale)
    return before,approach(row,before,stale=stale)


def test_step_height_reallows_only_approach():
    old,new=readout(enemy=10022200,height=.347)
    assert old.press==0 and new.press>0
    assert new._replace(press=0)==old
    assert not readout(height=.45)[1].press
    assert not readout(energy=20)[1].press
    assert not readout(stale=True)[1].press
    assert not readout(committed=True)[1].press


def test_diagonal_forward_no_bonus_while_opponent_attacks():
    low,high=readout(us=RUN,our_cos=.706,held=('w','d','space'))
    assert low.press<high.press
    assert readout(enemy=LIGHT,d=5.6)[1].press==0
    for enemy in (27111,27032300,27032210):
        a,b=readout(enemy=enemy)
        assert a==b
    assert follow_contract()['source']!=approach_contract()['source']


def test_avoid_overlong_counter_preserve_measured_cases():
    assert readout(enemy=LIGHT,d=5.6)[1].first>0
    for kwargs in [dict(d=5.23),dict(d=5.6,our_speed=.06),dict(d=5.6,height=.347)]:
        a,b=readout(enemy=LIGHT,**kwargs)
        assert a==b
