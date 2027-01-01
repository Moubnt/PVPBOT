from pvpbot2.ground30 import confirmed, approach_contract, confirmed_contract
from pvpbot2.extend27_policy import Snapshot
from pvpbot2.space_table import Scene, RUN, IDLE, LIGHT, ROLL_L


def advice(us=LIGHT+10, foe=10020110, distance=2.65, height=0., velocity=-.276,
           opening=.25, speed=-.12, stale=False):
    scene = Scene(distance,us,foe,15.5,10.1,our_speed=speed,enemy_speed=velocity)
    return confirmed((Snapshot(scene,height,frozenset()),.42,False),opening,stale=stale)


def test_confirmed_only_downweights_an_escaping_third():
    assert confirmed_contract()!=approach_contract()
    x=advice()
    assert x.reason=='confirmed_exit' and x.first>0 and x.press==x.exposed==0
    for kwargs in (dict(stale=True),dict(opening=0.),dict(us=LIGHT),dict(velocity=-.51),
                   dict(height=.34),dict(foe=ROLL_L),dict(distance=1.85)):
        assert not advice(**kwargs).first


def test_far_start_lowers_standing_light_only():
    assert advice(10020110,10022101,6.97,.34,0.,0.,.09).first>.9
    assert advice(10020110,10022200,5.28,0.,0.,0.,.13).first>.7
    for foe in (27111,ROLL_L,27032210):
        assert not advice(IDLE,foe,6.97,.34,0.).first
    assert not advice(RUN,IDLE,5.3,.34,0.).first
    assert not advice(IDLE,IDLE,5.3,.34,.14).first
    assert not advice(IDLE,IDLE,5.3,.44,0.).first
