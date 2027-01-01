"""An approaching attack can still be intercepted from outside the stationary reach."""
from math import nan
from pvpbot2.extend27_policy import Snapshot
from pvpbot2.ground30 import far_opening_risk, stride_contract
from pvpbot2.space_table import Scene, RUN, RUN_H, LIGHT, IDLE


def snap(d=6.573, me=10026020, foe=10020110, h=0., **kw):
    return Snapshot(Scene(d, me, foe, 4., 7., **kw), h, frozenset()), .8, False


def test_ground_reset_and_approach_exceptions():
    assert stride_contract()['source']=='613cceb39372be5c84bc3cb8e8765ce5edec24bc7dfd9f73058a14d34f547dcc'
    assert far_opening_risk(snap(enemy_speed=.03, enemy_side=.17)) == .93
    assert far_opening_risk(snap(d=7.65,me=10020110,our_speed=.11,enemy_speed=.062)) == .93
    for row in (None, snap(d=5.69),snap(me=RUN),snap(foe=RUN),snap(foe=RUN_H),
                snap(me=LIGHT),snap(foe=27111),snap(h=.2),snap(foe=IDLE,committed=True),
                snap(our_speed=nan),snap(enemy_speed=nan),snap(enemy_speed=.17),
                snap(our_speed=.17,enemy_speed=.10),snap(foe=-1)):
        assert far_opening_risk(row)==0.
