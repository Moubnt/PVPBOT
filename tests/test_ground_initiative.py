"""Offline mirror tests. V2175 (v9) stays available alongside v10."""
from math import nan
import numpy as np
from unittest.mock import patch

from pvpbot2.extend27_policy import Snapshot
from pvpbot2.ground30 import (ReachAdapter, InitiativeAdapter, continuation_risk,
                              reach_contract, initiative_contract, backroll_range)
from pvpbot2.space_table import Scene, LIGHT, RUN

FIT = dict(second_edge=3.25, second_caution=.42, side_caution=.39, entry=.74, carry=.987)


def pose(d=1.227, enemy=27111, f=6.5, us=LIGHT, h=0., **kw):
    state = dict(our_cos=.96, enemy_cos=.99, enemy_speed=-.22, enemy_side=.02)
    state.update(kw)
    return Snapshot(Scene(d, us, enemy, 17.5, f, **state), h, frozenset()), .7, False


def test_original_identity():
    assert reach_contract()['source'] == '54bb46939066448947a899b6349f6dffd55d2688d87ac346e57b83cf8c7315fa'
    assert initiative_contract()['version'] == 'mirror_ground30_v10'
    assert initiative_contract()['source'] != reach_contract()['source']


def test_second_thrust_edge_only():
    for d, f in [(1.227,6.5),(1.211,7.5),(.994,5.5)]:
        r = pose(d,f=f)
        assert 3.25 <= backroll_range(r[0][0]) <= 3.60
        assert continuation_risk(r,FIT)==('backroll_second_margin',.42)
    for r in (None, (None,.8,False), pose(1.4,f=9), pose(1.152,f=8),
              pose(3.7), pose(enemy=27110), pose(f=nan), pose(f=21), pose(h=.3),
              pose(us=RUN), pose(enemy_speed=.1), pose(committed=True)):
        assert continuation_risk(r,FIT) is None


def test_side_roll_requires_real_displacement():
    r=pose(1.822,27113,enemy_speed=-.078,enemy_side=.165)
    assert continuation_risk(r,FIT)==('lateral_second_margin',.39)
    assert continuation_risk(pose(1.822,27113,enemy_speed=0.),FIT) is None
    assert continuation_risk(pose(1.822,27113,enemy_side=.01),FIT) is None


def test_current_sample_run_transition_wins_over_old_bin():
    adapter=object.__new__(InitiativeAdapter)
    adapter.pending_index=0
    adapter.start_data=1
    adapter.first_light_token=17
    adapter.cfg=FIT
    adapter.tail=1
    x=np.zeros((4,16))
    x[:,-2:]=[(0,0),(1,0),(1,1),(0,0)]
    parent=[('neutral',0.,0.,0.,0.,0.,1.,c,0.) for c in (.74,.987,.987,0.)]
    with patch.object(ReachAdapter,'_scenes',return_value=parent.copy()):
        result=adapter._scenes(x)
    assert [row[7] for row in result]==[.987,.74,.74,0.]
    assert all(a[:7]==b[:7] and a[8]==b[8] for a,b in zip(parent,result))
