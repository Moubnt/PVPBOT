"""Regression tests for optional F27 advice and unsupported cases."""
from dataclasses import replace

import pytest

from pvpbot2.chase27_policy import Chase27
from pvpbot2.edge27_policy import Edge27
from pvpbot2.extend27_policy import Extend27, Snapshot
from pvpbot2.space_table import Scene, IDLE, RUN, RUN_H, LIGHT


def snapshot(scene, *keys, height=0.):
    return Snapshot(scene, height, frozenset(keys))


@pytest.mark.parametrize("table", [Extend27, Chase27, Edge27])
def test_finite_features(table):
    t = table()
    assert t.features(None) == (0.,) * len(t.feature_names)
    assert t.digest == table().digest
    s = Scene(1.4, RUN_H, 5204, 22.5, 4.)
    assert t.features(snapshot(s))[1] == 1.
    for field in (dict(us=LIGHT), dict(enemy=5000), dict(distance=2.),
                  dict(our_f=21.5), dict(enemy_f=5.5), dict(enemy_cos=.2)):
        assert not any(t.features(snapshot(replace(s, **field))))
    assert not any(t.features(snapshot(s, height=.35)))


def test_advance_uses_visible_stagger_only():
    s = Scene(1.5, RUN_H, 5204, 22.5, 4.)
    t = Chase27()
    assert t.features(snapshot(s, "space", "w"))[-2:] == (1., 0.)
    assert t.features(snapshot(s, "w"))[-2:] == (0., 0.)
    assert not any(t.features(snapshot(replace(s, our_f=29., enemy_f=10.5), "space")))
    assert t.features(snapshot(replace(s, our_f=35., enemy_f=16.5), "space"))[-2:] == (1., 0.)
    assert not any(t.features(snapshot(replace(s, our_f=35., enemy_f=13.), "space")))


def test_rear_roll_short_window_and_facing():
    t = Chase27()
    s = Scene(.85, RUN, 27111, 9., .5)
    assert t.features(snapshot(s, "w", "space"))[-1] == 1.
    assert t.features(snapshot(s, "w"))[-1] == 0.
    for fields in (dict(enemy_f=1.), dict(our_cos=.8), dict(enemy_cos=-1.),
                   dict(enemy=27110), dict(enemy_side=.04), dict(us=IDLE), dict(distance=1.3)):
        assert not any(t.features(snapshot(replace(s, **fields), "w", "space")))


def test_recheck_does_not_persist_or_authorize_r1():
    s = Scene(3.11, IDLE, LIGHT, 7., .5)
    t = Edge27()
    assert t.features(snapshot(s, "space")) == (0., 0., 0., 0., 0., 1.)
    assert not any(t.features(snapshot(s)))
    assert not any(t.features(snapshot(s, "space", "s")))
    assert not any(t.features(snapshot(s, "space", height=float("nan"))))
    for fields in (dict(our_cos=.4), dict(enemy_f=1.5), dict(distance=3.3222),
                   dict(our_speed=-.1), dict(enemy=RUN_H), dict(delay=1.)):
        assert not any(t.features(snapshot(replace(s, **fields), "space")))
