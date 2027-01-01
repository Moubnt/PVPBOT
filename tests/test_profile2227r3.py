"""Roll-tail decision support on present observations only."""
from dataclasses import replace

import pytest
import torch

from pvpbot2 import profile2227r3 as r
from pvpbot2.space_table import Scene, RUN_H


def test_central_observations():
    forward = Scene(4.32, r.IDLE, 27110, 10., .5, enemy_speed=.1)
    chase = Scene(2.45, r.RUN, 27111, 9., .5, our_speed=.17, enemy_speed=-.1)
    assert r.proposal((forward, 0., set()), 24) == r.IDLE_R1
    assert r.proposal((replace(forward, us=10020110, our_speed=.075, enemy_f=1.),
                       0., r._W), 44) == r.WALK_R1
    assert r.proposal((chase, 0., r._SPRINT), 35) == r.CHASE_R2
    assert r.proposal((replace(chase, enemy_f=0., distance=1.1), 0., r._SPRINT), 88) == r.CHASE_R1
    for both in (False, True):
        held = r._SPRINT if both else set()
        s = chase if both else forward
        assert not r.proposal((s, 0., held), 34 if both else 23)
        assert not r.proposal((s, .11, held), 100)
        assert not r.proposal((s, 0., held | {'a'}), 100)


@pytest.mark.parametrize('change', [
    dict(us=RUN_H), dict(our_f=1.), dict(enemy=27112), dict(enemy=27113),
    dict(enemy=r.IDLE), dict(enemy_f=4.75), dict(enemy_f=-1.),
    dict(our_cos=.65), dict(enemy_cos=.78), dict(our_side=.11),
    dict(enemy_side=.14), dict(distance=8.), dict(our_speed=-.19),
    dict(enemy_speed=-.05), dict(committed=True), dict(distance=float('nan')),
])
def test_no_speculation(change):
    scene = Scene(4.32, r.IDLE, 27110, 10., .5, enemy_speed=.1)
    assert r.proposal((replace(scene, **change), 0., frozenset()), 75) == 0


def test_closing_window():
    scene = Scene(2.45, r.RUN, 27111, 9., .5, our_speed=.17, enemy_speed=-.1)
    for changed in (dict(distance=4.4), dict(enemy_f=2.75), dict(our_cos=-.5)):
        assert r.proposal((replace(scene, **changed), 0., r._SPRINT), 90) == 0
    assert r.proposal(None, 145) == 0


def test_gates_precede_narrowing_and_original_masks_immutable():
    # Each row isolates one conflict, including two movement conditions.
    count = 14
    d = object.__new__(r.CatchDistribution)
    d.total_logits = 28
    z = torch.zeros(count, 20)
    z[:, 19] = r.CHASE_R2
    z[:, 12:16] = 1
    z[1, 2] = 1
    z[2, 14] = .42
    z[3, 10] = 1
    z[4, 19] = 0
    d.release = (z, None)
    d.running = torch.arange(count) != 5
    d.sprint_held = torch.arange(count) != 6
    d.jumping = torch.arange(count) == 7
    d._special = lambda u, v: u == 0
    d._blocked_for = lambda u, v: torch.arange(count) == 8
    d._heavy_blocked_for = lambda v: torch.arange(count) == 9
    actual = torch.ones(count, 28, dtype=torch.bool)
    actual[:, 13] = False
    actual[10, 13] = True
    actual[11, 12] = actual[12, 15] = actual[13, 1] = False
    before = actual.clone()
    mask = d.narrow(actual)
    assert d.catches == (0,)
    assert mask[0].nonzero().flatten().tolist() == [1, 9, 15]
    assert torch.equal(before, actual) and torch.equal(mask[1:], actual[1:])
    z.zero_()
    assert d.narrow(actual) is actual
    assert d.catches == ()
