"""Guard the boundaries between real catches, waiting and committed attacks."""
import pytest
import torch

from pvpbot2.extend27_policy import Snapshot
from pvpbot2.ground30 import (backroll_range, confirmed_contract, reweight,
                              spacing, spacing_contract)
from pvpbot2.ground30_v4 import confirmed, reweight as legacy
from pvpbot2.space_table import Scene, IDLE, LIGHT, ROLL_L, RUN, RUN_H


def state(us, foe, d, f, *, height=0., **kwargs):
    scene = Scene(d, us, foe, 17., f, **kwargs)
    return Snapshot(scene, height, frozenset()), .55, False


def test_distinct_contract_and_interpolated_roll():
    assert spacing_contract() != confirmed_contract()
    row = state(LIGHT, 27111, 1.08, 4.5)
    assert backroll_range(row[0][0]) == pytest.approx(3.8785, abs=.001)
    assert spacing(row, .08).first > .9
    for us in (LIGHT, ROLL_L):
        assert spacing(state(us, 27111, 1.7, 7.), .1).first > .9
        assert not spacing(state(us, 27111, 1.34, 7.5), .17).first
        assert not spacing(state(us, 27112, 1.7, 7.), .1).first
    assert spacing(state(ROLL_L, 27111, 1.38, 0.), .06).reset > 0.
    assert not spacing(state(ROLL_L, 27111, 2.29, 3.), .06).reset


def test_backroll_counter_requires_reach_and_time():
    assert spacing(state(RUN, 27111, 3.41, 18.5), .03).first > .75
    assert not spacing(state(RUN, 27111, 3.95, 18.5), .03).first
    assert not spacing(state(RUN, 27111, 1.9, 12.), .03).first
    assert not spacing(state(RUN, 27112, 2.17, .5), .03).first
    assert spacing(state(27112, ROLL_L, 2.25, 4.), .02).exposed > .9


def test_ground_exit_needs_motion_and_keeps_real_counter():
    assert spacing(state(27111, RUN, 3.4, 4.5, enemy_speed=-.08), .14).first > .9
    assert spacing(state(27110, RUN_H, 2.97, 26.), .107).first > .4
    assert not spacing(state(27110, RUN_H, 1.35, 26.), .107).first
    assert spacing(state(IDLE, RUN, 3.09, 9.5, enemy_speed=-.274), .19).first > .8
    assert spacing(state(IDLE, RUN, 2.43, 5., enemy_speed=-.12, enemy_cos=.07), .045).first > 0.
    assert not spacing(state(IDLE, RUN, 2.43, 5., enemy_cos=.07), 0.).first
    assert spacing(state(RUN, 10022200, 6.21, 1.5), .08).first > .9
    for foe in (LIGHT, RUN_H):
        row = state(IDLE, foe, 4.38, 4., enemy_speed=-.15)
        assert spacing(row, .14)[:5] == confirmed(row, .14)


def test_no_new_guesses_on_inconsistent_snapshot():
    for kw in (dict(height=.2), dict(committed=True), dict(enemy_speed=-.4)):
        row = state(LIGHT, 27111, 1.7, 7., **kw)
        assert spacing(row, .14)[:5] == confirmed(row, .14)
    assert not spacing(state(LIGHT, 27111, 1.7, 7.), .14, stale=True).first
    assert not spacing(None, .1).first


def test_legacy_and_conditional_mixture():
    logits = torch.linspace(-2., 2., 64).reshape(4, 16).requires_grad_()
    masks = torch.ones_like(logits, dtype=torch.bool)
    masks[1, 0] = False
    masks[3, 10] = False
    probs = logits.masked_fill(~masks, -torch.inf).softmax(1)
    run = torch.tensor([False, False, True, False])
    advice = torch.tensor([[.965, 0., 0., 0., .55]]).expand(4, -1)
    prior = advice[:, :4]
    assert torch.equal(reweight(probs, masks, prior, run, False),
                       legacy(probs, masks, prior, run, False))
    altered = reweight(probs, masks, advice, run, False)
    assert torch.allclose(altered.sum(1), torch.ones(4))
    assert torch.equal(altered > 0, masks)
    assert torch.equal(altered[1], probs[1])
    assert torch.equal(altered[:, [1, 3, 12]], probs[:, [1, 3, 12]])
    assert altered[0, 10] < probs[0, 10] and altered[2, 2] == probs[2, 2]
    assert reweight(probs, masks, advice, run, True)[2, 2] < probs[2, 2]
    altered.square().sum().backward()
    assert torch.isfinite(logits.grad).all()
