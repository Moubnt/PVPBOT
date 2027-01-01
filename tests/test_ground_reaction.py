"""Offline V15 regression cases. Each row stops at a single host decision."""
from dataclasses import replace
from itertools import product
from math import nan

import pytest
import torch

from pvpbot2 import ground30 as g, ground30_v14 as old
from pvpbot2.extend27_policy import Snapshot
from pvpbot2.space_table import LIGHT, ROLL_L, RUN, RUN_H, Scene


def sample(scene, stamina, height=0.):
    return Snapshot(scene, height, frozenset()), stamina / 135., False


# Rounded decision-time geometry. No opponent input, next pose or eventual HP.
G7_11484 = sample(Scene(3.838, RUN, LIGHT, 1.4, 4.5, enemy_cos=.999,
                        our_speed=-.167, enemy_speed=-.016, enemy_side=.087), 52)
G8_12952 = sample(Scene(4.105, LIGHT, LIGHT, 23.5, 7., enemy_cos=.995,
                        our_speed=.006, enemy_speed=.024, enemy_side=.004), 69)
G10_16860 = sample(Scene(1.38, ROLL_L, 27033230, 17.5, 6.5, enemy_cos=.999,
                         our_speed=.008), 68, 1.11)
G2_3077 = sample(Scene(4.005, LIGHT, RUN_H, 19.5, 1., enemy_cos=.829,
                       our_speed=.012, enemy_speed=.175, enemy_side=.043), 54)
G12_20098 = sample(Scene(2.872, LIGHT, LIGHT, 19.5, 3.5, enemy_cos=-.671,
                         our_speed=.012, enemy_speed=-.071, enemy_side=.082), 5)
NO_HINT = (0., 0.)


@pytest.mark.parametrize('row', [G7_11484, G8_12952, G10_16860])
def test_tip_and_standing_jump_heavy_can_favor_a_legal_dodge(row):
    assert old.response(row)[2] == old.coverage(row)[3] == 0.
    roll, _ = g.reaction(row)
    assert 0. < roll < 1.


@pytest.mark.parametrize('row', [G2_3077, G12_20098])
def test_skill_can_be_deferred_when_rolling_is_unavailable(row):
    _, hold = g.reaction(row)
    assert 0. < hold < 1.
    # The actual tactic branch at these two decisions allowed only 0, 2 and 6.
    p = torch.zeros((1, 16))
    p[0, [0, 2, 6]] = torch.tensor([.12, .38, .50])
    hints = torch.zeros_like(p)
    hints[0, 14:] = p.new_tensor(g.reaction(row))
    out = g.reweight(p, p > 0, hints, torch.tensor([False]), False)
    expected = p.clone()
    expected[0, 0] += .5 * hold
    expected[0, 6] -= .5 * hold
    torch.testing.assert_close(out, expected)


def test_missing_or_unusable_decisions_cannot_add_a_reaction():
    assert g.reaction(None) == g.reaction((None, .9, False)) == NO_HINT
    for snap, energy, mode in (G7_11484, G8_12952, G10_16860, G2_3077, G12_20098):
        for change in (dict(distance=9.7), dict(committed=True), dict(enemy_f=nan),
                       dict(enemy=-1), dict(enemy_f=-1.), dict(distance=nan)):
            invalid = snap._replace(scene=replace(snap.scene, **change))
            assert g.reaction((invalid, energy, mode)) == NO_HINT


def test_takeoff_alone_cannot_be_treated_as_a_visible_jump_attack():
    snap, energy, mode = G10_16860
    for foe in (10202000, 10202030, RUN):
        cue = snap._replace(scene=replace(snap.scene, enemy=foe))
        assert g.reaction((cue, energy, mode))[0] == 0.


def test_contract_is_opt_in_and_current_observation_preserves_v14(monkeypatch):
    previous, current = old.response_contract(), g.reaction_contract()
    assert previous['source'] == '3537a2911e6111dfae72b47d59b6761f985948173ae36349349b2f6c65357667'
    assert current['version'] == 'mirror_ground30_v15'
    assert current['base'] == previous['base'] and current['source'] != previous['source']
    rows = (G10_16860, G2_3077, sample(Scene(3.88, LIGHT, LIGHT, 23., 8.), 70), None)

    class Clock:
        def __init__(self, schema):
            pass

        def scenes(self, obs):
            return [rows[int(i)] for i in obs[:, 0]]

    monkeypatch.setattr(old.v12.GroundTiming, '__init__', lambda *args: None)
    monkeypatch.setattr(old.v12.GroundTiming, 'context',
                        lambda self, x: dict(ground_advice=x.expand(-1, 7)))
    monkeypatch.setattr(old, 'ClockAdapter', Clock)
    monkeypatch.setattr(g, 'ClockAdapter', Clock)
    with pytest.raises(ValueError, match='contract'):
        g.GroundTiming(None, dict(ground30=dict(current, source=previous['source'])))
    x = torch.arange(len(rows), dtype=torch.float64).reshape(-1, 1)
    ref = old.GroundTiming(None, dict(ground30=previous)).context(x)['ground_advice']
    legacy = g.GroundTiming(None, dict(ground30=previous)).context(x)['ground_advice']
    model = g.GroundTiming(None, dict(ground30=current))
    out = model.context(x)['ground_advice']
    assert out.shape == (len(rows), 16) and out.dtype == x.dtype
    assert torch.equal(legacy, ref) and torch.equal(out[:, :14], ref)
    assert torch.equal(out[:, 14:], x.new_tensor([g.reaction(row) for row in rows]))
    for i in range(len(rows)):
        assert torch.equal(out[i:i+1], model.context(x[i:i+1])['ground_advice'])


@pytest.mark.parametrize('stop_light', [False, True])
def test_all_wait_roll_light_heavy_skill_masks_and_gradients(stop_light):
    flags = torch.tensor(list(product((False, True), repeat=5)))
    mask = torch.ones(len(flags), 16, dtype=torch.bool)
    mask[:, [0, 1, 2, 3, 6]] = flags
    running = torch.arange(len(flags)) % 2 == 0
    logits = torch.linspace(-1., 1., 16, dtype=torch.float64).repeat(len(flags), 1).requires_grad_()
    p = logits.masked_fill(~mask, -torch.inf).softmax(1)
    advice = p.new_full(p.shape, .19)
    ref = old.reweight(p, mask, advice[:, :14], running, stop_light)
    assert torch.equal(ref, g.reweight(p, mask, advice[:, :14], running, stop_light))
    off = advice.clone()
    off[:, 14:] = 0.
    assert torch.equal(ref, g.reweight(p, mask, off, running, stop_light))

    # Compute each transfer from the pre-V15 mass, without chaining skill into roll.
    advice = advice.clone()
    advice[:, 14], advice[:, 15] = .37, .23
    out = g.reweight(p, mask, advice, running, stop_light)
    expected = ref.detach().clone()
    for i, (wait, roll, _, _, skill) in enumerate(flags.tolist()):
        if wait and roll:
            expected[i, 1] += .37 * expected[i, [0, 2, 3]].sum()
            expected[i, [0, 2, 3]] *= .63
        if wait and skill:
            expected[i, 0] += .23 * expected[i, 6]
            expected[i, 6] *= .77
    torch.testing.assert_close(out, expected)
    assert torch.equal(out > 0, mask)
    torch.testing.assert_close(out.sum(1), torch.ones_like(out[:, 0]))
    out[mask].log().sum().backward()
    assert torch.isfinite(logits.grad).all() and not logits.grad[~mask].any()
    assert (logits.grad.abs().sum(1) > 0).all()
