"""Offline V14 advice tests using decision-time observations and branch masks."""
import itertools
from math import inf, nan

import pytest
import torch

from pvpbot2 import ground30 as g, ground30_v13 as old
from pvpbot2.extend27_policy import Snapshot
from pvpbot2.space_table import IDLE, LIGHT, RUN, RUN_H, Scene


JUMP_HEAVY, TAKEOFF = 27033250, 10202030
NO_HINT = (0., 0., 0.)


def sample(d=2.947, enemy=JUMP_HEAVY, phase=5., *, me=RUN, own_phase=8.229,
           height=1.143, stamina=43., **motion):
    scene = Scene(d, me, enemy, own_phase, phase, **motion)
    return Snapshot(scene, height, frozenset()), stamina/135., False


@pytest.mark.parametrize('bad', [
    dict(d=nan), dict(d=inf), dict(phase=nan), dict(phase=-1.), dict(own_phase=nan),
    dict(own_phase=94.), dict(stamina=nan), dict(stamina=9.), dict(stamina=200.),
    dict(our_cos=inf), dict(enemy_cos=-2.), dict(our_speed=-.4), dict(enemy_speed=nan),
    dict(enemy_side=nan), dict(our_side=.5), dict(height=nan), dict(committed=True),
    dict(me=-1), dict(enemy=-1), dict(me=5304), dict(enemy=27033271)
])
def test_unknown_clock_or_implausible_motion_cannot_add_a_response(bad):
    assert g.response(sample(**bad)) == NO_HINT


def test_only_observed_airborne_heavy_can_suggest_evading_its_contact():
    assert g.response(None) == g.response((None, .8, False)) == NO_HINT
    assert g.response(sample(phase=0.)) == g.response(sample(phase=12.5)) == NO_HINT
    assert g.response(sample(d=5.1)) == g.response(sample(height=1.9)) == NO_HINT
    assert g.response(sample(enemy_cos=.2)) == g.response(sample(enemy_speed=-.1)) == NO_HINT
    # Running at q20214 and in the first light's recovery at q8028.
    for row in (sample(), sample(2.999, phase=2., me=LIGHT, own_phase=22., height=.701)):
        first, second, evade = g.response(row)
        assert 0 < first < 1 and 0 < second < 1 and 0 < evade < 1
    assert g.response(sample(me=LIGHT, own_phase=5.)) == NO_HINT


def test_takeoff_alone_never_predicts_a_jump_heavy_and_preserves_close_counterplay():
    assert g.response(sample(1.6, TAKEOFF, 7., me=IDLE)) == NO_HINT
    assert g.response(sample(6.178, TAKEOFF, 5., me=IDLE, enemy_speed=.11)) == NO_HINT
    assert g.response(sample(4.207, TAKEOFF, 7.5, me=IDLE))[1:] == (0., 0.)
    for foe in (884040000, 884040001, RUN_H):
        assert g.response(sample(5.2, foe, 7., me=IDLE, height=0.)) == NO_HINT


def test_tip_light_in_recovery_or_while_advancing_but_not_retreating():
    for d in (3.892, 3.949):
        row = sample(d, LIGHT, 8., me=LIGHT, own_phase=21.5, height=0.)
        assert old.coverage(row) == (0.,)*4
        assert g.response(row)[2] > 0
    assert g.response(sample(4.106, LIGHT, 8., height=0., our_speed=.081))[2] > 0
    assert g.response(sample(3.6, LIGHT, 2., height=0.))[2] == 0
    for kwargs in (dict(d=4.4), dict(our_speed=-.12), dict(enemy_speed=-.16),
                   dict(phase=12.), dict(height=.24)):
        params = dict(d=3.8, enemy=LIGHT, phase=8., me=LIGHT, own_phase=22., height=0.)
        assert g.response(sample(**(params | kwargs))) == NO_HINT


@pytest.mark.parametrize('foe', [27111, 27113])
def test_escaping_roll_exit_can_deter_only_an_out_of_reach_standing_light(foe):
    def row(d, me=IDLE, phase=14.):
        return sample(d, foe, phase, me=me, height=0., enemy_speed=-.11)
    first, second, evade = g.response(row(4.4))
    assert 0 < first < 1 and second == evade == 0
    assert g.response(row(1.3)) == g.response(row(4.4, RUN)) == NO_HINT
    assert g.response(row(4.4, phase=3.)) == g.response(row(4.4, phase=24.)) == NO_HINT


def test_response_contract_preserves_v13_context_and_never_reads_following_rows(monkeypatch):
    before, after = old.coverage_contract(), g.response_contract()
    assert before['source'] == 'b5aa90ccadf21289f9868b56526f2ce7e92b13bc409a417bd6ce73b0e8f76a81'
    assert after['version'] == 'mirror_ground30_v14' and after['source'] != before['source']
    assert after['base'] == before['base']
    samples = [sample(), sample(6.6, IDLE, 5., height=0.), None]

    class Clock:
        def __init__(self, schema):
            pass

        def scenes(self, obs):
            return [samples[int(index)] for index in obs[:, 0]]

    # The first 7 columns come from the shared pre-V13 adapter.
    monkeypatch.setattr(g.v12.GroundTiming, '__init__', lambda *args: None)
    monkeypatch.setattr(g.v12.GroundTiming, 'context',
                        lambda self, obs: dict(ground_advice=obs.new_zeros((len(obs), 7))))
    monkeypatch.setattr(g, 'ClockAdapter', Clock)
    monkeypatch.setattr(old, 'ClockAdapter', Clock)
    with pytest.raises(ValueError, match='contract'):
        g.GroundTiming(None, dict(ground30=dict(after, source=before['source'])))
    obs = torch.arange(3, dtype=torch.float64).reshape(-1, 1)
    original = old.GroundTiming(None, dict(ground30=before)).context(obs)['ground_advice']
    legacy = g.GroundTiming(None, dict(ground30=before)).context(obs)['ground_advice']
    model = g.GroundTiming(None, dict(ground30=after))
    current = model.context(obs)['ground_advice']
    assert current.shape == (3, 14) and current.dtype == obs.dtype
    assert torch.equal(original, legacy) and torch.equal(legacy, current[:, :11])
    assert current[0, -1] > 0 and not current[1:, -3:].any()
    for i in range(len(obs)):
        assert torch.equal(current[i:i+1], model.context(obs[i:i+1])['ground_advice'])


@pytest.mark.parametrize('stop_light', [True, False])
def test_every_wait_roll_light_heavy_mask_preserves_support_mass_and_gradients(stop_light):
    flags = torch.tensor(list(itertools.product((False, True), repeat=4)))
    masks = torch.ones((len(flags), 16), dtype=torch.bool)
    masks[:, :4] = flags
    running = torch.arange(len(flags)) % 2 == 0
    logits = torch.linspace(-2., 2., 16, dtype=torch.float64).repeat(len(flags), 1).requires_grad_()
    probs = logits.masked_fill(~masks, -torch.inf).softmax(dim=1)
    hints = probs.new_full((len(flags), 14), .21)
    hints[:, 11:] = probs.new_tensor(g.response(sample()))
    ref = old.reweight(probs, masks, hints[:, :11], running, stop_light)
    assert torch.equal(ref, g.reweight(probs, masks, hints[:, :11], running, stop_light))
    off = hints.clone()
    off[:, 11:] = 0.
    assert torch.equal(ref, g.reweight(probs, masks, off, running, stop_light))
    out = g.reweight(probs, masks, hints, running, stop_light)
    assert torch.equal(out > 0, masks)
    torch.testing.assert_close(out.sum(dim=1), torch.ones_like(out[:, 0]))
    assert torch.equal(ref[:, 4:], out[:, 4:])
    free, roll, first, second = flags.T
    assert torch.equal(ref[~free], out[~free])
    assert (out[free & roll, 1] > ref[free & roll, 1]).all()
    must_wait = free & ~roll & (first | second)
    assert (out[must_wait, 0] > ref[must_wait, 0]).all()
    assert not out[~roll, 1].any()
    for i in (2, 3):
        assert (out[free & masks[:, i], i] < ref[free & masks[:, i], i]).all()
    out[masks].log().sum().backward()
    assert torch.isfinite(logits.grad).all()
    assert (logits.grad.abs().sum(1) > 0).all() and not logits.grad[~masks].any()
