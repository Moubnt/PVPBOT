"""V16 changes tactic odds inside an existing branch, using only the current scene."""
from dataclasses import replace
from itertools import product
from math import inf, nan, tanh

import pytest
import torch

from pvpbot2 import ground30 as g, ground30_v15 as old
from pvpbot2 import punish_light_exploration as exploration
from pvpbot2.extend27_policy import Snapshot
from pvpbot2.pressure29 import PressureDistribution
from pvpbot2.space_table import IDLE, LIGHT, RUN, RUN_H, Scene


WEIGHTS = [1., .5, .25, .125, .0625, 2., 3.]
FAR = Scene(6.5, RUN, IDLE, 4., 1.)
THRUST = Scene(4., RUN, LIGHT, 3., 5.)
TAKEOFF = Scene(2., 27111, 10202000, 15., 6.)
OFF = (0., 0., 0.)


def row(scene, stamina=60., height=0.):
    return Snapshot(scene, height, frozenset()), stamina / 135., False


@pytest.mark.parametrize('bad', [None, (1.,) * 7, [1.] * 6, [1.] * 8,
                                 *[[0.] * 6 + [x] for x in (True, '1', None, nan, inf, -inf, 4.01, -4.01)]])
def test_contract_rejects_malformed_or_out_of_range_coefficients(bad):
    with pytest.raises(ValueError, match='coefficients'):
        g.timing_contract(bad)


def test_parameters_are_copied_and_bound_to_the_policy_digest():
    weights = [-4, 4., 0., 0., 0., 0., 0.]
    entry = g.timing_contract(weights)
    weights[0] = 1.
    assert entry['coefficients'][0] == -4
    assert entry['version'] == 'mirror_ground30_v16'
    parent = old.reaction_contract()
    assert parent['source'] == '9af558e73fe982ea54b42100239ea60b9e8f45a4cfafb3eb01f3fafedda0a79e'
    assert entry['base'] == parent['base'] and entry['source'] != parent['source']
    assert exploration.digest(dict(ground30=entry)) != exploration.digest(dict(ground30=g.timing_contract(weights)))
    for bad in (dict(entry, source=parent['source']), dict(entry, base='wrong'), dict(entry, extra=True)):
        with pytest.raises(ValueError, match='contract'):
            g.GroundTiming(None, dict(ground30=bad))


def test_range_projection_bounds_and_direction_symmetry():
    reach, _ = g._envelope(RUN_H)
    assert g.timing_basis(reach, -.3, .2, -.2, -1.) == (1.,) * 5
    assert g.timing_basis(reach - 2.2, .1, .2, .2, -1.) == (0.,) * 5
    a = g.timing_basis(reach - 1.2, 0., .09, -.085, .5)
    assert a == pytest.approx((.5, 0., .25, .25, .25))
    assert a == g.timing_basis(reach - 1.2, 0., .09, .085, .5)
    assert g.timing_basis(reach - 1.2, .05, 0., 0., 1.)[0] < a[0]
    assert g.timing_basis(reach - 1.2, -.05, 0., 0., 1.)[0] > a[0]
    assert g.timing(row(FAR), WEIGHTS) == pytest.approx((.40*tanh(WEIGHTS[0]), 0., 0.))
    assert g.timing(row(replace(FAR, distance=1.5)), WEIGHTS) == OFF


def test_defensive_hint_requires_the_visible_light_window():
    reach = g.distances()[0]
    start = g._table().a[LIGHT]['active'][0]
    for lead in (3., 13.):
        edge = replace(THRUST, distance=reach+.70, enemy_f=start-lead, our_speed=-.02, enemy_cos=.45)
        assert g.timing(row(edge, 10.), WEIGHTS) == pytest.approx((0., 0., .42*tanh(WEIGHTS[5])))
    assert g.timing(row(THRUST, 9.), WEIGHTS) == OFF
    for change in (dict(distance=reach+.71), dict(enemy_f=start-2.99), dict(enemy_f=-.1),
                   dict(our_speed=-.021), dict(enemy_cos=.44), dict(enemy=RUN_H), dict(us=LIGHT)):
        assert g.timing(row(replace(THRUST, **change)), WEIGHTS) == OFF


@pytest.mark.parametrize('roll', [27110, 27111, 27112, 27113])
def test_roll_attack_restraint_requires_a_near_early_takeoff(roll):
    s = replace(TAKEOFF, us=roll)
    assert g.timing(row(s), WEIGHTS) == pytest.approx((0., .38*tanh(WEIGHTS[6]), 0.))
    for change in (dict(enemy_f=6.1), dict(distance=g.distances()[0]+.01), dict(enemy=LIGHT)):
        assert g.timing(row(replace(s, **change)), WEIGHTS) == OFF


@pytest.mark.parametrize('scene', [FAR, THRUST, TAKEOFF])
def test_uncertain_or_already_committed_observations_are_neutral(scene):
    assert g.timing(None, WEIGHTS) == g.timing((None, .5, False), WEIGHTS) == OFF
    assert g.timing(row(scene), [-1.] * 7) == OFF
    assert g.timing(row(scene, height=.3), WEIGHTS) == OFF
    assert g.timing(row(scene, stamina=nan), WEIGHTS) == OFF
    for change in (dict(committed=True), dict(distance=nan), dict(enemy_f=90.), dict(our_f=-.01),
                   dict(our_cos=nan), dict(our_speed=.34), dict(enemy_speed=-.34), dict(enemy_side=nan)):
        assert g.timing(row(replace(scene, **change)), WEIGHTS) == OFF


def test_v16_appends_to_v15_without_changing_previous_observations(monkeypatch):
    examples = (row(FAR), row(THRUST), row(TAKEOFF), None)

    class Clock:
        def __init__(self, schema):
            pass

        def scenes(self, obs):
            return [examples[int(i)] for i in obs[:, 0]]

    monkeypatch.setattr(old.v12.GroundTiming, '__init__', lambda *args: None)
    monkeypatch.setattr(old.v12.GroundTiming, 'context',
                        lambda self, x: dict(ground_advice=x.expand(-1, 7)))
    monkeypatch.setattr(old, 'ClockAdapter', Clock)
    monkeypatch.setattr(g, 'ClockAdapter', Clock)
    obs = torch.arange(len(examples), dtype=torch.float64).reshape(-1, 1)
    previous = dict(ground30=old.reaction_contract())
    ref = old.GroundTiming(None, previous).context(obs)['ground_advice']
    assert torch.equal(ref, g.GroundTiming(None, previous).context(obs)['ground_advice'])
    cfg = dict(ground30=g.timing_contract(WEIGHTS))
    model = g.GroundTiming(None, cfg)
    assert model.config == cfg and model.timing_weights == tuple(WEIGHTS)
    out = model.context(obs)['ground_advice']
    assert out.shape == (len(examples), 19) and out.dtype == obs.dtype
    assert torch.equal(out[:, :16], ref)
    assert torch.equal(out[:, 16:], obs.new_tensor([g.timing(r, WEIGHTS) for r in examples]))
    for i in range(len(obs)):
        assert torch.equal(model.context(obs[i:i+1])['ground_advice'], out[i:i+1])


@pytest.mark.parametrize('stop_light', [False, True])
def test_conditional_transfers_preserve_support_and_existing_rolls(stop_light):
    # Cross every Wait/Roll/R1/R2 mask with both running states and all three hints.
    cases = list(product((False, True), repeat=5)) * 3
    flags = torch.tensor(cases)
    masks = torch.ones(len(cases), 16, dtype=torch.bool)
    masks[:, :4] = flags[:, :4]
    running = flags[:, 4]
    logits = torch.linspace(-1., 1., 16, dtype=torch.float64).repeat(len(cases), 1).requires_grad_()
    p = logits.masked_fill(~masks, -torch.inf).softmax(1)
    hints = p.new_full((len(cases), 19), .13)
    hints[:, 16:] = 0.
    ref = old.reweight(p, masks, hints[:, :16], running, stop_light)
    assert torch.equal(ref, g.reweight(p, masks, hints[:, :16], running, stop_light))
    assert torch.equal(ref, g.reweight(p, masks, hints, running, stop_light))
    expected = ref.detach().clone()
    for i, (wait, dodge, light, heavy, run) in enumerate(cases):
        kind = i // 32
        hints[i, 16+kind] = .30
        allowed = (run and heavy, not run and light, run and heavy and dodge)
        if wait and allowed[kind]:
            src, dst = ((3, 0), (2, 0), (3, 1))[kind]
            moved = expected[i, src] * .30
            expected[i, dst] += moved
            expected[i, src] -= moved
    result = g.reweight(p, masks, hints, running, stop_light)
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(result.sum(1), torch.ones_like(result[:, 0]))
    assert torch.equal(result > 0, masks) and (result[:, 1] >= ref[:, 1]).all()
    assert torch.equal(result[:, 4:], ref[:, 4:])
    result[masks].log().sum().backward()
    assert torch.isfinite(logits.grad).all() and not logits.grad[~masks].any()
    assert (logits.grad.abs().sum(1) > 0).all()


def test_direction_and_sprint_distribution_are_invariant_to_the_new_hint():
    cfg = dict(version=exploration.VERSION, source_ids=sorted(exploration.SOURCE_IDS),
               first_light_id=LIGHT, stop_s=1/30, own_playback_speed=1., input_delay_bounds=[.015, .075],
               light_boost=2., neutral_boost=1., windows={}, ground30=g.timing_contract(WEIGHTS))
    cfg['sha256'] = exploration.digest(cfg)
    logits = torch.linspace(-1., 1., 28).repeat(3, 1)
    run = torch.tensor([True, True, False])
    flags = torch.zeros_like(run)
    masks = torch.ones_like(logits, dtype=torch.bool)
    masks[0, 13] = False
    masks[1, 6] = False
    hints = logits.new_zeros((3, 19))
    hints[:, 16:] = logits.new_tensor([g.timing(row(s), WEIGHTS) for s in (FAR, THRUST, TAKEOFF)])

    def make(advice):
        policy = PressureDistribution((9, 3, 16), punish_config=cfg).proba_distribution(logits)
        policy.set_context(running=run, locomotion=run, sprint_held=run, stop_light_source=flags,
                           punish_opportunity=flags, space_delta=logits.new_zeros((3, 8)),
                           ground_advice=advice)
        policy.apply_masking(masks)
        return [d.probs for d in policy.distributions]

    before, after = make(hints[:, :16]), make(hints)
    for part in (0, 1):
        assert torch.equal(before[part], after[part])
    assert after[2][0, 0] > before[2][0, 0]
    assert after[2][1, 1] > before[2][1, 1]
    assert after[2][2, 0] > before[2][2, 0]
    cfg['ground30']['coefficients'][0] = .75
    with pytest.raises(ValueError, match='contract'):
        make(hints)
