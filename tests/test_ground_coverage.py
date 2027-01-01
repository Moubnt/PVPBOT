"""V13 decision-time reach and evasion hints. All inputs are synthetic."""
import pytest
import torch

from pvpbot2 import ground30 as g, ground30_v12 as old
from pvpbot2.extend27_policy import Snapshot
from pvpbot2.space_table import IDLE, LIGHT, RUN, RUN_H, Scene


def sample(d, foe=IDLE, f=0., *, me=IDLE, height=0., energy=.8, **motion):
    scene = Scene(d, me, foe, 4., f, **motion)
    return Snapshot(scene, height, frozenset()), energy, False


def test_coverage_is_opt_in_and_builds_on_reach(monkeypatch):
    # Isolate the wrapper from the policy checkpoint and its full feature schema.
    parent, current = old.reach_contract(), g.coverage_contract()
    assert current['version'] == 'mirror_ground30_v13'
    assert current['base'] == parent['base'] and current['source'] != parent['source']
    seen = []

    def init(self, schema, config):
        seen.append(config)

    def context(self, obs):
        return {'ground_advice': obs.new_zeros(len(obs), 7)}

    class Clock:
        def __init__(self, schema):
            pass

        def scenes(self, obs):
            return [sample(d, RUN_H, 9.) for d in obs[:, 0].tolist()]

    monkeypatch.setattr(old.GroundTiming, '__init__', init)
    monkeypatch.setattr(old.GroundTiming, 'context', context)
    monkeypatch.setattr(g, 'ClockAdapter', Clock)
    legacy = g.GroundTiming(None, {'ground30': parent})
    cfg = {'ground30': current}
    model = g.GroundTiming(None, cfg)
    assert model.config == cfg and seen[-1]['ground30'] == parent
    assert seen[-1]['sha256'] == g.digest(seen[-1])
    with pytest.raises(ValueError, match='contract'):
        g.GroundTiming(None, {'ground30': dict(current, source='0'*64)})
    obs = torch.tensor([[4.627], [8.]], dtype=torch.float64)
    prior = legacy.context(obs)['ground_advice']
    result = model.context(obs)['ground_advice']
    assert result.shape == (2, 11) and result.dtype == obs.dtype
    assert torch.equal(prior, result[:, :7])
    assert result[0, -1] > 0 and result[1, -1] == 0
    # A later observation in the same tensor cannot change the current decision.
    assert torch.equal(result[:1], model.context(obs[:1])['ground_advice'])


def test_diagonal_shortfall_preserves_in_range_chase_and_roll_catch():
    far = g.coverage(sample(6.60, me=RUN, our_cos=.707, our_speed=.12))
    assert .95 < far[0] < 1 and .95 < far[1] < 1 and far[2:] == (0., 0.)
    assert g.coverage(sample(6.60, RUN, enemy_side=.16))[0] == far[0]
    assert g.coverage(sample(6.60, RUN, enemy_speed=.11))[0] == 0
    assert g.coverage(sample(5.9, me=RUN, enemy_speed=-.09))[0] == 0
    assert not any(g.coverage(sample(3.6, me=RUN)))
    assert not any(g.coverage(sample(1.2, 27111, 6., me=RUN, enemy_speed=-.13)))
    assert g.coverage(sample(6.60))[2] > 0
    heavy, light, jump, evade = g.coverage(sample(5., 27111, 6., enemy_speed=-.13))
    assert jump > 0 and heavy == light == evade == 0


@pytest.mark.parametrize('foe,phase,distance', [(RUN_H, 9., 4.627), (LIGHT, 4.5, 3.79)])
def test_only_visible_current_threat_can_prompt_roll(foe, phase, distance):
    advice = g.coverage(sample(distance, foe, phase))
    assert advice[:3] == (0., 0., 0.) and 0 < advice[3] < 1
    for row in (None, sample(distance, RUN, phase, enemy_speed=.12),
                sample(distance, foe, 0.), sample(distance, foe, 17.),
                sample(8., foe, phase), sample(distance, foe, phase, energy=.01),
                sample(distance, foe, phase, committed=True),
                sample(distance, foe, phase, height=.25),
                sample(distance, foe, phase, me=5304),
                sample(distance, foe, float('nan'))):
        assert g.coverage(row)[3] == 0


def test_retreat_and_turn_change_light_threat():
    straight = g.coverage(sample(3.79, LIGHT, 4.5))[-1]
    assert 0 < g.coverage(sample(3.79, LIGHT, 4.5, enemy_cos=.21))[-1] < straight
    assert g.coverage(sample(3.79, LIGHT, 4.5, our_speed=-.12))[-1] == 0


@pytest.mark.parametrize('stop_light', [False, True])
def test_v13_masks_mass_and_gradients(stop_light):
    logits = torch.linspace(-.8, .8, 16, dtype=torch.float64).repeat(6, 1).requires_grad_()
    masks = torch.ones_like(logits, dtype=torch.bool)
    masks[2, 1] = False  # No roll on this conditional branch, even with a threat.
    masks[3, 0] = False  # Committed branch.
    masks[4, [2, 3, 12]] = False
    probs = logits.masked_fill(~masks, -torch.inf).softmax(1)
    run = torch.tensor([True, False, False, False, True, False])
    far = g.coverage(sample(6.6))
    hit = g.coverage(sample(4.627, RUN_H, 9.))
    advice = probs.new_zeros((len(run), 11))
    advice[:, 7:] = probs.new_tensor([far, far, hit, hit, far, hit])
    result = g.reweight(probs, masks, advice, run, stop_light)
    assert torch.equal(result > 0, masks)
    torch.testing.assert_close(result.sum(1), torch.ones_like(result[:, 0]))
    assert torch.equal(result[2:5], probs[2:5])
    assert torch.equal(result[:, 4:12], probs[:, 4:12])
    assert result[0, 3] < probs[0, 3] and result[0, 12] == probs[0, 12]
    assert bool(result[0, 2] < probs[0, 2]) == stop_light
    assert result[1, 3] == probs[1, 3] and result[1, 12] < probs[1, 12]
    assert result[1, 2] < probs[1, 2]
    assert result[5, 1] > probs[5, 1] and (result[5, [0, 2, 3]] < probs[5, [0, 2, 3]]).all()
    result[torch.arange(6), [3, 12, 2, 1, 0, 1]].log().sum().backward()
    assert torch.isfinite(logits.grad).all() and (logits.grad.abs().sum(1) > 0).all()
    assert not logits.grad[~masks].any()


@pytest.mark.parametrize('width', [4, 5, 7])
@pytest.mark.parametrize('stop_light', [False, True])
def test_legacy_reweight_is_exact(width, stop_light):
    masks = torch.ones(3, 16, dtype=torch.bool)
    masks[1:, 1] = False
    probs = masks.float() / masks.sum(1, keepdim=True)
    running = torch.tensor([False, True, False])
    hints = torch.full((3, width), .4)
    args = (probs, masks, hints, running, stop_light)
    legacy = old.reweight(*args)
    assert torch.equal(g.reweight(*args), legacy)
    if width == 7:
        no_extra = torch.cat([hints, hints.new_zeros((3, 4))], 1)
        assert torch.equal(g.reweight(probs, masks, no_extra, running, stop_light), legacy)
