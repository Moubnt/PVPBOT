"""Offline checks for F27 policy calibration, gradients and probability replay."""
import itertools

import numpy as np
import pytest
import torch

from pvpbot2.animation_categories import AnimationVocabulary
from pvpbot2.frame_data import FrameData
from pvpbot2.punish_light_exploration import (
    PunishLightDistribution, compile_config, digest, validate_config,
)
from pvpbot2.space_policy import (
    OUTPUTS, VERSION, SpacePolicy, tactic_distribution, validate,
)
from pvpbot2.space_table import SpaceTable
from pvpbot2.sprint_attack_distribution import SprintAttackDistribution


def calibration():
    table = SpaceTable()
    names = list(table.feature_names)
    return dict(version=VERSION, table_sha=table.digest, feature_names=names,
                weights={key: [3.] * len(names) for key in OUTPUTS}, limit=.85)


@pytest.fixture(scope='module')
def configuration():
    cfg = compile_config(FrameData.load())
    cfg['space_fit'] = calibration()
    cfg['sha256'] = digest(cfg)
    return validate_config(cfg)


@pytest.mark.parametrize('bad', [-.1, 2.1, True, np.nan, '0', None])
def test_bounds(bad):
    with pytest.raises(ValueError):
        validate(dict(calibration(), limit=bad))


def test_matrix_and_binding(configuration):
    cfg = calibration()
    cfg['weights']['guard_reset'][3] = np.nan
    with pytest.raises(ValueError):
        validate(cfg)
    cfg = calibration()
    cfg['weights']['light'].pop()
    with pytest.raises(ValueError):
        validate(cfg)
    with pytest.raises(ValueError, match='differs'):
        SpacePolicy({}, dict(calibration(), table_sha='0' * 64))
    with pytest.raises(ValueError, match='differs'):
        SpacePolicy({}, dict(calibration(), feature_names=list(reversed(calibration()['feature_names']))))
    with pytest.raises(ValueError, match='single spatial'):
        validate_config(dict(configuration, geometry_fit={}))
    with pytest.raises(ValueError, match='contract mismatch'):
        validate_config(dict(configuration, space_fit=dict(calibration(), limit=.4)))


@pytest.mark.parametrize('guard', [False, True])
def test_redistribution_preserves_free_mass_and_gradients(guard):
    masks = torch.ones((9, 16), dtype=torch.bool)
    masks[:, 1] = False
    masks[0, 1] = True
    masks[1, 0] = False
    masks[2] = False
    masks[2, 2] = True
    masks[3, [2, 10, 12]] = False
    running = torch.tensor([False] * 7 + [True, True])
    logits = torch.linspace(-1, 1, masks.numel()).reshape(masks.shape).requires_grad_()
    alpha = torch.full((len(masks),), .98) if guard else None
    old = SprintAttackDistribution._build_tactic_categorical(logits, masks, alpha)
    prior = torch.tensor([[.8, .6, .5, -.9, -.7]] * len(masks))
    prior[4] = 0
    prior[8, [0, 3, 4]] = 0
    new = tactic_distribution(logits, masks, alpha, prior, running)
    p, q = old.probs, new.probs
    assert torch.equal(p[:5], q[:5])
    assert torch.count_nonzero(q[~masks]) == 0
    assert q[6, 10] < p[6, 10] and q[6, 2] > p[6, 2]
    torch.testing.assert_close(p[:7, 3], q[:7, 3])
    torch.testing.assert_close(p[8, [2, 10, 12]], q[8, [2, 10, 12]])
    for k in (1, 4, 5, 6, 7, 8, 9, 11, 13, 14, 15):
        torch.testing.assert_close(p[:, k], q[:, k])
    free = (0, 2, 3, 10, 12)
    torch.testing.assert_close(p[:, free].sum(1), q[:, free].sum(1))
    assert q[8, 3] > p[8, 3]
    # With only one nonzero suggestion, its odds against Wait scale by exp(bias).
    torch.testing.assert_close(q[8, 3] / q[8, 0], p[8, 3] / p[8, 0] * prior[8, 1].exp())
    new.entropy().sum().backward()
    assert torch.isfinite(logits.grad).all() and logits.grad[5:, 2].abs().sum() > 0


@pytest.mark.parametrize('guard', [None, torch.tensor([.98])])
@pytest.mark.parametrize('roll', [True, False])
@pytest.mark.parametrize('fixed', [True, False])
def test_native_sampler_and_all_joint_probabilities(configuration, guard, roll, fixed):
    dist = PunishLightDistribution([9, 3, 16], punish_config=configuration)
    flag = torch.tensor([True])
    mask = np.ones((1, 28), dtype=bool)
    if fixed:
        mask[0, :12] = False
        mask[0, [0, 9]] = True
    mask[0, 13] = roll
    logits = torch.linspace(-.9, .9, 28)[None]

    def build(delta, lazy):
        dist.lazy_conditional_inference = lazy
        dist.proba_distribution(logits)
        dist.set_context(running=flag, locomotion=~flag, sprint_held=flag, w_held_100ms=flag,
                         stop_light_source=flag, punish_opportunity=flag,
                         guard_reset_mix=guard, space_delta=delta)

    def joint(delta):
        build(delta, False)
        dist.apply_masking(mask)
        direction, sprint = (head.probs[0] for head in dist.distributions[:2])
        table = []
        for i, j in itertools.product(range(9), range(3)):
            cond = dist._tactic_for(torch.tensor([i]), torch.tensor([j]))
            table.append(direction[i] * sprint[j] * cond.probs[0])
        probs = torch.cat(table)
        torch.testing.assert_close(probs.sum(), torch.tensor(1.))
        torch.testing.assert_close(dist.entropy()[0], -torch.special.xlogy(probs, probs).sum())
        return probs

    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        baseline = joint(None)
        delta = torch.tensor([[.65, .5, .3, -.8, -.3]])
        changed = joint(delta)
        assert torch.equal(baseline, changed) == roll
        if not roll:
            build(delta, True)
            action, lp = (dist.sample_fixed_controls(mask, 0, 0)
                          if fixed else dist.sample_variable_controls(mask))
            build(delta, False)
            dist.apply_masking(mask)
            torch.testing.assert_close(lp, dist.log_prob(action))
        assert torch.equal(joint(None), baseline)


def test_only_neutral_keep_gets_first_light_prior_while_running(configuration):
    dist = PunishLightDistribution([9, 3, 16], punish_config=configuration)
    mask = np.zeros((1, 28), dtype=bool)
    mask[0, [0, 1, 9, 12, 14, 15]] = True
    flag = torch.tensor([True])
    z = torch.zeros(1, dtype=torch.long)

    def build(delta):
        dist.proba_distribution(torch.zeros(1, 28))
        dist.set_context(running=flag, locomotion=~flag, sprint_held=flag, w_held_100ms=flag,
                         stop_light_source=flag, punish_opportunity=~flag,
                         guard_reset_mix=torch.tensor([0.]), space_delta=delta)
        dist.apply_masking(mask)
        q0, q1 = (dist._tactic_for(d, z).probs for d in (z, z + 1))
        # The CPU fast path is used before applying the full marginal mask.
        for d, q in ((z, q0), (z + 1, q1)):
            selected, _ = dist._single_tactic_branch(mask, d, z)
            torch.testing.assert_close(selected.probs, q)
        return q0[0], q1[0], dist.distributions[0].probs[0]

    idle, run, dirs = build(None)
    first, moving, new_dirs = build(torch.tensor([[1., .5, .6, 0., 0.]]))
    assert first[2] > idle[2] and moving[3] > run[3] and new_dirs[1] > dirs[1]
    torch.testing.assert_close(moving[2], run[2])


def test_scene_projection_and_committed_observations():
    # Minimal append-only policy observation with the same named fields as a
    # saved v1988 trajectory. No dependency on a user's local replay archive.
    flags = ('sample_present self_valid enemy_valid position_valid facing_valid velocity_valid '
             'self_lock_observed self_locked self_stamina_raw_valid control_available control_state_observed '
             'held_keys_observed pending_observed self_frame_phase_known enemy_frame_phase_known '
             'self_animation_speed_known enemy_animation_speed_known').split()
    short = flags + ('maintenance_active pending_light pending_roll pending_heavy held_mouse_right '
                     'held_mouse_left self_age_over_1 enemy_age_over_1 self_animation_speed_over_3 '
                     'enemy_animation_speed_over_3 self_frame_phase_s_over_3 enemy_frame_phase_s_over_3 '
                     'self_toward_enemy enemy_toward_self distance_over_20 right_over_20 '
                     'relative_forward_speed_over_15 relative_right_speed_over_15 self_speed_over_15 '
                     'held_w held_a held_s held_d self_stamina_raw_fraction age_fraction').split()
    names = ['animation_history_30_' + n for n in ('sample_present', 'age_fraction',
             'self_animation_internal_id_valid', 'enemy_animation_internal_id_valid',
             'self_animation_internal_id_token', 'enemy_animation_internal_id_token')]
    tail = ('held_guard self_guard_active self_guard_reset_attack_ready held_heavy held_skill '
            'self_charge_active guard_hold_pending jump_pending').split()
    short.extend(['motion_feedback_valid', 'self_toward_enemy_speed_over_5',
                  'direction_decision_remaining_fraction'])
    base = dict(short_names=short, short_shape=[3, len(short)], config={'short_seconds': 1.5},
                long_shape=[1, 1], candidate_shape=[1, 1])
    count = len(short) * 3 + 2
    cat = dict(prefix_schema=base, prefix_dimension=count, appended_names=names,
               flat_shape=[count + len(names)], vocabulary=AnimationVocabulary((10020111, 27032000), {}).manifest())
    schema = dict(prefix_schema=cat, prefix_dimension=count + len(names), appended_names=tail,
                  flat_shape=[count + len(names) + len(tail)])
    prior = SpacePolicy(schema, calibration())
    obs = np.zeros((len(tail) + 4, schema['flat_shape'][0]), dtype=np.float32)
    offset = 2 * len(short)
    obs[:, offset:offset+len(flags)] = 1
    obs[:, count:count+len(names)] = [1, 0, 1, 1, 3, 4]
    for key, value in dict(distance_over_20=.28, self_toward_enemy=1, enemy_toward_self=1,
                           self_animation_speed_over_3=1/3, enemy_animation_speed_over_3=1/3,
                           self_stamina_raw_fraction=.8, held_s=1, self_speed_over_15=.2,
                           relative_forward_speed_over_15=.1, enemy_frame_phase_s_over_3=5/90).items():
        obs[:, offset + short.index(key)] = value
    obs[1:1+len(tail), -len(tail):] = np.eye(len(tail))
    obs[-3, offset + short.index('maintenance_active')] = 1
    obs[-2, offset + short.index('pending_light')] = 1
    obs[-1, count+4] = 1
    scenes = prior.adapter.scenes(obs)
    assert scenes == [prior.adapter.scene(row) for row in obs]
    assert not any(scenes[1:])
    s = scenes[0]
    assert s.us == 10020111 and s.enemy == 27032000
    assert s.our_speed == pytest.approx(-.1)
    assert s.enemy_speed == pytest.approx(.05) and s.enemy_f == pytest.approx(5.)
    tensor = torch.from_numpy(obs)
    values = prior(tensor)
    assert torch.equal(values[:1], prior(tensor[:1]))
    assert prior(tensor[1:2]) is None
    assert torch.count_nonzero(values[1:]) == 0
    assert float(values[0].max()) == pytest.approx(.85)
    # Measured displacement overrides the held key even if a delayed step is
    # moving the other way. 3/5 remaining on this lineage is 3 TAE frames.
    obs[0, offset + short.index('motion_feedback_valid')] = 1
    obs[0, offset + short.index('self_toward_enemy_speed_over_5')] = .3
    obs[0, offset + short.index('direction_decision_remaining_fraction')] = .6
    observed = prior.adapter.scene(obs[0])
    assert observed.our_speed == pytest.approx(.05)
    assert observed.enemy_speed == pytest.approx(-.1)
    assert observed.delay == pytest.approx(3)
