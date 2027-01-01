import gymnasium as gym
import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import DummyVecEnv

from pvpbot2.defense_cadence import DefenseCadence
from pvpbot2.model_migration import make_defense_normalization, migrate_appended_observations


def test_continuous_tactical_choice_and_sprint_keep_between_movement_decisions():
    cadence = DefenseCadence(.25, .6)
    mask = np.ones(16, dtype=bool)
    cadence.consume((5, 1, 0), 10.)
    for index in range(1, 5):
        now = 10 + index*.05
        actual = cadence.mask(mask, now)
        assert np.flatnonzero(actual[:9]).tolist() == [5]
        assert actual[9:12].tolist() == [True, False, False]
        assert actual[12:].all()  # Every 50ms, independently choose a real tactic.
        cadence.consume((5, 0, index % 2), now)
    assert cadence.mask(mask, 10.25)[:9].all()
    assert cadence.mask(mask, 10.6)[9:12].all()
    assert cadence.features(10.6, control_available=False)[2:] == [0., 0.]


def test_deferred_stationary_hold_does_not_invent_a_physical_hold_deadline():
    cadence = DefenseCadence(.25, 1.4, sprint_mode="hold_dwell")
    empty = dict(enabled=True, held=[], pending={})
    cadence.observe_input(10., empty, control_available=True, confirmed_at=10.001)
    cadence.consume((0, 1, 0), 10.)
    assert cadence.deadlines[1] is None and not cadence._hold_requested
    cadence.observe_input(10.05, empty, control_available=True, confirmed_at=10.051)
    assert cadence.available(1, 10.05)
    cadence.observe_input(10.25, empty, control_available=True, confirmed_at=10.251)
    cadence.consume((1, 1, 0), 10.25)
    assert cadence._hold_requested and cadence.deadlines[1] == 11.65


def test_release_none_at_next_direction_choice_and_reset_discard_previous_latch():
    cadence = DefenseCadence(.25, .6)
    cadence.consume((5, 1, 0), 10.)
    with pytest.raises(ValueError):
        cadence.consume((0, 0, 0), 10.05)
    with pytest.raises(ValueError):
        cadence.consume((5, 2, 0), 10.05)
    cadence.consume((0, 0, 0), 10.25)
    assert np.flatnonzero(cadence.mask(np.ones(16), 10.3)[:9]).tolist() == [0]
    cadence.reset()
    assert cadence.mask(np.ones(16), 11).all()
    assert cadence.features(11., control_available=True) == [0., 0., 1., 1.]


def test_disabled_cadence_leaves_old_observation_and_actions_intact():
    cadence = DefenseCadence()
    mask = np.array([True, False]*8)
    assert np.array_equal(cadence.mask(mask, 0), mask)
    assert cadence.features(0, control_available=True) == []
    with pytest.raises(ValueError):
        DefenseCadence(.25, 0)


def test_turn_guard_direction_every_step_does_not_conflict_with_sprint_dwell():
    cadence = DefenseCadence(.05, 1.4, sprint_mode="hold_dwell", direction_each_step=True)
    state = dict(enabled=True, held=["s", "space"], pending={})
    cadence.observe_input(1., state, control_available=True, confirmed_at=1.001)
    cadence.consume((3, 0, 0), 1.)
    cadence.observe_input(1.049, state, control_available=True, confirmed_at=1.05)
    mask = cadence.mask(np.ones(16, dtype=bool), 1.049)
    assert mask[:9].all() and mask[9:12].tolist() == [True, False, False]
    cadence.consume((0, 0, 0), 1.049)
    assert cadence.features(1.049, control_available=True)[::2] == [0., 1.]


def test_retreat_reference_maintains_direction_while_sprint_choice_is_closed():
    from scripts.train_live import baseline_action
    cadence = DefenseCadence(.25, .6)
    base = np.ones(16, dtype=bool)
    rng = np.random.default_rng(7)
    for index in range(15):
        now = index*.05
        action, logp, _ = baseline_action('retreat', cadence.mask(base, now), rng,
            elapsed=now, next_roll_at=0., rhythm_period=.8, rhythm_jitter=.1)
        assert action[0] == 3
        assert action[2] == 0 and logp == 0.
        cadence.consume(action, now)


class ShapeEnv(gym.Env):
    def __init__(self, n):
        self.observation_space = gym.spaces.Box(-1, 1, (n,), np.float32)
        self.action_space = gym.spaces.MultiDiscrete([9, 3, 4])

    def reset(self, **kwargs):
        raise AssertionError("migration cannot open a game or reset")


def test_cadence_columns_preserve_native_policy_value_and_adam_prefix():
    torch.set_num_threads(1)
    env = DummyVecEnv([lambda: ShapeEnv(8)])
    model = MaskablePPO('MlpPolicy', env, device='cpu', n_steps=8, batch_size=4)
    model.env = None
    # A transport fixture: nonzero Adam state, not claimed as learning evidence.
    for p in model.policy.parameters():
        model.policy.optimizer.state[p] = dict(step=torch.tensor(7.), exp_avg=torch.ones_like(p)*.2,
                                               exp_avg_sq=torch.ones_like(p)*.3)
    optimizer = model.policy.optimizer
    x = torch.randn(4, 8).clamp(-1, 1)
    mask = np.ones((4, 16), dtype=bool)
    before = model.policy(x, deterministic=True, action_masks=mask)
    old = dict(kind='fixed', schema=dict(schema='test_existing_prefix', flat_shape=[8]))
    new = make_defense_normalization(old, old_dimension=8)
    target = DummyVecEnv([lambda: ShapeEnv(12)])
    result = migrate_appended_observations(model, target, old_normalization=old, new_normalization=new)
    after = model.policy(torch.cat((x, torch.rand(4, 4)), 1), deterministic=True, action_masks=mask)
    for a, b in zip(before, after):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-6)
    assert model.policy.optimizer is optimizer
    for branch in ('policy_net', 'value_net'):
        p = getattr(model.policy.mlp_extractor, branch)[0].weight
        state = optimizer.state[p]
        assert (state['exp_avg'][:, :8] == .2).all()
        assert not state['exp_avg'][:, 8:].count_nonzero()
    assert not result['training_performed']
