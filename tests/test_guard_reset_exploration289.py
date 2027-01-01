import itertools
import pickle

import gymnasium as gym
import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO

from test_full_tactic_policy import source, extended_schema, ENABLED_HEAVY_SOURCE, single_cpu_thread
from pvpbot2.attack_facing_gate import GUARD_ORIGIN_RULE
from pvpbot2.checkpoint import capture_rng_state
from pvpbot2.full_tactic_policy import FullTacticMaskablePolicy, migrate_full_tactic_policy
from pvpbot2.guard_reset_exploration import (
    VERSION, boost_guard_reset_logits, prepare_guard_reset_exploration,
    validate_guard_reset_exploration,
)
from pvpbot2.model_migration import parameter_hashes, optimizer_state_hashes
from pvpbot2.heavy_tap_scope import HEAVY_TAP_SCOPE
from pvpbot2.punish_light_exploration import PunishLightDistribution, compile_config
from pvpbot2.sprint_attack_distribution import SprintAttackDistribution

CONFIG = dict(version=VERSION, entry_bonus=1.5)


def prepare(source):
    migrate_full_tactic_policy(source, observation_schema=extended_schema(source),
                              source_action_semantics=ENABLED_HEAVY_SOURCE)
    return torch.zeros((2, source.observation_space.shape[0]))


def test_bonus_changes_only_guard_logit_and_preserves_gradient():
    logits = torch.randn(3, 27, requires_grad=True)
    assert boost_guard_reset_logits(logits, None) is logits
    actual = boost_guard_reset_logits(logits, CONFIG)
    expected = logits.detach().clone()
    expected[:, 22] += 1.5
    assert torch.equal(actual, expected)
    assert torch.equal(torch.autograd.grad(actual.sum(), logits)[0], torch.ones_like(logits))


def test_explicit_migration_save_restore_masks_and_policy_gradient(source, tmp_path):
    obs = prepare(source)
    masks = np.zeros((2, 27), dtype=bool)
    masks[:, [0, 1, 9, 12, 13, 14, 22]] = True
    masks[1, 22] = False
    with torch.no_grad():
        before = [d.probs.clone() for d in source.policy.get_distribution(obs, action_masks=masks).distributions]
    params, adam = parameter_hashes(source), optimizer_state_hashes(source)
    source.rollout_buffer.pos = 3
    source._last_obs = obs.numpy()
    rng = capture_rng_state()
    with pytest.raises(ValueError, match='explicit migration'):
        prepare_guard_reset_exploration(source, CONFIG)
    report = prepare_guard_reset_exploration(source, CONFIG, migrate=True)
    after_rng = capture_rng_state()
    assert rng['python'] == after_rng['python']
    assert pickle.dumps(rng['numpy']) == pickle.dumps(after_rng['numpy'])
    assert torch.equal(rng['torch_cpu'], after_rng['torch_cpu'])
    assert parameter_hashes(source) == params and optimizer_state_hashes(source) == adam
    assert source.rollout_buffer.pos == 0 and source._last_obs is None
    assert report['old_rollout_discarded']['pos'] == 3
    assert prepare_guard_reset_exploration(source, CONFIG) is None
    with torch.no_grad():
        after = [d.probs.clone() for d in source.policy.get_distribution(obs, action_masks=masks).distributions]
    assert torch.equal(before[0], after[0]) and torch.equal(before[1], after[1])
    torch.testing.assert_close((after[2][0, 10]/after[2][0, 0]).log(),
                               (before[2][0, 10]/before[2][0, 0]).log()+1.5)
    torch.testing.assert_close(after[2][1], before[2][1])
    assert after[2][1, 10] == 0
    for tactic in (1, 2):
        torch.testing.assert_close(after[2][:, tactic]/after[2][:, 0],
                                   before[2][:, tactic]/before[2][:, 0])
    actions, values, logp = source.policy(obs, action_masks=masks)
    ev, elp, entropy = source.policy.evaluate_actions(obs, actions, action_masks=masks)
    assert torch.equal(values, ev) and torch.equal(logp, elp)
    source.save(tmp_path/'guard_bonus')
    restored = MaskablePPO.load(tmp_path/'guard_bonus', device='cpu')
    assert restored.policy.guard_reset_exploration == CONFIG
    assert restored.policy_kwargs['guard_reset_exploration'] == CONFIG
    rv, rlp, rh = restored.policy.evaluate_actions(obs, actions, action_masks=masks)
    assert torch.equal(values, rv) and torch.equal(logp, rlp) and torch.equal(entropy, rh)
    assert parameter_hashes(restored) == params and optimizer_state_hashes(restored) == adam
    source.policy.save(tmp_path/'policy')
    restored_policy = FullTacticMaskablePolicy.load(tmp_path/'policy', device='cpu')
    assert restored_policy.guard_reset_exploration == CONFIG
    source.policy.optimizer.zero_grad()
    (-source.policy.evaluate_actions(obs[:1], torch.tensor([[0, 0, 10]]),
                                     action_masks=masks[:1])[1].mean()).backward()
    gradients = [p.grad for p in source.policy.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    assert any(torch.count_nonzero(g) for g in gradients)


def test_native_ppo_collects_and_updates_the_saved_bonus_distribution(source):
    obs = prepare(source)[0].numpy()
    prepare_guard_reset_exploration(source, CONFIG, migrate=True)
    class Env(gym.Env):
        observation_space = source.observation_space
        action_space = source.action_space
        def reset(self, *, seed=None, options=None):
            self.steps = 0
            return obs.copy(), {}
        def action_masks(self):
            mask = np.zeros(27, dtype=bool)
            mask[[0, 9, 12, 22] if self.steps % 2 == 0 else [1, 9, 14]] = True
            return mask
        def step(self, action):
            mask = self.action_masks()
            assert mask[action[0]] and mask[9+action[1]] and mask[12+action[2]]
            self.steps += 1
            return obs.copy(), .1 + float(action[2] == 10), self.steps == 8, False, {}
    source.set_env(Env())
    source.n_epochs = 1
    before = parameter_hashes(source)
    source.learn(total_timesteps=8)
    assert source.num_timesteps == 8 and parameter_hashes(source) != before
    assert all(np.isfinite(v) for k, v in source.logger.name_to_value.items() if k.startswith('train/'))


@pytest.fixture(scope='module')
def punish_config():
    from pvpbot2.frame_data import FrameData
    return compile_config(FrameData.load())


@pytest.mark.parametrize('punish', [False, True])
@pytest.mark.parametrize('with_roll', [False, True])
def test_forced_w_keep_onlylight_joint_probability_entropy_gradient_and_samples(punish, with_roll, punish_config):
    torch.manual_seed(289)
    logits = torch.randn(2, 27, dtype=torch.float64, requires_grad=True)
    cls = PunishLightDistribution if punish else SprintAttackDistribution
    extra = dict(punish_config=punish_config) if punish else {}
    dist = cls((9, 3, 15), attack_facing_rule=GUARD_ORIGIN_RULE,
               heavy_tap_scope=HEAVY_TAP_SCOPE, **extra)
    yes = torch.ones(2, dtype=torch.bool)
    context = dict(running=yes, locomotion=yes, sprint_held=yes)
    if punish:
        context.update(stop_light_source=yes, punish_opportunity=yes)
    dist.proba_distribution(logits).set_context(**context)
    mask = torch.zeros(2, 27, dtype=torch.bool)
    mask[:, [1, 9, 14]] = True
    if with_roll:
        mask[:, 13] = True
    dist.apply_masking(mask)
    actions = torch.tensor(list(itertools.product(range(9), range(3), range(15))))
    joint = torch.stack([dist.log_prob(a.expand(2, -1)).exp() for a in actions], dim=1)
    torch.testing.assert_close(joint.sum(1), torch.ones(2, dtype=torch.float64))
    valid = (actions[:, 0] == 1) & (actions[:, 1] == 0) & (
        (actions[:, 2] == 2) | ((actions[:, 2] == 1) & with_roll))
    assert torch.count_nonzero(joint[:, ~valid]) == 0
    exact_entropy = -(joint * joint.clamp_min(1e-100).log()).sum(1)
    torch.testing.assert_close(dist.entropy(), exact_entropy, atol=1e-12, rtol=1e-10)
    native = torch.autograd.grad(dist.entropy().sum(), logits, retain_graph=True)[0]
    exact = torch.autograd.grad(exact_entropy.sum(), logits, retain_graph=True)[0]
    torch.testing.assert_close(native, exact, atol=1e-12, rtol=1e-10)
    assert torch.equal(dist.mode(), actions[joint.argmax(1)])
    for _ in range(20):
        action = dist.sample()
        assert torch.all(action[:, 0] == 1) and torch.all(action[:, 1] == 0)
        assert torch.all((action[:, 2] == 2) | ((action[:, 2] == 1) & with_roll))
    if not with_roll:
        assert torch.equal(dist.entropy(), torch.zeros(2, dtype=torch.float64))
        assert torch.equal(dist.log_prob(torch.tensor([[1, 0, 2]]*2)), torch.zeros(2, dtype=torch.float64))


@pytest.mark.parametrize('punish', [False, True])
def test_reachable_empty_tactic_branch_is_rejected_before_sampling(punish, punish_config):
    extra = dict(punish_config=punish_config) if punish else {}
    cls = PunishLightDistribution if punish else SprintAttackDistribution
    dist = cls((9, 3, 15), attack_facing_rule=GUARD_ORIGIN_RULE, **extra)
    context = dict(running=[True], locomotion=[True], sprint_held=[True])
    if punish:
        context.update(stop_light_source=torch.tensor([True]), punish_opportunity=torch.tensor([True]))
    dist.proba_distribution(torch.zeros(1, 27)).set_context(**context)
    mask = torch.zeros(1, 27, dtype=torch.bool)
    mask[:, [2, 9, 14]] = True  # A cannot produce this running Light.
    dist.apply_masking(mask)
    for operation in (dist.sample, dist.mode, dist.entropy):
        with pytest.raises(ValueError, match='no legal tactic'):
            operation()


def test_dummy_tactic_does_not_hide_empty_direction_mask():
    dist = SprintAttackDistribution((9, 3, 15)).proba_distribution(torch.zeros(1, 27))
    mask = torch.zeros(1, 27, dtype=torch.bool)
    mask[:, [9, 14]] = True
    dist.apply_masking(mask)
    with pytest.raises(ValueError, match='no legal choice'):
        dist.sample()


@pytest.mark.parametrize('value', [{}, False, dict(version='unknown', entry_bonus=1.5),
    dict(version=VERSION, entry_bonus=True), dict(version=VERSION, entry_bonus=float('nan')),
    dict(version=VERSION, entry_bonus=-1)])
def test_invalid_guard_configuration(value):
    with pytest.raises(ValueError):
        validate_guard_reset_exploration(value)
