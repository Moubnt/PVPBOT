import gymnasium as gym
import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO

from test_full_tactic_policy import source, extended_schema, ENABLED_HEAVY_SOURCE, single_cpu_thread
from pvpbot2.full_tactic_policy import migrate_full_tactic_policy
from pvpbot2.direction_exploration import apply_direction_entropy_override, validate_direction_entropy_override
from pvpbot2.model_migration import parameter_hashes, optimizer_state_hashes


def prepare(source):
    migrate_full_tactic_policy(source, observation_schema=extended_schema(source),
                              source_action_semantics=ENABLED_HEAVY_SOURCE)
    return torch.zeros((2, source.observation_space.shape[0]))


def test_only_direction_exploration_gradient_changes_with_serialization(source, tmp_path):
    obs = prepare(source)
    mask = np.ones((2, 27), dtype=bool)
    mask[:, [1, 4]] = False
    actions = torch.tensor([[0, 0, 0], [3, 1, 1]])
    values, logp, entropy = source.policy.evaluate_actions(obs, actions, action_masks=mask)
    direction_entropy = source.policy.action_dist.distributions[0].entropy()
    parameters, optimizer = parameter_hashes(source), optimizer_state_hashes(source)
    rng = torch.get_rng_state()
    before = source.policy(obs, action_masks=mask)
    torch.set_rng_state(rng)
    apply_direction_entropy_override(source, 3.)
    after = source.policy(obs, action_masks=mask)
    assert all(torch.equal(a, b) for a, b in zip(before, after))
    v2, lp2, e2 = source.policy.evaluate_actions(obs, actions, action_masks=mask)
    assert torch.equal(values, v2) and torch.equal(logp, lp2)
    assert torch.allclose(e2, entropy + 2 * direction_entropy)
    extra = torch.autograd.grad((e2 - entropy).sum(), source.policy.action_net.bias, retain_graph=True)[0]
    expected = torch.autograd.grad((2 * direction_entropy).sum(), source.policy.action_net.bias)[0]
    assert torch.allclose(extra, expected, atol=1e-6)
    assert torch.allclose(extra[9:], torch.zeros_like(extra[9:]), atol=1e-6)
    assert parameter_hashes(source) == parameters and optimizer_state_hashes(source) == optimizer
    source.save(tmp_path / 'weighted')
    restored = MaskablePPO.load(tmp_path / 'weighted', device='cpu')
    assert restored.policy.direction_entropy_multiplier == 3.
    assert restored.policy_kwargs['direction_entropy_multiplier'] == 3.
    vr, lr, er = restored.policy.evaluate_actions(obs, actions, action_masks=mask)
    assert torch.equal(vr, v2) and torch.equal(lr, lp2) and torch.equal(er, e2)


def test_unique_direction_has_no_extra_exploration_gradient(source):
    obs = prepare(source)
    mask = np.ones((2, 27), dtype=bool)
    mask[:, :9] = False
    mask[:, 3] = True
    actions = torch.tensor([[3, 0, 0], [3, 1, 1]])
    entropy = source.policy.evaluate_actions(obs, actions, action_masks=mask)[2]
    apply_direction_entropy_override(source, 3.)
    weighted = source.policy.evaluate_actions(obs, actions, action_masks=mask)[2]
    assert torch.equal(entropy, weighted)
    grad = torch.autograd.grad((weighted - entropy).sum(), source.policy.action_net.bias)[0]
    assert torch.allclose(grad, torch.zeros_like(grad), atol=1e-6)


def test_native_ppo_consumes_weighted_exploration_objective(source):
    obs = prepare(source)[0].numpy()
    apply_direction_entropy_override(source, 3.)
    mask = np.zeros(27, dtype=bool)
    mask[[3, 6, 7, 9, 12]] = True
    class Env(gym.Env):
        observation_space = source.observation_space
        action_space = source.action_space
        def reset(self, *, seed=None, options=None):
            self.steps = 0
            return obs.copy(), {}
        def step(self, action):
            self.steps += 1
            return obs.copy(), 0., self.steps == 8, False, {}
        def action_masks(self):
            return mask.copy()
    source.set_env(Env())
    source.n_epochs = 1
    with torch.no_grad():
        expected = source.policy.evaluate_actions(torch.from_numpy(obs[None]),
            torch.tensor([[3, 0, 0]]), action_masks=mask[None])[2].item()
    source.learn(total_timesteps=8)
    assert source.logger.name_to_value['train/entropy_loss'] == pytest.approx(-expected, abs=1e-6)


@pytest.mark.parametrize('value', [False, 0, -1, 9, float('nan'), float('inf')])
def test_invalid_values(value):
    with pytest.raises(ValueError):
        validate_direction_entropy_override('train', value)


def test_evaluation_cannot_override():
    assert validate_direction_entropy_override('evaluate', None) is None
    with pytest.raises(ValueError):
        validate_direction_entropy_override('evaluate', 3.)
