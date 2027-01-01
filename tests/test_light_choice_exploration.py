import gymnasium as gym
import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO

from test_full_tactic_policy import source, extended_schema, ENABLED_HEAVY_SOURCE, single_cpu_thread
from pvpbot2.full_tactic_policy import migrate_full_tactic_policy
from pvpbot2.light_choice_exploration import (
    configure_light_choice_exploration, temper_light_logits, validate_light_choice_exploration,
)
from pvpbot2.model_migration import parameter_hashes, optimizer_state_hashes

CONFIG = dict(temperature=4., offset=-1.)


def test_followup_adjustment_preserves_every_other_row_and_choice():
    raw=torch.arange(81,dtype=torch.float32).reshape(3,27).requires_grad_()
    ordinary=dict(temperature=2.,offset=0.,scope='all_light_readouts_v1')
    config=validate_light_choice_exploration(dict(ordinary,followup=dict(temperature=2.,offset=-4.)))
    result=temper_light_logits(raw,config,torch.tensor([True,False,True]))
    original=temper_light_logits(raw,ordinary)
    delta=(result-original).detach()
    assert torch.equal(delta[:,14],torch.tensor([-4.,0.,-4.]))
    assert not delta[:,:14].any() and not delta[:,15:].any()
    result.sum().backward()
    assert torch.isfinite(raw.grad).all()
    with pytest.raises(ValueError,match='context'):
        temper_light_logits(raw,config)


def prepare(source):
    migrate_full_tactic_policy(source, observation_schema=extended_schema(source),
                              source_action_semantics=ENABLED_HEAVY_SOURCE)
    return torch.zeros((2, source.observation_space.shape[0]))


def test_tempering_is_relative_only_differentiable_and_has_no_probability_floor():
    x = torch.zeros((3, 27), requires_grad=True)
    with torch.no_grad():
        x[:, 12] = torch.tensor([12., -5., 17.])
        x[:, 14] = x[:, 12] + torch.tensor([2.75, -5.8, -1000.])
    assert temper_light_logits(x, None) is x
    assert temper_light_logits(x, dict(temperature=1., offset=0.)) is x
    y = temper_light_logits(x, CONFIG)
    assert torch.equal(y[:, :14], x[:, :14]) and torch.equal(y[:, 15:], x[:, 15:])
    assert torch.allclose(y[:, 14]-y[:, 12], torch.tensor([-.3125, -2.45, -251.]))
    grad = torch.autograd.grad(y[:, 14].sum(), x)[0]
    assert torch.all(grad[:, 14] == .25) and torch.all(grad[:, 12] == .75)
    assert torch.count_nonzero(grad) == 6


def test_policy_masks_roll_none_odds_logp_and_save_restore(source, tmp_path):
    obs = prepare(source)
    mask = np.zeros((2, 27), dtype=bool)
    mask[:, [0, 1, 9, 12, 13, 14]] = True
    with torch.no_grad():
        before_dist = source.policy.get_distribution(obs, action_masks=mask)
        before = [d.probs.clone() for d in before_dist.distributions]
    parameters, adam = parameter_hashes(source), optimizer_state_hashes(source)
    configure_light_choice_exploration(source, CONFIG)
    assert parameter_hashes(source) == parameters and optimizer_state_hashes(source) == adam
    with torch.no_grad():
        after_dist = source.policy.get_distribution(obs, action_masks=mask)
        after = [d.probs.clone() for d in after_dist.distributions]
    assert torch.equal(before[0], after[0]) and torch.equal(before[1], after[1])
    assert torch.allclose(after[2][:, 1]/after[2][:, 0], before[2][:, 1]/before[2][:, 0])
    before_odds = torch.log(before[2][:, 2]/before[2][:, 0])
    assert torch.allclose(torch.log(after[2][:, 2]/after[2][:, 0]), before_odds/4-1, atol=1e-5)
    sampled, value, logp = source.policy(obs, action_masks=mask)
    v2, lp2, _ = source.policy.evaluate_actions(obs, sampled, action_masks=mask)
    assert torch.equal(value, v2) and torch.equal(logp, lp2)
    source.save(tmp_path/'tempered')
    restored = MaskablePPO.load(tmp_path/'tempered', device='cpu')
    assert restored.policy.light_choice_exploration == CONFIG
    assert restored.policy_kwargs['light_choice_exploration'] == CONFIG
    vr, lr, _ = restored.policy.evaluate_actions(obs, sampled, action_masks=mask)
    assert torch.equal(vr, value) and torch.equal(lr, logp)
    # Defense-only mask yields exactly the old probabilities: no Light mass.
    mask[:, 14] = False
    with torch.no_grad():
        conditioned = [d.probs.clone() for d in source.policy.get_distribution(obs, action_masks=mask).distributions]
        configure_light_choice_exploration(source, None)
        original = [d.probs.clone() for d in source.policy.get_distribution(obs, action_masks=mask).distributions]
    assert all(torch.equal(a, b) for a, b in zip(conditioned, original))


def test_native_ppo_uses_tempered_policy_for_sampling_and_update(source):
    obs = prepare(source)[0].numpy()
    configure_light_choice_exploration(source, CONFIG)
    mask = np.zeros(27, dtype=bool)
    mask[[0, 9, 12, 14]] = True
    class Env(gym.Env):
        observation_space = source.observation_space
        action_space = source.action_space
        def reset(self, *, seed=None, options=None):
            self.steps = 0
            return obs.copy(), {}
        def step(self, action):
            self.steps += 1
            return obs.copy(), float(action[2] == 2), self.steps == 8, False, {}
        def action_masks(self):
            return mask.copy()
    source.set_env(Env())
    source.n_epochs = 1
    before = parameter_hashes(source)
    source.learn(total_timesteps=8)
    assert source.num_timesteps == 8 and parameter_hashes(source) != before
    assert all(np.isfinite(v) for k, v in source.logger.name_to_value.items() if k.startswith('train/'))


@pytest.mark.parametrize('value', [False, {}, {'temperature': 4}, {'temperature': True, 'offset': 0},
    {'temperature': 0, 'offset': 0}, {'temperature': 9, 'offset': 0},
    {'temperature': 4, 'offset': float('nan')}, {'temperature': 4, 'offset': -5}])
def test_invalid_configuration(value):
    with pytest.raises(ValueError):
        validate_light_choice_exploration(value)
