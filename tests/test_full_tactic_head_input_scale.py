"""Synthetic forward/gradient/serialization migration checks; no optimizer steps."""
from copy import deepcopy
import pickle

import gymnasium as gym
import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO

from pvpbot2.checkpoint import capture_rng_state
from pvpbot2.full_tactic_policy import (
    FullTacticMaskablePolicy, HEAD_LAYOUT_V2, SPRINT_ONLY_RESIDUAL_V1,
    TACTIC_ONLY_RESIDUAL_V1, make_full_tactic_schema, migrate_full_tactic_head_input_scale,
)
from pvpbot2.frozen_inference import frozen_rollout_policy
from pvpbot2.model_migration import optimizer_state_hashes, parameter_hashes
from test_sprint_attack_distribution import _schema


@pytest.fixture
def model(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    def no_step(*args, **kwargs):
        raise AssertionError('This test must not train or call optimizer.step')
    monkeypatch.setattr(torch.optim.Adam, 'step', no_step)
    prefix = _schema()
    schema = make_full_tactic_schema(prefix, ['self_w_held_100ms', 'buff_valid'])
    class Env(gym.Env):
        observation_space = gym.spaces.Box(-1, 1, (8435,), dtype=np.float32)
        action_space = gym.spaces.MultiDiscrete([9, 3, 15])
    result = MaskablePPO(FullTacticMaskablePolicy, Env(), device='cpu', n_steps=8, batch_size=8,
        policy_kwargs=dict(net_arch=dict(pi=[8, 8], vf=[8, 8]),
            animation_category_schema=prefix, defense_semantic_schema=prefix['prefix_schema'],
            defense_turn_schema=prefix['prefix_schema'], full_tactic_schema=schema,
            full_tactic_head_layout=HEAD_LAYOUT_V2, tactic_only_residual_version=TACTIC_ONLY_RESIDUAL_V1,
            sprint_only_residual_version=SPRINT_ONLY_RESIDUAL_V1))
    # Explicit synthetic moments, no data collection or optimizer initialization step.
    for parameter in result.policy.parameters():
        result.policy.optimizer.state[parameter] = dict(step=torch.tensor(7.),
            exp_avg=torch.full_like(parameter, .125), exp_avg_sq=torch.full_like(parameter, .25))
    with torch.no_grad():
        result.policy.mlp_extractor.semantic_policy[-1].weight.fill_(100.)
        result.policy.tactic_only_residual.net[-1].weight.fill_(.02)
        result.policy.sprint_only_residual.net[-1].weight.fill_(.03)
    result.save(tmp_path/'unscaled')
    # No saved new-scale keyword: old archives use the constructor default.
    assert 'full_tactic_head_input_scale' not in result.policy_kwargs
    return MaskablePPO.load(tmp_path/'unscaled', device='cpu', env=None)


def cases(model):
    obs = torch.zeros(4, 8435)
    obs[:, 0] = torch.tensor([0., .2, .5, 1.])
    obs[:, -1] = torch.tensor([0., 1., 0., 1.])
    masks = np.ones((4, 27), bool)
    masks[0, :] = False
    masks[0, [0, 9, 12]] = True
    masks[2, [13, 16, 17, 20]] = False
    actions = torch.tensor([[0, 0, 0], [1, 0, 6], [2, 0, 7], [0, 0, 2]])
    return obs, masks, actions


def outputs(policy, obs, masks, actions):
    with torch.no_grad():
        policy._set_sprint_attack_context(obs)
        raw = policy.action_logits_from_latent(policy.mlp_extractor.forward_actor(obs))
        value, lp, entropy = policy.evaluate_actions(obs, actions, action_masks=masks)
    return raw.clone(), value.clone(), lp.clone(), entropy.clone()


def test_scale_preserves_forward_other_state_rng_and_roundtrip(model, tmp_path):
    obs, masks, actions = cases(model)
    expected = outputs(model.policy, obs, masks, actions)
    old_params = dict(model.policy.named_parameters())
    before, adam = parameter_hashes(model), optimizer_state_hashes(model)
    old_weights = {n: p.detach().clone() for n, p in old_params.items() if n in ('action_net.weight', 'action_net.weight_extra')}
    native_optimizer = model.policy.optimizer
    model.rollout_buffer.pos, model.rollout_buffer.full = 8, True
    model._last_obs = np.zeros((1, 8435), np.float32)
    rng = capture_rng_state()
    report = migrate_full_tactic_head_input_scale(model, evidence_source='synthetic forward/gradient fixture')
    after_rng = capture_rng_state()
    assert rng['python'] == after_rng['python']
    assert pickle.dumps(rng['numpy']) == pickle.dumps(after_rng['numpy'])
    assert torch.equal(rng['torch_cpu'], after_rng['torch_cpu'])
    assert model.policy.optimizer is native_optimizer
    assert not report['optimizer_trajectory_preserved'] and not report['training_performed']
    assert model.policy_kwargs['full_tactic_head_input_scale'] == 512.
    assert model.policy.action_net.input_scale == 512.
    after, adam_after = parameter_hashes(model), optimizer_state_hashes(model)
    assert adam_after['groups'] == adam['groups']
    for name, parameter in model.policy.named_parameters():
        assert parameter is old_params[name]
        if name in old_weights:
            torch.testing.assert_close(parameter, old_weights[name]*512, rtol=0, atol=0)
            assert parameter not in model.policy.optimizer.state
        else:
            assert after[name] == before[name]
            assert adam_after['state'].get(name) == adam['state'].get(name)
    assert model.rollout_buffer.pos == 0 and not model.rollout_buffer.full and model._last_obs is None
    for received, old in zip(outputs(model.policy, obs, masks, actions), expected):
        torch.testing.assert_close(received, old, rtol=0, atol=0)
    model.save(tmp_path/'scaled')
    loaded = MaskablePPO.load(tmp_path/'scaled', device='cpu', env=None)
    assert parameter_hashes(loaded) == after
    assert optimizer_state_hashes(loaded) == adam_after
    assert loaded.full_tactic_head_input_scale_migration == report
    frozen, _ = frozen_rollout_policy(loaded, device='cpu')
    for policy in (loaded.policy, frozen):
        assert policy.action_net.input_scale == 512.
        for received, old in zip(outputs(policy, obs, masks, actions), expected):
            torch.testing.assert_close(received, old, rtol=0, atol=0)
    # The standalone native policy format also carries the constructor scale.
    loaded.policy.save(tmp_path/'policy')
    policy = FullTacticMaskablePolicy.load(tmp_path/'policy', device='cpu')
    for received, old in zip(outputs(policy, obs, masks, actions), expected):
        torch.testing.assert_close(received, old, rtol=0, atol=0)


def test_head_gradient_divides_by512_other_unclipped_gradients_preserved(model):
    obs, masks, actions = cases(model)
    def gradients():
        value, lp, ent = model.policy.evaluate_actions(obs, actions, action_masks=masks)
        objective = (lp*torch.tensor([0., 1., -.7, .2])).mean() + .5*value.square().mean() - .02*ent.mean()
        return torch.autograd.grad(objective, tuple(model.policy.parameters()), allow_unused=True)
    before = gradients()
    migrate_full_tactic_head_input_scale(model, evidence_source='synthetic gradient fixture')
    after = gradients()
    head = {'action_net.weight', 'action_net.weight_extra'}
    for (name, parameter), old, new in zip(model.policy.named_parameters(), before, after):
        assert parameter.grad is None
        if old is None:
            assert new is None
        else:
            # The shared latent also receives output-residual gradients; the
            # new division changes float32 accumulation order at that merge.
            torch.testing.assert_close(new, old/512 if name in head else old, rtol=5e-6, atol=1e-6)


def test_invalid_or_repeated_migration_leaves_state_unchanged(model):
    before, adam = parameter_hashes(model), optimizer_state_hashes(model)
    for value in (0, 1., 2., 1024., float('nan'), True):
        with pytest.raises(ValueError):
            migrate_full_tactic_head_input_scale(model, input_scale=value, evidence_source='fixture')
        assert parameter_hashes(model) == before and optimizer_state_hashes(model) == adam
    with pytest.raises(ValueError):
        migrate_full_tactic_head_input_scale(model, evidence_source='')
    model._batch_ready = True
    with pytest.raises(ValueError):
        migrate_full_tactic_head_input_scale(model, evidence_source='fixture')
    model._batch_ready = False
    migrate_full_tactic_head_input_scale(model, evidence_source='fixture')
    before, adam = parameter_hashes(model), optimizer_state_hashes(model)
    with pytest.raises(ValueError):
        migrate_full_tactic_head_input_scale(model, evidence_source='fixture')
    assert parameter_hashes(model) == before and optimizer_state_hashes(model) == adam
