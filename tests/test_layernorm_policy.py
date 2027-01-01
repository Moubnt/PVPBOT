"""Explicit LayerNorm migration: CPU-only synthetic native PPO validation.

Never load live samples/checkpoints, initialize CUDA, or access game devices.
"""
import pickle

import gymnasium as gym
import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import DummyVecEnv

from pvpbot2.checkpoint import capture_rng_state, load_checkpoint, save_checkpoint
from pvpbot2.layernorm_policy import FirstLayerNormMaskablePolicy, VARIANT, migrate_first_layernorm
from pvpbot2.model_migration import (make_appended_normalization, migrate_appended_observations,
                                    optimizer_state_hashes, parameter_hashes)


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    def forbidden(*args, **kwargs):
        raise AssertionError('CPU toy tests must not initialize/read CUDA')
    monkeypatch.setattr(torch.cuda, 'get_rng_state_all', forbidden)
    monkeypatch.setattr(torch.cuda, 'init', forbidden)
    torch.set_num_threads(1)


class CueEnv(gym.Env):
    """Tiny alternating cue task; its rewards are never game learning evidence."""
    observation_space = gym.spaces.Box(-1, 1, shape=(8,), dtype=np.float32)
    action_space = gym.spaces.MultiDiscrete([9, 3, 4])

    def __init__(self):
        self.tick = 0
        self.reset_calls = 0

    def observation(self):
        cue = 1.0 if self.tick % 2 else -1.0
        return np.asarray([cue, .2, -.3, .4, self.tick / 4, .6, -.7, .8], np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.tick = 0
        self.reset_calls += 1
        return self.observation(), {}

    def action_masks(self):
        mask = np.zeros(16, dtype=bool)
        mask[[0, 9, 12, 13]] = True
        return mask

    def step(self, action):
        target = self.tick % 2
        reward = 1.0 if int(action[2]) == target else -1.0
        self.tick += 1
        return self.observation(), reward, self.tick == 4, False, {}


def rng_signature():
    state = capture_rng_state()
    assert state['torch_cuda'] is None
    state['torch_cpu'] = state['torch_cpu'].numpy().tobytes()
    return pickle.dumps(state)


@pytest.fixture
def detached_model(tmp_path):
    # One real native toy update creates genuine Adam state, never hand-made
    # training evidence and never an update on recorded game observations.
    source = MaskablePPO('MlpPolicy', CueEnv(), device='cpu', seed=727,
                        n_steps=16, batch_size=16, n_epochs=1,
                        policy_kwargs={'net_arch': {'pi': [16, 16], 'vf': [16, 16]}})
    source.learn(16)
    source.boundary_policy_version = 10
    path = tmp_path / 'native_source.zip'
    source.save(path)
    loaded = MaskablePPO.load(path, env=None, device='cpu', force_reset=True)
    assert loaded.get_env() is None
    assert loaded.policy.optimizer.state
    return loaded


def forward(model):
    observations = torch.linspace(-1, 1, 24).reshape(3, 8)
    masks = np.tile(CueEnv().action_masks(), (3, 1))
    with torch.inference_mode():
        values = model.policy.predict_values(observations).clone()
        distributions = model.policy.get_distribution(observations, action_masks=masks)
        probabilities = [distribution.probs.clone() for distribution in distributions.distributions]
    return values, probabilities


def test_preserves_existing_parameters_adam_rng_counters_and_clears_rollout(detached_model):
    model = detached_model
    old = dict(model.policy.named_parameters())
    values = parameter_hashes(model)
    states = optimizer_state_hashes(model)
    optimizer = model.policy.optimizer
    old_buffer = model.rollout_buffer
    old_buffer.pos, old_buffer.full = 16, True
    model._last_obs = np.zeros((1, 8), dtype=np.float32)
    model._last_original_obs = np.ones((1, 8), dtype=np.float32)
    counters = (model.num_timesteps, model._n_updates, model._episode_num, model.boundary_policy_version)
    rng = rng_signature()

    manifest = migrate_first_layernorm(model)

    assert rng_signature() == rng
    assert type(model.policy) is FirstLayerNormMaskablePolicy
    assert model.policy_class is FirstLayerNormMaskablePolicy and model.policy_variant == VARIANT
    assert model.policy.optimizer is optimizer
    now = dict(model.policy.named_parameters())
    assert all(now[name] is parameter for name, parameter in old.items())
    assert all(parameter_hashes(model)[name] == digest for name, digest in values.items())
    assert optimizer_state_hashes(model)['state'] == states['state']
    assert {k:v for k,v in optimizer_state_hashes(model)['groups'][0].items() if k != 'params'} == {
        k:v for k,v in states['groups'][0].items() if k != 'params'}
    assert counters == (model.num_timesteps, model._n_updates, model._episode_num, model.boundary_policy_version)
    assert model.rollout_buffer is not old_buffer and model.rollout_buffer.pos == 0 and not model.rollout_buffer.full
    assert model._last_obs is None and model._last_original_obs is None and model._last_episode_starts.all()
    assert manifest['discarded_rollout']['full'] and manifest['restart_requires_new_episode']
    assert not manifest['forward_function_preserved']
    assert len(manifest['new_parameter_names']) == 4
    for name in manifest['new_parameter_names']:
        parameter = now[name]
        assert parameter not in optimizer.state
        expected = torch.ones_like(parameter) if name.endswith('weight') else torch.zeros_like(parameter)
        assert torch.equal(parameter, expected)
    assert optimizer.param_groups[0]['params'] == list(model.policy.parameters())


@pytest.mark.parametrize('update_new_norm', [False, True])
def test_native_roundtrip_outputs_and_adam_mapping(detached_model, tmp_path, update_new_norm):
    model = detached_model
    manifest = migrate_first_layernorm(model)
    if update_new_norm:
        model.set_env(CueEnv(), force_reset=True)
        model.learn(16, reset_num_timesteps=False)
    before = forward(model)
    parameters, states = parameter_hashes(model), optimizer_state_hashes(model)
    path = tmp_path / 'layernorm_native.zip'
    model.save(path)
    loaded = MaskablePPO.load(path, env=None, device='cpu', force_reset=True)
    after = forward(loaded)
    assert parameter_hashes(loaded) == parameters and optimizer_state_hashes(loaded) == states
    assert loaded.architecture_migration_manifest == manifest
    assert type(loaded.policy) is FirstLayerNormMaskablePolicy
    assert loaded.get_env() is None and loaded.rollout_buffer.pos == 0
    torch.testing.assert_close(before[0], after[0], atol=0, rtol=0)
    for old, new in zip(before[1], after[1]):
        torch.testing.assert_close(old, new, atol=0, rtol=0)


def test_complete_checkpoint_keeps_normalization_rng_and_architecture(detached_model, tmp_path):
    model = detached_model
    manifest = migrate_first_layernorm(model)
    normalization = {'kind':'fixed_observable_scaling', 'schema':{'flat_shape':[8]},
                     'action_dimensions':[9,3,4]}
    rng = rng_signature()
    destination = save_checkpoint(model, tmp_path/'complete_checkpoint',
        manifest={'architecture_migration':manifest}, fixed_normalization=normalization)
    loaded, metadata, _ = load_checkpoint(destination, env=None, device='cpu')
    assert rng_signature() == rng
    assert metadata['normalization']['config'] == normalization
    assert type(loaded.policy) is FirstLayerNormMaskablePolicy
    assert loaded.architecture_migration_manifest == manifest
    assert parameter_hashes(loaded) == parameter_hashes(model)
    assert optimizer_state_hashes(loaded) == optimizer_state_hashes(model)


def test_one_native_toy_update_learns_new_norm_parameters(detached_model):
    model = detached_model
    manifest = migrate_first_layernorm(model)
    named = dict(model.policy.named_parameters())
    old_norm = {name:named[name].detach().clone() for name in manifest['new_parameter_names']}
    old_steps, old_updates = model.num_timesteps, model._n_updates
    model.set_env(CueEnv(), force_reset=True)
    model.learn(16, reset_num_timesteps=False)
    assert model._n_updates == old_updates + 1 and model.num_timesteps == old_steps + 16
    for name, before in old_norm.items():
        parameter = named[name]
        assert not torch.equal(before, parameter)
        state = model.policy.optimizer.state[parameter]
        assert state['step'].item() == 1
        assert torch.isfinite(state['exp_avg']).all() and torch.isfinite(state['exp_avg_sq']).all()


@pytest.mark.parametrize('reason', ['attached', 'repeated', '_optimizer_tainted',
                                   '_architecture_migration_failed', '_observation_migration_failed', '_batch_ready'])
def test_rejected_migrations_do_not_mutate_state(detached_model, reason):
    model = detached_model
    if reason == 'attached':
        model.set_env(CueEnv())
    elif reason == 'repeated':
        migrate_first_layernorm(model)
    else:
        setattr(model, reason, True)
    parameters, states = parameter_hashes(model), optimizer_state_hashes(model)
    rng = rng_signature()
    with pytest.raises(ValueError):
        migrate_first_layernorm(model)
    assert parameter_hashes(model) == parameters and optimizer_state_hashes(model) == states
    assert rng_signature() == rng


def test_layernorm_then_append_four_keeps_norm_adam_forward_and_reload(detached_model, tmp_path):
    model = detached_model
    architecture = migrate_first_layernorm(model)
    model.set_env(CueEnv(), force_reset=True)
    model.learn(16, reset_num_timesteps=False)  # Populate new LN Adam states in a CPU toy only.
    path = tmp_path / 'trained_toy_layernorm.zip'
    model.save(path)
    model = MaskablePPO.load(path, env=None, device='cpu', force_reset=True)

    class AppendShapeEnv(gym.Env):
        observation_space = gym.spaces.Box(-1, 1, shape=(12,), dtype=np.float32)
        action_space = gym.spaces.MultiDiscrete([9, 3, 4])
        def reset(self, **kwargs):
            raise AssertionError('Appending observations must not reset/sample an environment')
        def step(self, action):
            raise AssertionError('Appending observations must not execute or train')

    env = DummyVecEnv([AppendShapeEnv])
    normalization = {'kind':'fixed_observable_scaling', 'stage':'A_roll',
                     'schema':{'schema':'cpu_toy_prefix', 'flat_shape':[8]},
                     'action_dimensions':[9,3,4]}
    extended = make_appended_normalization(normalization, old_dimension=8)
    extended['stage'] = 'D_pvp'
    old_parameters = dict(model.policy.named_parameters())
    old_state = optimizer_state_hashes(model)
    old_values = {name:parameter.detach().clone() for name,parameter in old_parameters.items()}
    old_moments = {name:{key:value.detach().clone() for key,value in model.policy.optimizer.state[parameter].items()}
                   for name,parameter in old_parameters.items()}
    optimizer = model.policy.optimizer
    before = forward(model)
    rng = rng_signature()
    migration = migrate_appended_observations(model, env, old_normalization=normalization,
                                              new_normalization=extended)
    assert rng_signature() == rng
    assert type(model.policy) is FirstLayerNormMaskablePolicy and model.policy.optimizer is optimizer
    assert model.architecture_migration_manifest == architecture
    assert model.policy_variant == VARIANT
    padded = {entry['name'] for entry in migration['padded_parameters']}
    new_parameters = dict(model.policy.named_parameters())
    new_state = optimizer_state_hashes(model)
    for name,parameter in new_parameters.items():
        if name in padded:
            assert torch.equal(parameter[:,:8], old_values[name])
            assert torch.count_nonzero(parameter[:,8:]) == 0
            for key in ('exp_avg','exp_avg_sq'):
                moment = optimizer.state[parameter][key]
                assert torch.equal(moment[:,:8], old_moments[name][key])
                assert torch.count_nonzero(moment[:,8:]) == 0
            assert torch.equal(optimizer.state[parameter]['step'],old_moments[name]['step'])
        else:
            assert parameter is old_parameters[name]
            assert torch.equal(parameter,old_values[name])
            assert new_state['state'][name] == old_state['state'][name]
    observations = torch.cat([torch.linspace(-1,1,24).reshape(3,8),torch.zeros((3,4))],dim=1)
    masks = np.tile(CueEnv().action_masks(),(3,1))
    with torch.inference_mode():
        after_values = model.policy.predict_values(observations)
        after_probs = model.policy.get_distribution(observations,action_masks=masks)
    torch.testing.assert_close(before[0],after_values,atol=1e-6,rtol=1e-6)
    for previous,current in zip(before[1],after_probs.distributions):
        torch.testing.assert_close(previous,current.probs,atol=1e-6,rtol=1e-6)
    full = save_checkpoint(model,tmp_path/'layernorm_plus_lifecycle',
        manifest={'architecture_migration':architecture,'observation_migration':migration},
        fixed_normalization=extended)
    loaded,metadata,_ = load_checkpoint(full,env=None,device='cpu')
    assert parameter_hashes(loaded) == parameter_hashes(model)
    assert optimizer_state_hashes(loaded) == new_state
    assert metadata['normalization']['config'] == extended
    assert loaded.architecture_migration_manifest == architecture
    assert loaded.observation_migration_manifest == migration
    assert loaded.policy_variant == VARIANT and loaded.get_env() is None
    with torch.inference_mode():
        torch.testing.assert_close(loaded.policy.predict_values(observations),after_values,atol=0,rtol=0)
        loaded_probs=loaded.policy.get_distribution(observations,action_masks=masks)
    for previous,current in zip(after_probs.distributions,loaded_probs.distributions):
        torch.testing.assert_close(previous.probs,current.probs,atol=0,rtol=0)
