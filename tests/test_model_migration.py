"""CUDA forward/state migration tests, without optimization or game devices."""
from copy import deepcopy
import pickle

import gymnasium as gym
import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import DummyVecEnv

from pvpbot2.checkpoint import capture_rng_state, load_checkpoint, save_checkpoint
from pvpbot2.model_migration import (make_appended_normalization, migrate_appended_observations,
                                    optimizer_state_hashes, parameter_hashes)


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required; never CPU fallback")


class ShapeOnlyEnv(gym.Env):
    def __init__(self, dimension, action_dimensions=(9, 3, 4)):
        self.observation_space = gym.spaces.Box(-1, 1, (dimension,), np.float32)
        self.action_space = gym.spaces.MultiDiscrete(action_dimensions)
        self.reset_calls = 0

    def reset(self, **_kwargs):
        self.reset_calls += 1
        raise AssertionError("migration must not reset an environment")

    def step(self, _action):
        raise AssertionError("migration must not sample or train")


def shape_env(dimension, actions=(9, 3, 4)):
    return DummyVecEnv([lambda: ShapeOnlyEnv(dimension, actions)])


def normalization(dimension):
    return {"kind": "fixed_observable_scaling", "stage": "A_roll", "action_dimensions": [9, 3, 4],
            "schema": {"schema": "fixture_prefix_v1", "flat_shape": [dimension], "scale": 2.0}}


def rng_signature():
    value = capture_rng_state()
    value["torch_cpu"] = value["torch_cpu"].numpy().tobytes()
    value["torch_cuda"] = [state.cpu().numpy().tobytes() for state in value["torch_cuda"]]
    return pickle.dumps(value)


def model_fixture(dimension=8):
    torch.set_num_threads(1)
    model = MaskablePPO("MlpPolicy", shape_env(dimension), device="cuda", seed=719,
                        n_steps=8, batch_size=4, policy_kwargs={"net_arch": [16, 16]})
    model.env = None  # detached synthetic checkpoint analogue; no learn/optimizer step
    model.num_timesteps = 123
    model._n_updates = 7
    # Deliberately constructed state is a transport fixture, never learning evidence.
    for index, parameter in enumerate(model.policy.parameters()):
        model.policy.optimizer.state[parameter] = {
            "step": torch.tensor(13.0),
            "exp_avg": torch.full_like(parameter, .01 * (index + 1)),
            "exp_avg_sq": torch.full_like(parameter, .02 * (index + 1)),
        }
    return model


def forward(model, obs, masks):
    with torch.no_grad():
        value = model.policy.predict_values(obs).clone()
        distribution = model.policy.get_distribution(obs, action_masks=masks)
        probabilities = [part.probs.clone() for part in distribution.distributions]
    return value, probabilities


def test_prefix_forward_adam_parameter_identity_rng_and_fresh_buffer():
    model = model_fixture()
    env = shape_env(12)
    old_norm = normalization(8)
    new_norm = make_appended_normalization(old_norm, old_dimension=8)
    new_norm["stage"] = "D"
    old_parameters = dict(model.policy.named_parameters())
    old_values = {name: value.detach().clone() for name, value in old_parameters.items()}
    old_optimizer = model.policy.optimizer
    old_states = deepcopy(old_optimizer.state_dict())
    old_buffer = model.rollout_buffer
    old_buffer.pos, old_buffer.full = 8, True
    model._last_obs = np.ones((1, 8), np.float32)
    obs = torch.linspace(-1, 1, 24, device="cuda").reshape(3, 8)
    masks = np.ones((3, 16), bool)
    masks[:, 1:9] = False
    before = forward(model, obs, masks)
    rng = rng_signature()
    manifest = migrate_appended_observations(model, env, old_normalization=old_norm, new_normalization=new_norm)
    assert rng_signature() == rng
    assert model.policy.optimizer is old_optimizer
    assert model.num_timesteps == 123 and model._n_updates == 7
    assert model.rollout_buffer is not old_buffer and model.rollout_buffer.pos == 0 and not model.rollout_buffer.full
    assert model._last_obs is None and np.all(model._last_episode_starts)
    assert env.envs[0].reset_calls == 0
    after = forward(model, torch.cat([obs, torch.zeros((3, 4), device="cuda")], dim=1), masks)
    torch.testing.assert_close(before[0], after[0], atol=1e-6, rtol=1e-6)
    for old, new in zip(before[1], after[1]):
        torch.testing.assert_close(old, new, atol=1e-7, rtol=1e-6)
    new_parameters = dict(model.policy.named_parameters())
    padded = {entry["name"] for entry in manifest["padded_parameters"]}
    for name, parameter in new_parameters.items():
        if name in padded:
            assert parameter is not old_parameters[name]
            assert torch.equal(parameter[:, :8], old_values[name])
            assert torch.count_nonzero(parameter[:, 8:]) == 0
            state = old_optimizer.state[parameter]
            assert torch.count_nonzero(state["exp_avg"][:, 8:]) == 0
            assert torch.count_nonzero(state["exp_avg_sq"][:, 8:]) == 0
        else:
            assert parameter is old_parameters[name]
            assert torch.equal(parameter, old_values[name])
    actual = old_optimizer.state_dict()
    assert old_states["param_groups"] == actual["param_groups"]
    for index, state in old_states["state"].items():
        for key, value in state.items():
            got = actual["state"][index][key]
            if value.ndim == 2 and value.shape[-1] == 8:
                got = got[:, :8]
            assert torch.equal(value, got)


def test_native_checkpoint_roundtrip_preserves_migrated_state(tmp_path):
    model = model_fixture()
    old_norm = normalization(8)
    new_norm = make_appended_normalization(old_norm, old_dimension=8)
    manifest = migrate_appended_observations(model, shape_env(12), old_normalization=old_norm, new_normalization=new_norm)
    hashes, states = parameter_hashes(model), optimizer_state_hashes(model)
    rng = rng_signature()
    destination = save_checkpoint(model, tmp_path / "new_migration", manifest={"migration": manifest}, fixed_normalization=new_norm)
    loaded, metadata, _extra = load_checkpoint(destination, env=None, device="cuda")
    assert rng_signature() == rng
    assert parameter_hashes(loaded) == hashes and optimizer_state_hashes(loaded) == states
    assert metadata["normalization"]["config"] == new_norm
    assert loaded.observation_space.shape == (12,) and loaded.policy.features_dim == 12
    assert loaded.num_timesteps == 123 and loaded._n_updates == 7
    assert loaded._last_obs is None and loaded.rollout_buffer.pos == 0
    assert loaded.observation_migration_manifest == manifest


@pytest.mark.parametrize("case", ["prefix_scale", "prefix_shape", "append_order", "bounds", "actions", "dimensions", "attached", "optimizer"])
def test_incompatible_or_attached_model_rejected_without_mutating_weights(case):
    model = model_fixture()
    old_norm = normalization(8)
    new_norm = make_appended_normalization(old_norm, old_dimension=8)
    env = shape_env(12)
    if case == "prefix_scale": new_norm["schema"]["prefix_schema"]["scale"] = 3
    if case == "prefix_shape": old_norm["schema"]["flat_shape"] = [9]
    if case == "append_order": new_norm["schema"]["appended_names"].reverse()
    if case == "bounds": env.observation_space.low[0] = -2
    if case == "actions": env = shape_env(12, (9, 3, 5))
    if case == "dimensions": env = shape_env(13)
    if case == "attached": model.env = shape_env(8)
    if case == "optimizer": model.policy.optimizer = torch.optim.SGD(model.policy.parameters(), lr=.01)
    before = parameter_hashes(model)
    rng = rng_signature()
    with pytest.raises(ValueError):
        migrate_appended_observations(model, env, old_normalization=old_norm, new_normalization=new_norm)
    assert parameter_hashes(model) == before and rng_signature() == rng


def test_repeated_migration_is_rejected():
    old_norm = normalization(8)
    new_norm = make_appended_normalization(old_norm, old_dimension=8)
    with pytest.raises(ValueError, match="already appended"):
        make_appended_normalization(new_norm, old_dimension=12)
