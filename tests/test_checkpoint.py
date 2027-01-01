import random

import gymnasium as gym
import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from pvpbot2.checkpoint import load_checkpoint, save_checkpoint


class TinyEnv(gym.Env):
    observation_space = gym.spaces.Box(-1, 1, (1,), dtype=np.float32)
    action_space = gym.spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return np.array([.5], np.float32), {}

    def action_masks(self):
        return np.array([True, True])

    def step(self, action):
        self.t += 1
        return np.array([.25], np.float32), float(action), self.t == 4, False, {}


def test_checkpoint_restores_optimizer_rng_normalization_and_resumes_new_episode(tmp_path):
    torch.set_num_threads(1)
    env = VecNormalize(DummyVecEnv([TinyEnv]), norm_reward=False)
    model = MaskablePPO("MlpPolicy", env, n_steps=8, batch_size=8, n_epochs=1, seed=8, device="cpu")
    model.learn(16)
    generator = np.random.default_rng(51)
    path = save_checkpoint(model, tmp_path / "candidate", manifest={"policy_id": "test"},
                           extra_state={"episode": 4}, generators={"scenario": generator})
    expected = (random.random(), np.random.random(), torch.rand(3), generator.random())
    restored, metadata, extra = load_checkpoint(path, env=DummyVecEnv([TinyEnv]), generators={"scenario": generator})
    actual = (random.random(), np.random.random(), torch.rand(3), generator.random())
    assert expected[0] == actual[0] and expected[1] == actual[1] and expected[3] == actual[3]
    assert torch.equal(expected[2], actual[2])
    assert restored._last_obs is None
    assert metadata["num_timesteps"] == 16 and extra == {"episode": 4}
    for name, value in model.policy.state_dict().items():
        assert torch.equal(value, restored.policy.state_dict()[name])
    original_opt = model.policy.optimizer.state_dict()
    restored_opt = restored.policy.optimizer.state_dict()
    assert original_opt["param_groups"] == restored_opt["param_groups"]
    for name, state in original_opt["state"].items():
        for key, value in state.items():
            assert torch.equal(value, restored_opt["state"][name][key])
    np.testing.assert_array_equal(env.obs_rms.mean, restored.get_vec_normalize_env().obs_rms.mean)
    restored.learn(8, reset_num_timesteps=False)
    assert restored.num_timesteps == 24
    with pytest.raises(FileExistsError):
        save_checkpoint(model, path, manifest={})
    model.env.close()
    restored.env.close()


def test_corrupt_checkpoint_is_rejected_before_deserialization(tmp_path):
    model = MaskablePPO("MlpPolicy", TinyEnv(), n_steps=8, batch_size=8, seed=2)
    path = save_checkpoint(model, tmp_path / "candidate", manifest={})
    with (path / "model.zip").open("ab") as handle:
        handle.write(b"corruption")
    with pytest.raises(ValueError, match="integrity failure"):
        load_checkpoint(path, env=DummyVecEnv([TinyEnv]))
    model.env.close()
