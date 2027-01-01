import gymnasium as gym
import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO

from pvpbot2.model_migration import optimizer_state_hashes, parameter_hashes
from pvpbot2.roll_temperature_transfer import migrate_roll_temperature


class Env(gym.Env):
    observation_space = gym.spaces.Box(-1, 1, shape=(7,), dtype=np.float32)
    action_space = gym.spaces.MultiDiscrete([9, 3, 4])
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed); return np.zeros(7, np.float32), {}
    def step(self, action): return np.zeros(7, np.float32), 0., False, False, {}
    def action_masks(self): return np.ones(16, bool)


@pytest.fixture
def model(tmp_path):
    value = MaskablePPO("MlpPolicy", Env(), device="cpu", seed=11, n_steps=8, batch_size=8, n_epochs=1,
                        policy_kwargs={"net_arch": {"pi": [16], "vf": [16]}})
    value.learn(8); value.boundary_policy_version = 128
    value.save(tmp_path / "source")
    return MaskablePPO.load(tmp_path / "source", env=None, device="cpu")


def logits_values(model, x):
    with torch.no_grad():
        pi, vf = model.policy.mlp_extractor(model.policy.extract_features(x))
        return model.policy.action_net(pi), model.policy.value_net(vf)


def test_rows_moments_masked_logp_and_restore(model, tmp_path):
    x = torch.as_tensor(np.random.default_rng(8).normal(size=(4, 7)).astype(np.float32))
    masks = np.ones((4, 16), bool)
    logits, critic = logits_values(model, x)
    params, adam = parameter_hashes(model), optimizer_state_hashes(model)
    model.rollout_buffer.pos, model.rollout_buffer.full = 4, True
    report = migrate_roll_temperature(model, evidence_source="runs/analysis/eval003.npz")
    changed, new_critic = logits_values(model, x)
    torch.testing.assert_close(changed[:, :12], logits[:, :12], rtol=0, atol=0)
    torch.testing.assert_close(changed[:, 12:14], logits[:, 12:14] * .05, rtol=0, atol=1e-7)
    torch.testing.assert_close(changed[:, 14:], logits[:, 14:], rtol=0, atol=0)
    torch.testing.assert_close(new_critic, critic, rtol=0, atol=0)
    actions, values, logp = model.policy(x, deterministic=True, action_masks=masks)
    values2, logp2, _ = model.policy.evaluate_actions(x, actions, action_masks=masks)
    torch.testing.assert_close(values, values2); torch.testing.assert_close(logp, logp2)
    assert model.rollout_buffer.pos == 0 and not model.rollout_buffer.full
    assert all(parameter_hashes(model)[k] == v for k, v in params.items() if not k.startswith("action_net."))
    assert adam["groups"] == optimizer_state_hashes(model)["groups"]
    for name in ("action_net.weight", "action_net.bias"):
        state = model.policy.optimizer.state[dict(model.policy.named_parameters())[name]]
        assert torch.count_nonzero(state["exp_avg"][[12, 13]]) == 0
        assert torch.count_nonzero(state["exp_avg_sq"][[12, 13]]) == 0
        assert adam["state"][name]["step"] == optimizer_state_hashes(model)["state"][name]["step"]
    model.save(tmp_path / "transferred")
    restored = MaskablePPO.load(tmp_path / "transferred", env=None, device="cpu")
    assert restored.roll_temperature_transfer_manifest == report
    torch.testing.assert_close(logits_values(restored, x)[0], changed)
    with pytest.raises(ValueError, match="already applied"):
        migrate_roll_temperature(model, evidence_source="again")
