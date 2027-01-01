"""CPU-only coverage for the train-entrypoint native SB3 learning-rate override."""
from copy import deepcopy
from io import BytesIO

import gymnasium as gym
import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO

from pvpbot2.checkpoint import load_checkpoint, save_checkpoint
from scripts.train_live import (apply_learning_rate_override, parser,
                                validate_learning_rate_override)


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    torch.set_num_threads(1)


class CueEnv(gym.Env):
    observation_space = gym.spaces.Box(-1, 1, shape=(4,), dtype=np.float32)
    action_space = gym.spaces.MultiDiscrete([9, 3, 4])

    def __init__(self):
        self.tick = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.tick = 0
        return np.asarray([0., .2, -.4, .8], np.float32), {}

    def step(self, action):
        self.tick += 1
        observation = np.asarray([self.tick / 8, .2, -.4, .8], np.float32)
        return observation, float(int(action[2]) == self.tick % 2), self.tick == 4, False, {}

    def action_masks(self):
        mask = np.zeros(16, dtype=bool)
        mask[[0, 9, 12, 13]] = True
        return mask


def model():
    return MaskablePPO("MlpPolicy", CueEnv(), device="cpu", seed=71, learning_rate=3e-4,
                       n_steps=8, batch_size=8, n_epochs=1,
                       policy_kwargs={"net_arch": {"pi": [16], "vf": [16]}})


def policy_weights(value):
    return {name: tensor.detach().clone() for name, tensor in value.policy.state_dict().items()}


def adam_moments(value):
    stream = BytesIO()
    torch.save(value.policy.optimizer.state_dict()["state"], stream)
    return stream.getvalue()


def test_default_none_does_not_mutate_schedule_optimizer_weights_or_moments():
    value = model()
    value.learn(8)  # Establish real Adam moment/step state.
    schedule, weights, moments = value.lr_schedule, policy_weights(value), adam_moments(value)
    record = apply_learning_rate_override(value, None)
    assert not record["enabled"] and record["before"] == record["after"]
    assert value.lr_schedule is schedule
    assert all(group["lr"] == pytest.approx(3e-4) for group in value.policy.optimizer.param_groups)
    assert adam_moments(value) == moments
    for name, previous in weights.items():
        torch.testing.assert_close(value.policy.state_dict()[name], previous, rtol=0, atol=0)
    assert parser().parse_args([]).learning_rate is None


def test_fresh_unlearned_model_override_does_not_require_an_sb3_logger():
    value = model()
    assert not hasattr(value, "_logger")
    record = apply_learning_rate_override(value, 1e-4)
    assert record["after"]["optimizer_group_lrs"] == [pytest.approx(1e-4)]
    assert value.lr_schedule(.5) == pytest.approx(1e-4)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1., 0., True, "0.0001"])
def test_invalid_learning_rate_is_rejected(value):
    with pytest.raises(ValueError, match="learning-rate"):
        validate_learning_rate_override("train", value)


def test_evaluation_rejects_learning_rate_override():
    with pytest.raises(ValueError, match="only"):
        validate_learning_rate_override("evaluate", 1e-4)
    from types import SimpleNamespace
    from scripts.train_live import _main
    with pytest.raises(ValueError, match="only"):
        _main(SimpleNamespace(mode="evaluate", learning_rate=1e-4), runtime_metadata={})


def test_override_preserves_weights_adam_moments_and_drives_next_native_update_and_checkpoint(tmp_path):
    value = model()
    value.learn(8)
    weights, moments = policy_weights(value), adam_moments(value)
    record = apply_learning_rate_override(value, 1e-4)
    assert record["source"] == "cli:--learning-rate"
    assert record["before"]["schedule_at_one"] == pytest.approx(3e-4)
    assert record["after"]["schedule_at_one"] == pytest.approx(1e-4)
    assert record["after"]["optimizer_group_lrs"] == [pytest.approx(1e-4)]
    assert adam_moments(value) == moments
    for name, previous in weights.items():
        torch.testing.assert_close(value.policy.state_dict()[name], previous, rtol=0, atol=0)

    observed = []
    native_update = value._update_learning_rate
    def observe(optimizers):
        native_update(optimizers)
        observed.append([group["lr"] for group in value.policy.optimizer.param_groups])
    value._update_learning_rate = observe
    value.learn(8, reset_num_timesteps=False)
    assert observed and observed[0] == [pytest.approx(1e-4)]

    path = save_checkpoint(value, tmp_path / "candidate", manifest={"learning_rate_override": deepcopy(record)},
                           fixed_normalization={"kind": "fixed", "schema": {"flat_shape": [4]}})
    restored, metadata, _ = load_checkpoint(path, env=None, model_class=MaskablePPO, device="cpu")
    assert metadata["manifest"]["learning_rate_override"] == record
    assert restored.lr_schedule(.37) == pytest.approx(1e-4)
    assert [group["lr"] for group in restored.policy.optimizer.param_groups] == [pytest.approx(1e-4)]


def test_loaded_unlearned_model_override_does_not_require_an_sb3_logger(tmp_path):
    source = model()
    source.learn(8)
    path = save_checkpoint(source, tmp_path / "source", manifest={"fixture": "source"},
                           fixed_normalization={"kind": "fixed", "schema": {"flat_shape": [4]}})
    restored, _, _ = load_checkpoint(path, env=None, model_class=MaskablePPO, device="cpu")
    assert not hasattr(restored, "_logger")
    record = apply_learning_rate_override(restored, 1e-4)
    assert record["after"]["optimizer_group_lrs"] == [pytest.approx(1e-4)]
    assert restored.lr_schedule(.5) == pytest.approx(1e-4)
