"""No training, policy forward, node or game setup: native scalar and checkpoint semantics."""
from io import BytesIO
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO

from pvpbot2.checkpoint import load_checkpoint, save_checkpoint
from scripts.train_live import (_main, apply_entropy_coef_override, parser,
                                validate_entropy_coef_override)


class UnusedEnv(gym.Env):
    observation_space = gym.spaces.Box(-1, 1, shape=(4,), dtype=np.float32)
    action_space = gym.spaces.MultiDiscrete([9, 3, 4])

    def reset(self, **kwargs):
        raise AssertionError("This test must not reset an environment")

    def step(self, action):
        raise AssertionError("This test must not step an environment")


def test_cli_default_preserves_saved_entropy_and_evaluation_default_is_allowed():
    assert parser().parse_args([]).entropy_coef is None
    assert parser().parse_args(["--entropy-coef", "0"]).entropy_coef == 0
    assert validate_entropy_coef_override("evaluate", None) is None
    model = SimpleNamespace(ent_coef=.013, policy=object())
    original = vars(model).copy()
    record = apply_entropy_coef_override(model, None)
    assert vars(model) == original
    assert record["before"] == record["after"] == .013
    assert record["source"] is None and not record["enabled"]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), -.1, True, "0.005"])
def test_invalid_entropy_rejected_before_any_live_setup(value):
    with pytest.raises(ValueError, match="entropy-coef"):
        _main(SimpleNamespace(mode="train", entropy_coef=value), runtime_metadata={})


@pytest.mark.parametrize("value", [0., .005])
def test_evaluate_rejects_explicit_entropy_even_zero_before_live_setup(value):
    with pytest.raises(ValueError, match="only in --mode train"):
        _main(SimpleNamespace(mode="evaluate", entropy_coef=value), runtime_metadata={})


@pytest.mark.parametrize("override", [None, 0., .005])
def test_restored_model_scalar_override_and_checkpoint_round_trip_without_forward(tmp_path, monkeypatch, override):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    torch.set_num_threads(1)
    model = MaskablePPO("MlpPolicy", UnusedEnv(), device="cpu", seed=71, ent_coef=.013,
                        n_steps=8, batch_size=8, policy_kwargs={"net_arch": {"pi": [8], "vf": [8]}})
    source = save_checkpoint(model, tmp_path / "source", manifest={"fixture": "untrained"})
    restored, _, _ = load_checkpoint(source, env=None, model_class=MaskablePPO, device="cpu", restore_rng=False)
    def forbidden_forward(*args, **kwargs):
        raise AssertionError("No policy forward is authorized")
    monkeypatch.setattr(restored.policy, "forward", forbidden_forward)
    weights = {k: v.detach().clone() for k, v in restored.policy.state_dict().items()}
    optimizer = restored.policy.optimizer
    before = BytesIO(); torch.save(optimizer.state_dict(), before)
    settings = (restored.gamma, restored.gae_lambda, restored.learning_rate, restored.n_epochs, restored.target_kl)
    record = apply_entropy_coef_override(restored, override)
    expected = .013 if override is None else override
    assert restored.ent_coef == expected
    assert record["before"] == .013 and record["after"] == expected
    assert record["enabled"] == (override is not None)
    assert restored.policy.optimizer is optimizer
    after = BytesIO(); torch.save(optimizer.state_dict(), after)
    assert before.getvalue() == after.getvalue()
    assert (restored.gamma, restored.gae_lambda, restored.learning_rate, restored.n_epochs, restored.target_kl) == settings
    for k, v in weights.items():
        torch.testing.assert_close(restored.policy.state_dict()[k], v, rtol=0, atol=0)
    candidate = save_checkpoint(restored, tmp_path / "candidate", manifest={"entropy_coef_override": record})
    again, metadata, _ = load_checkpoint(candidate, env=None, model_class=MaskablePPO, device="cpu", restore_rng=False)
    assert metadata["manifest"]["entropy_coef_override"] == record
    assert again.ent_coef == expected
    assert apply_entropy_coef_override(again, None)["after"] == expected
