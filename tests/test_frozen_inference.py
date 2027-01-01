"""Independent inference snapshots without a game or an optimizer update."""
from types import SimpleNamespace
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import pytest
import torch
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy

from pvpbot2.frozen_inference import frozen_evaluation_policy
from pvpbot2.model_migration import parameter_hashes, optimizer_state_hashes
from scripts.train_live import main, parser


def test_cpu_snapshot_preserves_source_parameters_optimizer_rng_and_masked_outputs():
    torch.set_num_threads(1)
    policy = MaskableActorCriticPolicy(gym.spaces.Box(-1, 1, (8,), dtype=np.float32),
        gym.spaces.MultiDiscrete([9, 3, 4]), lambda _: .001)
    model = SimpleNamespace(policy=policy, device=torch.device("cpu"))
    observation = torch.arange(32, dtype=torch.float32).reshape(4, 8) / 32
    masks = np.ones((4, 16), bool)
    masks[0, [0, 9, 12]] = False
    masks[1] = False
    masks[1, [7, 11, 15]] = True
    # Populate temporary non-leaf distribution tensors, as after PPO training.
    expected = policy(observation, deterministic=True, action_masks=masks)
    for parameter in policy.parameters():
        policy.optimizer.state[parameter] = {"step": torch.tensor(5.),
            "exp_avg": torch.full_like(parameter, .125), "exp_avg_sq": torch.full_like(parameter, .25)}
    parameters, optimizer = parameter_hashes(model), optimizer_state_hashes(model)
    source_objects = tuple(policy.parameters())
    rng = torch.get_rng_state().clone()
    clone, device = frozen_evaluation_policy(model, device="cpu", deterministic=True)
    assert device.type == "cpu" and clone is not policy and clone.optimizer is None
    assert clone.cpu_inference_warmup["forward_calls"] == 8
    assert clone.cpu_inference_warmup["mask_cases"] == ["all_legal", "unique_none"]
    assert clone.cpu_inference_warmup["cpu_rng_preserved"]
    assert all(not p.requires_grad for p in clone.parameters())
    assert all(p is q for p, q in zip(source_objects, policy.parameters()))
    assert policy.training and all(p.requires_grad for p in policy.parameters())
    assert torch.equal(rng, torch.get_rng_state())
    actual = clone(observation, deterministic=True, action_masks=masks)
    for old, new in zip(expected, actual):
        torch.testing.assert_close(old, new, rtol=0, atol=0)
    assert actual[0][1].tolist() == [7, 2, 3]
    assert parameter_hashes(model) == parameters
    assert optimizer_state_hashes(model) == optimizer
    assert torch.equal(rng, torch.get_rng_state())


def test_default_reuses_policy_and_cpu_stochastic_is_rejected_before_device_start():
    model = SimpleNamespace(policy=object(), device="cuda")
    assert frozen_evaluation_policy(model) == (model.policy, "cuda")
    with pytest.raises(ValueError, match="deterministic"):
        frozen_evaluation_policy(model, device="cpu", deterministic=False)
    assert parser().parse_args([]).eval_inference_device == "model"
    with patch("scripts.train_live.require_cuda") as startup:
        with pytest.raises(ValueError, match="deterministic"):
            main(["--eval-inference-device", "cpu"])
        startup.assert_not_called()
