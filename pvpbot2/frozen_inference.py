"""Optional CPU sampling snapshots, never optimization or game control."""
from copy import deepcopy
import time

import gymnasium as gym
import numpy as np
import torch
from sb3_contrib.common.maskable.distributions import make_masked_proba_distribution
from stable_baselines3.common.utils import obs_as_tensor


def frozen_evaluation_policy(model, *, device="model", deterministic=False, allow_stochastic_cpu=False):
    """Keep the training policy/Adam on their device; copy only for evaluation.

    CPU and CUDA categorical samplers have different RNG streams. A stochastic
    CPU evaluation therefore requires a separate explicit protocol opt-in.
    """
    if device not in ("model", "cpu"):
        raise ValueError("evaluation inference device must be model or cpu")
    if allow_stochastic_cpu and (device != "cpu" or deterministic):
        raise ValueError("CPU stochastic evaluation requires cpu inference and non-deterministic evaluation")
    if device == "model":
        return model.policy, model.device
    if not deterministic and not allow_stochastic_cpu:
        raise ValueError("CPU evaluation inference requires deterministic evaluation or explicit stochastic opt-in")
    return _cpu_policy_copy(model.policy), torch.device("cpu")


def frozen_rollout_policy(model, *, device="model"):
    """Use one explicit CPU sampling stream per frozen rollout batch.

    The caller creates this snapshot at a closed boundary before sampling.
    Native CPU categorical sampling advances torch's CPU RNG, already included
    in full training checkpoints; it is not the CUDA categorical RNG stream.
    Snapshot construction and CPU priming leave that RNG stream unchanged;
    they never construct random parameters or optimize the policy.
    """
    if device not in ("model", "cpu"):
        raise ValueError("rollout inference device must be model or cpu")
    if device == "model":
        return model.policy, model.device
    return _cpu_policy_copy(model.policy), torch.device("cpu")


def _cpu_policy_copy(source):
    # Adam is a plain policy attribute, not an nn.Module child. Excluding it
    # avoids copying or migrating its learned state, including CUDA moments.
    # A previous optimizer pass may leave non-leaf tensors in the temporary
    # distribution; rebuild that empty container instead of copying its graph.
    distribution = make_masked_proba_distribution(source.action_space)
    policy = deepcopy(source, memo={id(source.optimizer): None,
                                    id(source.action_dist): distribution}).to("cpu")
    policy.set_training_mode(False)
    policy.requires_grad_(False)
    # Callers construct the snapshot at a closed battle boundary. CUDA warmup
    # does not initialize this independent CPU policy's operators or layouts.
    # Complete the real CPU sampling/diagnostic paths before the next baseline.
    policy.cpu_inference_warmup = _warm_cpu_policy(policy)
    return policy


def _warm_cpu_policy(policy):
    """Prime batch-one CPU inference without spending the sampling RNG stream."""
    if next(policy.parameters()).device.type != "cpu":
        raise ValueError("CPU policy warmup requires the independent CPU snapshot")
    began = time.perf_counter()
    space = policy.observation_space
    if isinstance(space, gym.spaces.Dict):
        observation = {key: np.zeros((1, *child.shape), dtype=child.dtype)
                       for key, child in space.spaces.items()}
    else:
        observation = np.zeros((1, *space.shape), dtype=space.dtype)
    dimensions = np.asarray(policy.action_space.nvec, dtype=int)
    all_legal = np.ones((1, int(dimensions.sum())), dtype=bool)
    unique_none = np.zeros_like(all_legal)
    unique_none[0, np.r_[0, np.cumsum(dimensions)[:-1]]] = True
    forwards = 0
    # Explicit empty device list preserves only the CPU RNG and never initializes
    # or reads CUDA. It restores that stream even if a priming forward fails.
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        for _ in range(2):
            for masks in (all_legal, unique_none):
                for deterministic in (False, True):
                    tensor = obs_as_tensor(observation, torch.device("cpu"))
                    action, values, log_probabilities = policy(
                        tensor, deterministic=deterministic, action_masks=masks)
                    action.cpu().numpy()[0]
                    float(values[0].item())
                    float(log_probabilities[0].item())
                    # Frozen evaluation's first-choice audit and baseline critic
                    # have distinct methods; warm those before fresh observations.
                    distribution = policy.get_distribution(tensor, action_masks=masks)
                    distribution.distributions[-1].probs[0].detach().cpu().numpy()
                    policy.predict_values(tensor)[0].item()
                    forwards += 1
    return {"version": "closed_boundary_cpu_inference_warmup_v1",
            "device": "cpu", "seconds": time.perf_counter() - began,
            "forward_calls": forwards, "distribution_calls": forwards,
            "value_calls": forwards, "batch_size": 1,
            "mask_cases": ["all_legal", "unique_none"],
            "cpu_rng_preserved": True, "game_observation_used": False,
            "placement": "snapshot_creation_before_next_episode_baseline"}
