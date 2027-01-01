"""One-time detached sprint-Hold logit initialization for DefenseSemanticPolicy.

This is an offline checkpoint transform.  It does not construct an environment,
sample actions, train, write files, or control a game.  The caller saves the
returned manifest with its new candidate, reconnects only at a fresh episode,
and runs an immediate pre-training evaluation.
"""
from __future__ import annotations

import math
from numbers import Real
import uuid

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer
from sb3_contrib.common.maskable.distributions import MaskableMultiCategoricalDistribution

from .checkpoint import capture_rng_state, restore_rng_state
from .defense_semantic_policy import DefenseSemanticMaskablePolicy
from .model_migration import optimizer_state_hashes, parameter_hashes


VARIANT = "sprint_hold_odds_prior_ln4_v1"
ACTION_DIMENSIONS = (9, 3, 4)
SPRINT_HOLD_LOGIT_INDEX = 10  # category offset 9 + Hold option 1
ODDS_MULTIPLIER = 4.0


def _evidence_source(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("evidence_source must be a nonempty string")
    return value.strip()


def migrate_sprint_hold_prior(model, *, odds_multiplier=ODDS_MULTIPLIER, evidence_source):
    """Multiply unmasked sprint-Hold/keep odds by four, exactly once.

    This only supports a detached v66 DefenseSemanticMaskablePolicy with the
    unchanged [9,3,4] head.  It changes ``action_net.bias[10]`` by ``ln(4)``;
    native masks, sampling, log probabilities and future learning remain
    untouched.  Existing weights, Adam state, counters and RNG survive.  Any
    old rollout buffer is discarded, so a fresh episode is mandatory.
    """
    rng = capture_rng_state()
    try:
        return _migrate(model, odds_multiplier, evidence_source)
    finally:
        restore_rng_state(rng)


def _migrate(model, odds_multiplier, evidence_source):
    if (not isinstance(odds_multiplier, Real) or isinstance(odds_multiplier, bool)
            or not math.isfinite(odds_multiplier) or float(odds_multiplier) != ODDS_MULTIPLIER):
        raise ValueError("this controlled migration accepts odds_multiplier=4.0 only")
    source = _evidence_source(evidence_source)
    if not isinstance(model, MaskablePPO) or type(model.policy) is not DefenseSemanticMaskablePolicy:
        raise ValueError("requires the detached v66 DefenseSemanticMaskablePolicy exactly")
    if model.get_env() is not None:
        raise ValueError("load an independent checkpoint with env=None before migration")
    if any(getattr(model, key, False) for key in (
        "_optimizer_tainted", "_architecture_migration_failed", "_observation_migration_failed",
        "_exploration_migration_failed", "_batch_ready")):
        raise ValueError("cannot migrate tainted/partially migrated parameters or a pending batch")
    if (getattr(model, "sprint_prior_manifest", None) is not None
            or getattr(model, "sprint_prior_variant", None) is not None
            or VARIANT in str(getattr(model, "policy_variant", ""))):
        raise ValueError("sprint-Hold prior migration is already recorded")
    policy = model.policy
    if (not isinstance(model.action_space, gym.spaces.MultiDiscrete)
            or not np.array_equal(model.action_space.nvec, ACTION_DIMENSIONS)
            or policy.action_space != model.action_space
            or type(policy.action_dist) is not MaskableMultiCategoricalDistribution
            or not np.array_equal(policy.action_dist.action_dims, ACTION_DIMENSIONS)):
        raise ValueError("requires the unchanged three action categories [9,3,4]")
    if (type(policy.action_net) is not nn.Linear or policy.action_net.out_features != 16
            or policy.action_net.bias is None or policy.action_net.bias.shape != (16,)
            or not policy.action_net.bias.is_floating_point()):
        raise ValueError("requires the native 16-logit Linear action head with bias")
    optimizer = policy.optimizer
    if (type(optimizer) is not torch.optim.Adam or len(optimizer.param_groups) != 1
            or type(model.rollout_buffer) is not MaskableRolloutBuffer
            or model.get_vec_normalize_env() is not None):
        raise ValueError("requires native Adam, one group, maskable buffer and fixed normalization")
    old_parameters = dict(policy.named_parameters())
    if set(optimizer.param_groups[0]["params"]) != set(old_parameters.values()):
        raise ValueError("optimizer parameter membership mismatch")
    bias = policy.action_net.bias
    delta = math.log(ODDS_MULTIPLIER)
    before_bias = bias.detach().clone()
    expected_bias = before_bias.clone()
    expected_bias[SPRINT_HOLD_LOGIT_INDEX] += delta
    if (not torch.isfinite(expected_bias).all()
            or expected_bias[SPRINT_HOLD_LOGIT_INDEX] == before_bias[SPRINT_HOLD_LOGIT_INDEX]):
        raise ValueError("sprint-Hold prior shift is nonfinite or not representable in the action bias dtype")
    before_parameters, before_optimizer = parameter_hashes(model), optimizer_state_hashes(model)
    counter_names = ["num_timesteps", "_n_updates", "_episode_num"]
    if hasattr(model, "boundary_policy_version"):
        counter_names.append("boundary_policy_version")
    counters = {name: getattr(model, name) for name in counter_names}
    discarded = {"buffer_size": model.rollout_buffer.buffer_size, "pos": model.rollout_buffer.pos,
                 "full": model.rollout_buffer.full, "last_observation_present": model._last_obs is not None}
    new_buffer = MaskableRolloutBuffer(model.n_steps, model.observation_space, model.action_space,
        model.device, gamma=model.gamma, gae_lambda=model.gae_lambda, n_envs=model.n_envs,
        **model.rollout_buffer_kwargs)
    try:
        with torch.no_grad():
            bias[SPRINT_HOLD_LOGIT_INDEX].add_(delta)
        model.rollout_buffer = new_buffer
        model._last_obs = model._last_original_obs = None
        model._last_episode_starts = np.ones(model.n_envs, dtype=bool)
        if hasattr(model, "_batch_ready"):
            model._batch_ready = False
        after_parameters = parameter_hashes(model)
        if (not torch.equal(bias, expected_bias)
                or any(after_parameters[name] != digest for name, digest in before_parameters.items()
                       if name != "action_net.bias")
                or any(dict(policy.named_parameters())[name] is not parameter
                       for name, parameter in old_parameters.items())):
            raise RuntimeError("more than action_net.bias[10] changed")
        if optimizer_state_hashes(model) != before_optimizer:
            raise RuntimeError("Adam state or parameter groups changed")
        if counters != {name: getattr(model, name) for name in counter_names}:
            raise RuntimeError("training counters changed")
        old_variant = str(getattr(model, "policy_variant", "DefenseSemanticPolicy-v66"))
        manifest = {
            "schema": "pvpbot2_sprint_hold_prior_migration_v1", "migration_id": uuid.uuid4().hex,
            "variant": VARIANT, "policy_variant_before": old_variant,
            "policy_variant_after": old_variant + "+" + VARIANT,
            "policy_class": f"{type(policy).__module__}.{type(policy).__name__}",
            "parameter": "action_net.bias", "index": SPRINT_HOLD_LOGIT_INDEX,
            "action_dimensions": list(ACTION_DIMENSIONS), "odds_multiplier": ODDS_MULTIPLIER,
            "delta_logit": delta, "evidence_source": source,
            "bias_before": float(before_bias[SPRINT_HOLD_LOGIT_INDEX].item()),
            "bias_after": float(bias[SPRINT_HOLD_LOGIT_INDEX].item()),
            "actual_delta_in_parameter_dtype": float((bias[SPRINT_HOLD_LOGIT_INDEX] - before_bias[SPRINT_HOLD_LOGIT_INDEX]).item()),
            "function_changed": True, "training_performed": False,
            "sampling": "unchanged native policy and native log_probability",
            "masks_changed": False, "probability_floor_or_clamp": False,
            "forced_actions": False, "sampled_actions_relabelled": False,
            "parameter_objects_preserved": True, "other_parameter_values_preserved": True,
            "optimizer_object_and_all_state_preserved": True, "counters": counters, "rng": "restored",
            "rollout_replay_allowed": False, "discarded_rollout": discarded,
            "restart_requires_new_episode": True, "immediate_pretraining_evaluation_required": True,
            "status": "initialization_candidate_not_certified",
            "old_parameter_hashes": before_parameters, "new_parameter_hashes": after_parameters,
        }
        model.sprint_prior_manifest = manifest
        model.sprint_prior_variant = VARIANT
        model.policy_variant = manifest["policy_variant_after"]
        return manifest
    except BaseException:
        model._sprint_prior_migration_failed = True
        model._optimizer_tainted = True
        raise
