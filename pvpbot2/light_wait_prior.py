"""One-time detached initialization for an explicit Light-Wait tactic slot.

This module only transforms a clean saved model in memory.  It does not build
an environment, sample actions, train, perform I/O, or change runtime masks.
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
from .defense_semantic_policy import DefenseSemanticTurnMaskablePolicy
from .model_migration import optimizer_state_hashes, parameter_hashes


VARIANT = "explicit_light_wait_prior_v1"
ACTION_DIMENSIONS = (9, 3, 4)
NONE_INDEX = 12
WAIT_INDEX = 15
WAIT_SLOT = 3
DEFAULT_WAIT_TO_NONE_ODDS = .25


def _source(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("evidence_source must be a nonempty string")
    return value.strip()


def _odds(value):
    if (not isinstance(value, Real) or isinstance(value, bool)
            or not math.isfinite(value) or value <= 0):
        raise ValueError("wait_to_none_odds must be finite and positive")
    return float(value)


def _bias_shift(value):
    if (not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value)):
        raise ValueError("none_bias_shift must be finite")
    return float(value)


def migrate_explicit_light_wait(model, *, wait_to_none_odds=DEFAULT_WAIT_TO_NONE_ODDS,
                                none_bias_shift=0., evidence_source):
    """Initialize slot 3 with constant Wait/None odds while preserving all else.

    ``none_bias_shift`` is first added to tactic-None's bias without changing
    its weight or Adam moments.  The Wait row is then copied from the updated
    tactic-None function and shifted by ``log(wait_to_none_odds)``.  Thus when
    both are unmasked their odds are constant in every state.  These are
    learnable initializations, not runtime floors; native PPO may freely change
    both rows later.  The default zero shift preserves the previous behavior.
    """
    rng = capture_rng_state()
    try:
        return _migrate(model, _odds(wait_to_none_odds), _bias_shift(none_bias_shift),
                        _source(evidence_source))
    finally:
        restore_rng_state(rng)


def _migrate(model, odds, none_bias_shift, evidence_source):
    if not isinstance(model, MaskablePPO) or type(model.policy) is not DefenseSemanticTurnMaskablePolicy:
        raise ValueError("requires detached DefenseSemanticTurnMaskablePolicy exactly")
    if model.get_env() is not None:
        raise ValueError("load an independent checkpoint with env=None before migration")
    if any(getattr(model, name, False) for name in (
            "_optimizer_tainted", "_architecture_migration_failed", "_observation_migration_failed",
            "_exploration_migration_failed", "_light_wait_prior_migration_failed", "_batch_ready")):
        raise ValueError("cannot migrate tainted/partially migrated parameters or a pending batch")
    if (getattr(model, "light_wait_prior_manifest", None) is not None
            or getattr(model, "light_wait_action_contract", None) is not None
            or VARIANT in str(getattr(model, "policy_variant", ""))):
        raise ValueError("explicit Light-Wait prior migration is already recorded")
    if tuple(model.observation_space.shape) != (7930,) or model.observation_space.dtype != np.float32:
        raise ValueError("requires the migrated 7930-float32 Light-Wait observation")
    policy = model.policy
    if (not isinstance(model.action_space, gym.spaces.MultiDiscrete)
            or not np.array_equal(model.action_space.nvec, ACTION_DIMENSIONS)
            or policy.action_space != model.action_space
            or type(policy.action_dist) is not MaskableMultiCategoricalDistribution
            or not np.array_equal(policy.action_dist.action_dims, ACTION_DIMENSIONS)):
        raise ValueError("requires the unchanged action categories [9,3,4]")
    head = policy.action_net
    if (type(head) is not nn.Linear or head.out_features != 16 or head.bias is None
            or head.weight.ndim != 2 or head.bias.shape != (16,)
            or not head.weight.is_floating_point() or not head.bias.is_floating_point()):
        raise ValueError("requires the native 16-logit floating Linear action head")
    optimizer = policy.optimizer
    if (type(optimizer) is not torch.optim.Adam or len(optimizer.param_groups) != 1
            or type(model.rollout_buffer) is not MaskableRolloutBuffer
            or model.get_vec_normalize_env() is not None):
        raise ValueError("requires native Adam, one group, maskable buffer and fixed normalization")
    if (model.rollout_buffer.pos != 0 or model.rollout_buffer.full
            or model._last_obs is not None or model._last_original_obs is not None):
        raise ValueError("requires an empty rollout and fresh-episode detached checkpoint")
    parameters = dict(policy.named_parameters())
    if set(optimizer.param_groups[0]["params"]) != set(parameters.values()):
        raise ValueError("optimizer parameter membership mismatch")
    for parameter, shape in ((head.weight, head.weight.shape), (head.bias, head.bias.shape)):
        state = optimizer.state.get(parameter)
        if (not isinstance(state, dict) or set(state) != {"step", "exp_avg", "exp_avg_sq"}
                or state["exp_avg"].shape != shape or state["exp_avg_sq"].shape != shape):
            raise ValueError("action head requires complete native Adam moments")

    before_parameters = parameter_hashes(model)
    before_optimizer = optimizer_state_hashes(model)
    before_weight, before_bias = head.weight.detach().clone(), head.bias.detach().clone()
    weight_state = optimizer.state[head.weight]
    bias_state = optimizer.state[head.bias]
    old_weight_state = {name: value.detach().clone() for name, value in weight_state.items()}
    old_bias_state = {name: value.detach().clone() for name, value in bias_state.items()}
    parameter_objects = dict(parameters)
    optimizer_object = optimizer
    counter_names = ["num_timesteps", "_n_updates", "_episode_num"]
    if hasattr(model, "boundary_policy_version"):
        counter_names.append("boundary_policy_version")
    counters = {name: getattr(model, name) for name in counter_names}
    delta = math.log(odds)
    expected_weight = before_weight.clone(); expected_weight[WAIT_INDEX].copy_(before_weight[NONE_INDEX])
    expected_bias = before_bias.clone(); expected_bias[NONE_INDEX] += none_bias_shift
    expected_bias[WAIT_INDEX] = expected_bias[NONE_INDEX] + delta
    if not torch.isfinite(expected_weight).all() or not torch.isfinite(expected_bias).all():
        raise ValueError("Light-Wait prior is nonfinite in the action-head dtype")
    old_variant = str(getattr(model, "policy_variant", "DefenseSemanticTurnMaskablePolicy"))
    contract = {
        "schema": "pvpbot2_explicit_light_wait_action_contract_v1", "mode": "explicit",
        "category": "tactic", "slot": WAIT_SLOT, "flat_logit_index": WAIT_INDEX,
        "none_slot": 0, "none_flat_logit_index": NONE_INDEX,
        "runtime_probability_floor_or_clamp": False, "forced_selection": False,
    }
    try:
        with torch.no_grad():
            head.bias[NONE_INDEX].add_(none_bias_shift)
            head.weight[WAIT_INDEX].copy_(head.weight[NONE_INDEX])
            head.bias[WAIT_INDEX].copy_(head.bias[NONE_INDEX] + delta)
            weight_state["exp_avg"][WAIT_INDEX].zero_()
            weight_state["exp_avg_sq"][WAIT_INDEX].zero_()
            bias_state["exp_avg"][WAIT_INDEX].zero_()
            bias_state["exp_avg_sq"][WAIT_INDEX].zero_()
        if not torch.equal(head.weight, expected_weight) or not torch.equal(head.bias, expected_bias):
            raise RuntimeError("action-head Wait row does not match the declared initialization")
        if any(dict(policy.named_parameters())[name] is not parameter
               for name, parameter in parameter_objects.items()) or policy.optimizer is not optimizer_object:
            raise RuntimeError("parameter or optimizer object identity changed")
        after_parameters = parameter_hashes(model)
        changed = {"action_net.weight", "action_net.bias"}
        if any(after_parameters[name] != digest for name, digest in before_parameters.items() if name not in changed):
            raise RuntimeError("an undeclared parameter changed")
        for name in ("exp_avg", "exp_avg_sq"):
            if (not torch.equal(weight_state[name][:WAIT_INDEX], old_weight_state[name][:WAIT_INDEX])
                    or not torch.equal(bias_state[name][:WAIT_INDEX], old_bias_state[name][:WAIT_INDEX])
                    or not torch.equal(weight_state[name][WAIT_INDEX + 1:], old_weight_state[name][WAIT_INDEX + 1:])
                    or not torch.equal(bias_state[name][WAIT_INDEX + 1:], old_bias_state[name][WAIT_INDEX + 1:])):
                raise RuntimeError("Adam state outside the new Wait row changed")
            if torch.count_nonzero(weight_state[name][WAIT_INDEX]) or torch.count_nonzero(bias_state[name][WAIT_INDEX]):
                raise RuntimeError("new Wait-row Adam moments were not cleared")
        if (not torch.equal(weight_state["step"], old_weight_state["step"])
                or not torch.equal(bias_state["step"], old_bias_state["step"])):
            raise RuntimeError("shared Adam step changed")
        # Hashes intentionally differ only for action-head moment tensors.
        after_optimizer = optimizer_state_hashes(model)
        if counters != {name: getattr(model, name) for name in counter_names}:
            raise RuntimeError("training counters changed")
        manifest = {
            "schema": "pvpbot2_explicit_light_wait_prior_migration_v1",
            "migration_id": uuid.uuid4().hex, "variant": VARIANT,
            "policy_variant_before": old_variant, "policy_variant_after": old_variant + "+" + VARIANT,
            "policy_class": f"{type(policy).__module__}.{type(policy).__name__}",
            "action_dimensions": list(ACTION_DIMENSIONS), "none_index": NONE_INDEX,
            "wait_index": WAIT_INDEX, "wait_slot": WAIT_SLOT, "wait_to_none_odds": odds,
            "delta_log_odds": delta, "none_bias_shift": none_bias_shift,
            "none_bias_before": float(before_bias[NONE_INDEX].item()),
            "none_bias_after": float(head.bias[NONE_INDEX].item()),
            "wait_bias_after": float(head.bias[WAIT_INDEX].item()), "evidence_source": evidence_source,
            "initialization": "shift_None_bias_then_copy_None_weight_to_Wait_and_add_log_odds_to_Wait_bias",
            "none_weight_changed": False, "none_bias_changed": none_bias_shift != 0.,
            "roll_light_logits_changed": False, "runtime_probability_floor_or_clamp": False,
            "forced_actions": False, "sampled_actions_relabelled": False,
            "parameter_objects_preserved": True, "other_parameter_values_preserved": True,
            "optimizer_object_preserved": True,
            "adam_change": "Wait row exp_avg/exp_avg_sq zeroed; shared tensor step and all other rows preserved",
            "counters": counters, "rng": "restored", "training_performed": False,
            "rollout_replay_allowed": False, "source_rollout_was_empty": True,
            "restart_requires_new_episode": True, "immediate_pretraining_evaluation_required": True,
            "status": "initialization_candidate_not_certified", "action_contract": contract,
            "old_parameter_hashes": before_parameters, "new_parameter_hashes": after_parameters,
            "old_optimizer_hashes": before_optimizer, "new_optimizer_hashes": after_optimizer,
        }
        model.light_wait_action_contract = contract
        model.light_wait_prior_manifest = manifest
        model.policy_variant = manifest["policy_variant_after"]
        return manifest
    except BaseException:
        model._light_wait_prior_migration_failed = True
        model._optimizer_tainted = True
        raise
