"""Opt-in one-time Roll-logit initialization on a detached checkpoint copy.

No defaults choose a target, no model/file is loaded, and no device or optimizer
is started. Native policy sampling, saved log probabilities and masks stay
native. This changes the policy function; it is neither a clamp nor a floor.
"""
from __future__ import annotations

from collections.abc import Mapping
import json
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
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy

from .checkpoint import capture_rng_state, restore_rng_state
from .layernorm_policy import FirstLayerNormMaskablePolicy, VARIANT as LAYERNORM_VARIANT
from .model_migration import optimizer_state_hashes, parameter_hashes


VARIANT = 'roll_logit_prior_shift_v1'
ACTION_DIMENSIONS = (9, 3, 4)
ROLL_LOGIT_INDEX = 13


def _probability(value, name):
    if (not isinstance(value, Real) or isinstance(value, bool)
            or not math.isfinite(value) or not 0 < value < 1):
        raise ValueError(f'{name} must be finite and strictly between zero and one')
    return float(value)


def _calibration(evidence):
    # This is an explicit caller attestation, not a claim to have opened or
    # verified the external real-observation calibration inside this helper.
    if (not isinstance(evidence, Mapping) or evidence.get('verified_by_caller') is not True
            or not isinstance(evidence.get('source'), str) or not evidence['source'].strip()):
        raise ValueError('calibration_evidence requires verified_by_caller=True and a nonempty source')
    try:
        return json.loads(json.dumps(dict(evidence), allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ValueError('calibration evidence must be finite JSON data') from error


def migrate_roll_prior(model, *, reference_probability, target_probability, calibration_evidence):
    """Lower Roll versus None odds once, without changing native sampling.

    Caller must independently load env=None, verify current-candidate real
    observation calibration, then explicitly supply both probabilities and a
    JSON evidence dict with ``verified_by_caller=True`` and ``source``. The
    helper performs no calibration I/O and has no preset reference/target.

    Only action_net.bias[13] changes by logit(target)-logit(reference). For an
    unmasked Roll/None pair, every state's odds are multiplied by exp(delta);
    target is achieved at the reference probability, not guaranteed at every
    state or as the mean over another trajectory. The target must be lower.

    Existing Parameter objects, all other entries, Adam state, counters and RNG
    are preserved; incompatible rollout data are discarded. The native actor
    can freely learn this bias later: there is no floor, clamp, extra mask,
    action macro or log-probability substitution. Save as a distinct candidate,
    reconnect at a fresh episode, and evaluate before adopting it.
    """
    rng = capture_rng_state()
    try:
        return _migrate(model, reference_probability, target_probability, calibration_evidence)
    finally:
        restore_rng_state(rng)


def _migrate(model, reference_probability, target_probability, calibration_evidence):
    reference = _probability(reference_probability, 'reference_probability')
    target = _probability(target_probability, 'target_probability')
    if target >= reference:
        raise ValueError('this low-Roll initialization requires target_probability < reference_probability')
    evidence = _calibration(calibration_evidence)
    if (not isinstance(model, MaskablePPO) or
            type(model.policy) not in (MaskableActorCriticPolicy, FirstLayerNormMaskablePolicy)):
        raise ValueError('requires native or explicitly supported LayerNorm MaskablePPO')
    if model.get_env() is not None:
        raise ValueError('load an independent checkpoint with env=None before migration')
    if any(getattr(model, key, False) for key in (
        '_optimizer_tainted', '_architecture_migration_failed', '_observation_migration_failed',
        '_exploration_migration_failed', '_batch_ready')):
        raise ValueError('cannot migrate tainted/partially migrated parameters or a pending batch')
    if (getattr(model, 'exploration_migration_manifest', None) is not None
            or getattr(model, 'exploration_variant', None) is not None
            or VARIANT in str(getattr(model, 'policy_variant', ''))):
        raise ValueError('Roll prior migration is already recorded; reload an unmigrated source')
    policy = model.policy
    if (not isinstance(model.action_space, gym.spaces.MultiDiscrete)
            or not np.array_equal(model.action_space.nvec, ACTION_DIMENSIONS)
            or policy.action_space != model.action_space
            or type(policy.action_dist) is not MaskableMultiCategoricalDistribution
            or not np.array_equal(policy.action_dist.action_dims, ACTION_DIMENSIONS)):
        raise ValueError('requires the unchanged three action categories [9,3,4]')
    if (type(policy.action_net) is not nn.Linear or policy.action_net.out_features != 16
            or policy.action_net.bias is None or policy.action_net.bias.shape != (16,)
            or not policy.action_net.bias.is_floating_point()):
        raise ValueError('requires the native 16-logit Linear action head with bias')
    optimizer = policy.optimizer
    if (type(optimizer) is not torch.optim.Adam or len(optimizer.param_groups) != 1
            or type(model.rollout_buffer) is not MaskableRolloutBuffer
            or model.get_vec_normalize_env() is not None):
        raise ValueError('requires native Adam, one group, maskable buffer and fixed normalization')
    old_parameters = dict(policy.named_parameters())
    grouped = optimizer.param_groups[0]['params']
    if len(grouped) != len(old_parameters) or set(grouped) != set(old_parameters.values()):
        raise ValueError('optimizer parameter membership mismatch')
    delta = math.log(target) - math.log1p(-target) - math.log(reference) + math.log1p(-reference)
    bias = policy.action_net.bias
    before_bias = bias.detach().clone()
    expected_bias = before_bias.clone()
    expected_bias[ROLL_LOGIT_INDEX] += delta
    if (not torch.isfinite(expected_bias).all()
            or expected_bias[ROLL_LOGIT_INDEX] == before_bias[ROLL_LOGIT_INDEX]):
        raise ValueError('prior shift is nonfinite or not representable in the action bias dtype')
    before_parameters = parameter_hashes(model)
    before_optimizer = optimizer_state_hashes(model)
    counter_names = ['num_timesteps', '_n_updates', '_episode_num']
    if hasattr(model, 'boundary_policy_version'):counter_names.append('boundary_policy_version')
    counters = {key:getattr(model, key) for key in counter_names}
    old_variant = getattr(model, 'policy_variant',
        LAYERNORM_VARIANT if type(policy) is FirstLayerNormMaskablePolicy else 'native_mlp_tanh')
    variant = str(old_variant) + '+' + VARIANT
    discarded = {'buffer_size':model.rollout_buffer.buffer_size,'pos':model.rollout_buffer.pos,
                 'full':model.rollout_buffer.full,'last_observation_present':model._last_obs is not None}
    new_buffer = MaskableRolloutBuffer(model.n_steps, model.observation_space, model.action_space,
        model.device, gamma=model.gamma, gae_lambda=model.gae_lambda, n_envs=model.n_envs,
        **model.rollout_buffer_kwargs)
    try:
        with torch.no_grad():
            bias[ROLL_LOGIT_INDEX].add_(delta)
        model.rollout_buffer = new_buffer
        model._last_obs = model._last_original_obs = None
        model._last_episode_starts = np.ones(model.n_envs, dtype=bool)
        if hasattr(model, '_batch_ready'):model._batch_ready = False
        after_parameters = parameter_hashes(model)
        if (not torch.equal(bias, expected_bias)
                or any(after_parameters[name] != value for name,value in before_parameters.items()
                       if name != 'action_net.bias')
                or any(dict(policy.named_parameters())[name] is not parameter
                       for name,parameter in old_parameters.items())):
            raise RuntimeError('more than the declared Roll bias entry changed')
        if optimizer_state_hashes(model) != before_optimizer:
            raise RuntimeError('Adam state or parameter groups changed')
        if counters != {key:getattr(model,key) for key in counter_names}:
            raise RuntimeError('training counters changed')
        manifest = {
            'schema':'pvpbot2_explicit_exploration_migration_v1','migration_id':uuid.uuid4().hex,
            'variant':VARIANT,'policy_variant_before':old_variant,'policy_variant_after':variant,
            'policy_class':f'{type(policy).__module__}.{type(policy).__name__}',
            'parameter':'action_net.bias','index':ROLL_LOGIT_INDEX,
            'action_dimensions':list(ACTION_DIMENSIONS),'reference_probability':reference,
            'target_probability_at_reference':target,'delta_logit':delta,
            'bias_before':float(before_bias[ROLL_LOGIT_INDEX].item()),
            'bias_after':float(bias[ROLL_LOGIT_INDEX].item()),
            'actual_delta_in_parameter_dtype':float((bias[ROLL_LOGIT_INDEX]-before_bias[ROLL_LOGIT_INDEX]).item()),
            'calibration_evidence':evidence,'calibration_source_verified_by_helper':False,
            'calibration_contract':'caller verified on current-candidate real observations; target is not a per-state/empirical-mean guarantee',
            'forward_function_preserved':False,'new_SGD_updates':0,
            'parameter_objects_preserved':True,'other_parameter_values_preserved':True,
            'optimizer_object_and_all_state_preserved':True,'counters':counters,'rng':'restored',
            'sampling':'unchanged native policy and native log_probability',
            'masks_changed':False,'probability_floor_or_clamp':False,'forced_actions':False,
            'rollout_replay_allowed':False,'discarded_rollout':discarded,
            'restart_requires_new_episode':True,'status':'exploration_candidate_not_certified',
            'old_parameter_hashes':before_parameters,'new_parameter_hashes':after_parameters,
        }
        model.exploration_migration_manifest = manifest
        model.exploration_variant = VARIANT
        model.policy_variant = variant
        return manifest
    except BaseException:
        model._exploration_migration_failed = True
        model._optimizer_tainted = True
        raise
