"""Explicit first-hidden-layer normalization experiment for native MaskablePPO.

No environment, device control, training or I/O is started on import. Migration
keeps learned Linear/head parameters and their Adam moments, but deliberately
changes the forward function. It is a new candidate, never a lossless upgrade.
"""
from __future__ import annotations

import uuid

import numpy as np
import torch
from torch import nn
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from stable_baselines3.common.torch_layers import FlattenExtractor

from .checkpoint import capture_rng_state, restore_rng_state
from .model_migration import parameter_hashes, optimizer_state_hashes


VARIANT = "first_hidden_layernorm_tanh_v1"


def _normalizers(policy):
    result = []
    for branch in ("policy_net", "value_net"):
        sequence = getattr(policy.mlp_extractor, branch)
        if (type(sequence) is not nn.Sequential or len(sequence) != 4
                or type(sequence[0]) is not nn.Linear or type(sequence[1]) is not nn.Tanh
                or type(sequence[2]) is not nn.Linear or type(sequence[3]) is not nn.Tanh):
            raise ValueError("requires two ordinary Linear/Tanh layers in each branch")
        first = sequence[0]
        replacement = nn.Sequential(
            nn.LayerNorm(first.out_features, eps=1e-5, device=first.weight.device,
                         dtype=first.weight.dtype), nn.Tanh())
        replacement.train(sequence.training)
        result.append((sequence, replacement))
    return result


class FirstLayerNormMaskablePolicy(MaskableActorCriticPolicy):
    """Native heads/distribution; normalize first hidden preactivation only."""

    def _build_mlp_extractor(self):
        super()._build_mlp_extractor()
        for sequence, replacement in _normalizers(self):
            sequence[1] = replacement


def migrate_first_layernorm(model):
    """Opt in on a separately loaded, detached native checkpoint copy.

    Old Parameters, optimizer object, Adam moments, counters and RNG survive.
    New affine LayerNorm parameters start at gamma=1/beta=0, with empty Adam
    state. Rollout data are discarded. The next execution needs a fresh episode
    and frozen regression before any adoption claim.
    """
    rng = capture_rng_state()
    try:
        return _migrate(model)
    finally:
        restore_rng_state(rng)


def _migrate(model):
    if not isinstance(model, MaskablePPO) or type(model.policy) is not MaskableActorCriticPolicy:
        raise ValueError("requires an unmigrated native MaskablePPO MlpPolicy")
    if model.get_env() is not None:
        raise ValueError("load a separate checkpoint with env=None before migration")
    if any(getattr(model, name, False) for name in
           ("_optimizer_tainted", "_architecture_migration_failed", "_observation_migration_failed", "_batch_ready")):
        raise ValueError("cannot migrate tainted parameters or a pending optimization batch")
    policy = model.policy
    if (type(policy.optimizer) is not torch.optim.Adam or len(policy.optimizer.param_groups) != 1
            or type(model.rollout_buffer) is not MaskableRolloutBuffer
            or model.get_vec_normalize_env() is not None):
        raise ValueError("requires native Adam, one parameter group and a fixed-normalization maskable buffer")
    if any(type(extractor) is not FlattenExtractor for extractor in
           (policy.features_extractor, policy.pi_features_extractor, policy.vf_features_extractor)):
        raise ValueError("requires the unmodified FlattenExtractor")
    old_parameters = dict(policy.named_parameters())
    grouped = policy.optimizer.param_groups[0]["params"]
    if len(grouped) != len(old_parameters) or set(grouped) != set(old_parameters.values()):
        raise ValueError("optimizer parameter membership mismatch")
    plans = _normalizers(policy)
    before_parameters = parameter_hashes(model)
    before_optimizer = optimizer_state_hashes(model)
    counters = {key: getattr(model, key) for key in ("num_timesteps", "_n_updates", "_episode_num")}
    if hasattr(model, "boundary_policy_version"):
        counters["boundary_policy_version"] = model.boundary_policy_version
    discarded = dict(buffer_size=model.rollout_buffer.buffer_size, pos=model.rollout_buffer.pos,
                     full=model.rollout_buffer.full, last_observation_present=model._last_obs is not None)
    new_buffer = MaskableRolloutBuffer(model.n_steps, model.observation_space, model.action_space,
        model.device, gamma=model.gamma, gae_lambda=model.gae_lambda, n_envs=model.n_envs,
        **model.rollout_buffer_kwargs)
    try:
        for sequence, replacement in plans:
            sequence[1] = replacement
        # Reconstruction must create the same new modules and native parameter
        # order. Keeping this order also makes Adam save/load map by position.
        policy.__class__ = FirstLayerNormMaskablePolicy
        model.policy_class = FirstLayerNormMaskablePolicy
        policy.optimizer.param_groups[0]["params"] = list(policy.parameters())
        model.rollout_buffer = new_buffer
        model._last_obs = None
        model._last_original_obs = None
        model._last_episode_starts = np.ones(model.n_envs, dtype=bool)
        if hasattr(model, "_batch_ready"):
            model._batch_ready = False
        after_parameters = parameter_hashes(model)
        after_optimizer = optimizer_state_hashes(model)
        if any(after_parameters[name] != value for name, value in before_parameters.items()):
            raise RuntimeError("an existing learned parameter changed")
        if before_optimizer["state"] != after_optimizer["state"]:
            raise RuntimeError("existing Adam state changed")
        if counters != {key: getattr(model, key) for key in counters}:
            raise RuntimeError("training counters changed")
        new_names = sorted(set(after_parameters) - set(before_parameters))
        manifest = dict(schema="pvpbot2_explicit_architecture_migration_v1",
            migration_id=uuid.uuid4().hex, variant=VARIANT,
            policy_class=f"{type(policy).__module__}.{type(policy).__name__}",
            forward_function_preserved=False, observation_and_action_schema_unchanged=True,
            reason="test observed first-hidden Tanh saturation; cause not yet established",
            old_parameters_preserved=True, existing_adam_state_preserved=True,
            optimizer_object_preserved=True, new_parameter_names=new_names,
            new_parameters="first hidden actor/critic LayerNorm gamma=1,beta=0; empty Adam state",
            rng="restored", counters=counters, discarded_rollout=discarded,
            rollout_replay_allowed=False, restart_requires_new_episode=True,
            adoption_requires="frozen pre-training regression and real PPO/frozen comparisons",
            old_parameter_hashes=before_parameters, new_parameter_hashes=after_parameters)
        model.architecture_migration_manifest = manifest
        model.policy_variant = VARIANT
        return manifest
    except BaseException:
        model._architecture_migration_failed = True
        raise
