"""Actor/critic animation embeddings appended to the saved 7930 policy.

Exact dictionary indices enter embeddings only. All original parameter paths,
objects, Adam moments and the 7930 forward inputs survive the migration.
"""
from __future__ import annotations

from copy import deepcopy
import uuid

import numpy as np
import torch
from torch import nn
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer
from stable_baselines3.common.torch_layers import FlattenExtractor

from .animation_categories import (
    PREFIX_DIMENSION, TAIL_DIMENSION, TOKEN_OFFSETS, NUMERIC_OFFSETS, PAD_TOKEN, INVALID_TOKEN, APPENDED_NAMES,
    animation_category_observation_space, validate_animation_category_schema,
)
from .checkpoint import capture_rng_state, restore_rng_state
from .defense_semantic_policy import DefenseSemanticTurnExtractor, DefenseSemanticTurnMaskablePolicy
from .model_migration import parameter_hashes, optimizer_state_hashes
from .sprint_attack_distribution import SprintAttackPolicyMixin

VARIANT = "animation_category_actor_critic_residual_v1"
EMBEDDING_DIMENSION = 8
HIDDEN_SIZE = 32


class AnimationCategoryExtractor(DefenseSemanticTurnExtractor):
    def __init__(self, original, schema):
        nn.Module.__init__(self)
        vocabulary = validate_animation_category_schema(schema)
        self.policy_net, self.value_net = original.policy_net, original.value_net
        self.latent_dim_pi, self.latent_dim_vf = original.latent_dim_pi, original.latent_dim_vf
        for name in ("semantic_indices", "semantic_scales", "semantic_constants", "turn_indices",
                     "turn_candidate_vectors"):
            self.register_buffer(name, getattr(original, name))
        for name in ("turn_bit_weights", "turn_feature_table", "turn_speed_feature_indices"):
            self.register_buffer(name, getattr(original, name), persistent=False)
        self.semantic_policy, self.semantic_value = original.semantic_policy, original.semantic_value
        self.turn_policy, self.turn_value = original.turn_policy, original.turn_value
        parameter = next(self.policy_net.parameters())
        self.register_buffer("animation_token_indices", torch.tensor(
            [PREFIX_DIMENSION + index for index in TOKEN_OFFSETS], device=parameter.device, dtype=torch.long))
        self.register_buffer("animation_numeric_indices", torch.tensor(
            [PREFIX_DIMENSION + index for index in NUMERIC_OFFSETS], device=parameter.device, dtype=torch.long))
        self.animation_embedding = nn.Embedding(vocabulary.size, EMBEDDING_DIMENSION, padding_idx=PAD_TOKEN,
                                                device=parameter.device, dtype=parameter.dtype)
        dimension = len(TOKEN_OFFSETS) * EMBEDDING_DIMENSION + len(NUMERIC_OFFSETS)
        def branch(output):
            return nn.Sequential(nn.Linear(dimension, HIDDEN_SIZE, device=parameter.device, dtype=parameter.dtype),
                                 nn.Tanh(), nn.Linear(HIDDEN_SIZE, output, device=parameter.device,
                                                      dtype=parameter.dtype))
        self.animation_policy = branch(self.latent_dim_pi)
        self.animation_value = branch(self.latent_dim_vf)
        self.zero_animation_residual_outputs()
        self.train(original.training)

    def zero_animation_residual_outputs(self):
        for branch in (self.animation_policy, self.animation_value):
            nn.init.zeros_(branch[-1].weight)
            nn.init.zeros_(branch[-1].bias)
        with torch.no_grad():
            self.animation_embedding.weight[PAD_TOKEN].zero_()

    def zero_residual_outputs(self):
        super().zero_residual_outputs()
        self.zero_animation_residual_outputs()

    def animation_features(self, features):
        raw = features.index_select(-1, self.animation_token_indices)
        # Corrupt transport must never round/clamp into a real identity or
        # reach a numeric first layer. The explicit INVALID embedding is used.
        valid = (torch.isfinite(raw) & (raw == torch.floor(raw))
                 & (raw >= 0) & (raw < self.animation_embedding.num_embeddings))
        indices = torch.where(valid, raw, INVALID_TOKEN).long()
        categorical = self.animation_embedding(indices).flatten(start_dim=-2)
        numeric = features.index_select(-1, self.animation_numeric_indices)
        return torch.cat((categorical, numeric), dim=-1)

    def forward(self, features):
        prefix = features[..., :PREFIX_DIMENSION]
        semantic, turn = self.semantic_features(prefix), self.turn_features(prefix)
        animation = self.animation_features(features)
        return (self.policy_net(prefix) + self.semantic_policy(semantic) + self.turn_policy(turn)
                + self.animation_policy(animation),
                self.value_net(prefix) + self.semantic_value(semantic) + self.turn_value(turn)
                + self.animation_value(animation))

    def forward_actor(self, features):
        prefix = features[..., :PREFIX_DIMENSION]
        return (self.policy_net(prefix) + self.semantic_policy(self.semantic_features(prefix))
                + self.turn_policy(self.turn_features(prefix)) + self.animation_policy(self.animation_features(features)))

    def forward_critic(self, features):
        prefix = features[..., :PREFIX_DIMENSION]
        return (self.value_net(prefix) + self.semantic_value(self.semantic_features(prefix))
                + self.turn_value(self.turn_features(prefix)) + self.animation_value(self.animation_features(features)))


class AnimationCategoryMaskablePolicy(SprintAttackPolicyMixin, DefenseSemanticTurnMaskablePolicy):
    """Native MaskablePPO reconstruction with a strictly isolated 7930 prefix."""
    def __init__(self, *args, animation_category_schema, **kwargs):
        validate_animation_category_schema(animation_category_schema)
        self.animation_category_schema = deepcopy(animation_category_schema)
        self.sprint_attack_flag_index = PREFIX_DIMENSION + APPENDED_NAMES.index("self_running_attack_direction_guard")
        prefix = animation_category_schema["prefix_schema"]
        if kwargs.get("defense_semantic_schema") != prefix or kwargs.get("defense_turn_schema") != prefix:
            raise ValueError("saved semantic and turn schemas must remain exactly the 7930 prefix")
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self):
        dimension = self.features_dim
        if dimension != PREFIX_DIMENSION + TAIL_DIMENSION:
            raise ValueError("categorical policy requires its exact appended observation dimension")
        try:
            self.features_dim = PREFIX_DIMENSION
            super()._build_mlp_extractor()
        finally:
            self.features_dim = dimension
        self.mlp_extractor = AnimationCategoryExtractor(self.mlp_extractor, self.animation_category_schema)

    def _get_constructor_parameters(self):
        return {**super()._get_constructor_parameters(),
                "animation_category_schema": deepcopy(self.animation_category_schema)}


def migrate_animation_category_policy(model, *, observation_schema):
    """Explicit detached-checkpoint migration; never samples, resets or trains.

    The caller updates the fixed normalization manifest and creates a fresh
    matching environment after this returns. A partial old rollout is dropped.
    """
    rng = capture_rng_state()
    try:
        return _migrate(model, observation_schema)
    finally:
        restore_rng_state(rng)


def _migrate(model, schema):
    vocabulary = validate_animation_category_schema(schema)
    if not isinstance(model, MaskablePPO) or type(model.policy) is not DefenseSemanticTurnMaskablePolicy:
        raise ValueError("requires an existing 7930 DefenseSemanticTurn policy, exactly once")
    if model.get_env() is not None:
        raise ValueError("animation migration requires a detached checkpoint with env=None")
    if any(getattr(model, key, False) for key in ("_optimizer_tainted", "_architecture_migration_failed",
                                                "_observation_migration_failed", "_batch_ready")):
        raise ValueError("cannot migrate tainted parameters or a pending update")
    policy, prefix = model.policy, schema["prefix_schema"]
    if (policy.defense_semantic_schema != prefix or policy.defense_turn_schema != prefix
            or model.policy_kwargs.get("defense_semantic_schema") != prefix
            or model.policy_kwargs.get("defense_turn_schema") != prefix):
        raise ValueError("schema must contain exactly the saved semantic and turn 7930 prefix")
    if (type(policy.mlp_extractor) is not DefenseSemanticTurnExtractor
            or model.observation_space.shape != (PREFIX_DIMENSION,)
            or model.observation_space.dtype != np.float32
            or not np.array_equal(getattr(model.action_space, "nvec", None), [9, 3, 4])
            or type(policy.optimizer) is not torch.optim.Adam or len(policy.optimizer.param_groups) != 1
            or type(model.rollout_buffer) is not MaskableRolloutBuffer or model.get_vec_normalize_env() is not None):
        raise ValueError("requires original float32 7930 policy, [9,3,4], native Adam and masked buffer")
    if any(type(extractor) is not FlattenExtractor for extractor in
           (policy.features_extractor, policy.pi_features_extractor, policy.vf_features_extractor)):
        raise ValueError("requires preserved native FlattenExtractor")
    old = dict(policy.named_parameters())
    old_order = list(policy.parameters())
    group = policy.optimizer.param_groups[0]["params"]
    if len(group) != len(old_order) or any(current is not expected for current, expected in zip(group, old_order)):
        raise ValueError("optimizer membership/order must match saved policy parameters")
    scope = {name: parameter.requires_grad for name, parameter in old.items()}
    hashes, states = parameter_hashes(model), optimizer_state_hashes(model)
    counters = {key: getattr(model, key) for key in ("num_timesteps", "_n_updates", "_episode_num")}
    if hasattr(model, "boundary_policy_version"):
        counters["boundary_policy_version"] = model.boundary_policy_version
    old_variant = getattr(model, "policy_variant", "first_hidden_layernorm_tanh_v1")
    discarded = {"pos": model.rollout_buffer.pos, "full": model.rollout_buffer.full,
                 "last_observation_present": model._last_obs is not None}
    new_space = animation_category_observation_space(model.observation_space, schema)
    replacement = AnimationCategoryExtractor(policy.mlp_extractor, schema)
    new_buffer = MaskableRolloutBuffer(model.n_steps, new_space, model.action_space,
                                      model.device, gamma=model.gamma, gae_lambda=model.gae_lambda,
                                      n_envs=model.n_envs, **model.rollout_buffer_kwargs)
    try:
        policy.mlp_extractor = replacement
        policy.animation_category_schema = deepcopy(schema)
        policy.sprint_attack_flag_index = PREFIX_DIMENSION + APPENDED_NAMES.index("self_running_attack_direction_guard")
        policy.__class__ = AnimationCategoryMaskablePolicy
        model.policy_class = AnimationCategoryMaskablePolicy
        model.policy_kwargs = {**model.policy_kwargs, "animation_category_schema": deepcopy(schema)}
        model.observation_space = policy.observation_space = new_space
        policy.features_dim = new_space.shape[0]
        for extractor in (policy.features_extractor, policy.pi_features_extractor, policy.vf_features_extractor):
            extractor._features_dim = new_space.shape[0]
            extractor._observation_space = new_space
        policy.optimizer.param_groups[0]["params"] = list(policy.parameters())
        model.rollout_buffer = new_buffer
        model._last_obs = model._last_original_obs = None
        model._last_episode_starts = np.ones(model.n_envs, dtype=bool)
        if hasattr(model, "_batch_ready"):
            model._batch_ready = False
        now = dict(policy.named_parameters())
        if any(now[name] is not parameter or now[name].requires_grad != scope[name]
               for name, parameter in old.items()):
            raise RuntimeError("existing Parameter identity or frozen training scope changed")
        old_ids = {id(parameter) for parameter in old_order}
        preserved = [parameter for parameter in policy.parameters() if id(parameter) in old_ids]
        if len(preserved) != len(old_order) or any(a is not b for a, b in zip(preserved, old_order)):
            raise RuntimeError("existing relative parameter order changed")
        after_hashes = parameter_hashes(model)
        if any(after_hashes[name] != digest for name, digest in hashes.items()):
            raise RuntimeError("existing learned tensor or registered buffer changed")
        if optimizer_state_hashes(model)["state"] != states["state"]:
            raise RuntimeError("existing Adam state changed")
        if counters != {key: getattr(model, key) for key in counters}:
            raise RuntimeError("training counters changed")
        new_names = sorted(set(now) - set(old))
        if any(not now[name].requires_grad or now[name] in policy.optimizer.state for name in new_names):
            raise RuntimeError("new parameters must be trainable with empty Adam state")
        manifest = {"schema": VARIANT, "migration_id": uuid.uuid4().hex,
                    "source_policy_variant": old_variant, "observation_schema_sha256": schema["sha256"],
                    "vocabulary_sha256": vocabulary.manifest()["sha256"], "vocabulary_size": vocabulary.size,
                    "prefix_dimension": PREFIX_DIMENSION, "new_dimension": new_space.shape[0],
                    "embedding_dimension": EMBEDDING_DIMENSION, "hidden_size": HIDDEN_SIZE,
                    "new_parameter_names": new_names,
                    "new_parameter_count": sum(now[name].numel() for name in new_names),
                    "initial_logits_and_value_preserved": True,
                    "joint_probabilities_preserved_only_when_running_gate_inactive": True,
                    "direction_conditioned_tactic_mask": "running_requires_actual_and_sampled_W_WA_WD",
                    "existing_parameters_and_adam_preserved": True, "existing_training_scope_preserved": True,
                    "token_indices_embedding_only": True, "actor_and_critic_residual": True,
                    "new_adam_state": "empty", "residual_last_layer_initialization": "zero",
                    "rng_preserved": True, "counters": counters, "discarded_rollout": discarded,
                    "restart_requires_new_episode": True, "training_performed": False}
        model.animation_category_migration_manifest = deepcopy(manifest)
        model.policy_variant = old_variant + "+" + VARIANT
        return manifest
    except BaseException:
        model._architecture_migration_failed = True
        if hasattr(model, "_optimizer_tainted"):
            model._optimizer_tainted = True
        raise
