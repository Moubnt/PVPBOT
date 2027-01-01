"""Optional actor-only Light-candidate residual for the saved semantic policy.

Importing this module, constructing its policy, and performing its migration do
not create an environment, read a game state, send input, or optimize.  The
migration is deliberately checkpoint-only: it appends a zero-output actor
residual to an existing DefenseSemanticTurn policy while retaining every older
Parameter object, Adam entry, RNG state, and saved training scope.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import uuid

import numpy as np
import torch
from torch import nn
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer
from stable_baselines3.common.torch_layers import FlattenExtractor

from .checkpoint import capture_rng_state, restore_rng_state
from .defense_semantic_policy import (
    DefenseSemanticTurnExtractor,
    DefenseSemanticTurnMaskablePolicy,
    _schema_layout,
    semantic_selection,
)
from .model_migration import parameter_hashes, optimizer_state_hashes


VARIANT = "light_candidate_actor_residual_v1"
LIGHT_CANDIDATE_ORDER = ("roll", "light", "heavy")
LIGHT_CANDIDATE_WIDTH = 74
LIGHT_CANDIDATE_HIDDEN_SIZE = 32


def light_candidate_feature_selection(observation_schema, observation_dimension):
    """Locate the existing Light row and reuse the named semantic selection.

    This accepts only the current three-row candidate layout.  Candidate data
    are observable frame-table descriptions of already verified input-to-
    animation mappings; this branch neither changes the mapping, action mask,
    commands, nor makes a hit/damage prediction.  The current-frame semantic
    side is exactly ``semantic_selection`` (including its named scales).
    """
    semantic = semantic_selection(observation_schema, observation_dimension)
    base, total, _ = _schema_layout(observation_schema)
    if total != observation_dimension:
        raise ValueError("candidate schema and actual observation dimension differ")
    shape = base.get("candidate_shape")
    names = base.get("candidate_names")
    order = base.get("candidate_order")
    if (shape != [len(LIGHT_CANDIDATE_ORDER), LIGHT_CANDIDATE_WIDTH]
            or not isinstance(names, (list, tuple)) or len(names) != LIGHT_CANDIDATE_WIDTH
            or len(set(names)) != len(names) or names[0] != "mapping_valid"
            or tuple(order) != LIGHT_CANDIDATE_ORDER):
        raise ValueError("requires the named [roll, light, heavy] 3x74 candidate layout")
    candidate_offset = int(np.prod(base["short_shape"])) + int(np.prod(base["long_shape"]))
    light_row = LIGHT_CANDIDATE_ORDER.index("light")
    candidate_indices = list(range(candidate_offset + light_row * LIGHT_CANDIDATE_WIDTH,
                                   candidate_offset + (light_row + 1) * LIGHT_CANDIDATE_WIDTH))
    return {
        "candidate_names": list(names),
        "candidate_indices": candidate_indices,
        "candidate_order": list(LIGHT_CANDIDATE_ORDER),
        "candidate_row": light_row,
        "candidate_width": LIGHT_CANDIDATE_WIDTH,
        "semantic_selection": semantic,
        "source": {
            "mapping_valid_included": True,
            "candidate_mapping_or_mask_changed": False,
            "current_semantics_reuse_named_selection_and_scales": True,
            "actor_only": True,
            "predicted_hit_or_damage": False,
            "future_action_or_opponent_script_used": False,
        },
    }


class LightCandidateExtractor(DefenseSemanticTurnExtractor):
    """Preserve semantic/turn paths and add an initially inert actor residual."""

    def __init__(self, original, selection):
        # The parent constructor creates a turn branch, so do not invoke it:
        # every pre-existing module, buffer, Parameter and its ordering must
        # remain intact for Adam's positional native save/load mapping.
        nn.Module.__init__(self)
        self.policy_net, self.value_net = original.policy_net, original.value_net
        self.latent_dim_pi, self.latent_dim_vf = original.latent_dim_pi, original.latent_dim_vf
        for name in ("semantic_indices", "semantic_scales", "semantic_constants",
                     "turn_indices", "turn_candidate_vectors"):
            self.register_buffer(name, getattr(original, name))
        # These are deterministic turn lookup accelerators and deliberately
        # remain nonpersistent, exactly as on DefenseSemanticTurnExtractor.
        for name in ("turn_bit_weights", "turn_feature_table", "turn_speed_feature_indices"):
            self.register_buffer(name, getattr(original, name), persistent=False)
        self.semantic_policy, self.semantic_value = original.semantic_policy, original.semantic_value
        self.turn_policy, self.turn_value = original.turn_policy, original.turn_value
        parameter = next(self.policy_net.parameters())
        self.register_buffer("light_candidate_indices", torch.tensor(selection["candidate_indices"], dtype=torch.long,
                                                                        device=parameter.device))
        dimension = LIGHT_CANDIDATE_WIDTH + len(selection["semantic_selection"]["indices"]) + len(
            selection["semantic_selection"]["constants"])
        self.light_candidate_policy = nn.Sequential(
            nn.Linear(dimension, LIGHT_CANDIDATE_HIDDEN_SIZE, device=parameter.device, dtype=parameter.dtype),
            nn.Tanh(),
            nn.Linear(LIGHT_CANDIDATE_HIDDEN_SIZE, self.latent_dim_pi, device=parameter.device, dtype=parameter.dtype),
        )
        self.zero_light_candidate_residual_output()
        self.train(original.training)

    def zero_light_candidate_residual_output(self):
        nn.init.zeros_(self.light_candidate_policy[-1].weight)
        nn.init.zeros_(self.light_candidate_policy[-1].bias)

    def zero_residual_outputs(self):
        # The save/load constructor calls this after SB3's orthogonal init.
        super().zero_residual_outputs()
        self.zero_light_candidate_residual_output()

    def light_candidate_features(self, features):
        candidate = features.index_select(-1, self.light_candidate_indices)
        return torch.cat((candidate, self.semantic_features(features)), dim=-1)

    def forward(self, features):
        semantic, turn = self.semantic_features(features), self.turn_features(features)
        actor = (self.policy_net(features) + self.semantic_policy(semantic) + self.turn_policy(turn)
                 + self.light_candidate_policy(self.light_candidate_features(features)))
        critic = self.value_net(features) + self.semantic_value(semantic) + self.turn_value(turn)
        return actor, critic

    def forward_actor(self, features):
        return (self.policy_net(features) + self.semantic_policy(self.semantic_features(features))
                + self.turn_policy(self.turn_features(features))
                + self.light_candidate_policy(self.light_candidate_features(features)))

    def forward_critic(self, features):
        return (self.value_net(features) + self.semantic_value(self.semantic_features(features))
                + self.turn_value(self.turn_features(features)))


class LightCandidateMaskablePolicy(DefenseSemanticTurnMaskablePolicy):
    """Native save/load constructor for the opt-in actor-only candidate branch."""

    def __init__(self, *args, light_candidate_schema, light_candidate_hidden_size=LIGHT_CANDIDATE_HIDDEN_SIZE,
                 **kwargs):
        self.light_candidate_schema = deepcopy(light_candidate_schema)
        self.light_candidate_hidden_size = light_candidate_hidden_size
        if light_candidate_hidden_size != LIGHT_CANDIDATE_HIDDEN_SIZE:
            raise ValueError("Light candidate residual hidden size is fixed at 32")
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self):
        super()._build_mlp_extractor()
        selection = light_candidate_feature_selection(self.light_candidate_schema, self.features_dim)
        self.mlp_extractor = LightCandidateExtractor(self.mlp_extractor, selection)

    def _get_constructor_parameters(self):
        return {**super()._get_constructor_parameters(),
                "light_candidate_schema": deepcopy(self.light_candidate_schema),
                "light_candidate_hidden_size": self.light_candidate_hidden_size}


def migrate_light_candidate_policy(model, *, observation_schema):
    """Append the inert Light-candidate actor residual to a closed checkpoint.

    The model must be detached or attached only to a closed boundary env.  This
    callable does not train, reset, sample, or attach an environment.  It
    discards the old rollout and requires a fresh episode before any later
    training; it preserves the existing frozen scope such as
    ``mlp_extractor.semantic_policy.0`` unchanged.
    """
    rng = capture_rng_state()
    try:
        return _migrate(model, observation_schema)
    finally:
        restore_rng_state(rng)


def _migrate(model, observation_schema):
    if not isinstance(model, MaskablePPO) or type(model.policy) is not DefenseSemanticTurnMaskablePolicy:
        raise ValueError("requires an existing defense semantic-turn policy, exactly once")
    env = model.get_env()
    if env is not None and (getattr(env, "waiting_for_begin", False) is not True or getattr(env, "updating", True)):
        raise ValueError("Light candidate migration requires a detached model or closed boundary environment")
    if any(getattr(model, key, False) for key in ("_optimizer_tainted", "_architecture_migration_failed",
                                                  "_observation_migration_failed", "_batch_ready")):
        raise ValueError("cannot migrate tainted parameters or a pending update")
    policy = model.policy
    if (policy.defense_semantic_schema != observation_schema or policy.defense_turn_schema != observation_schema
            or model.policy_kwargs.get("defense_semantic_schema") != observation_schema
            or model.policy_kwargs.get("defense_turn_schema") != observation_schema):
        raise ValueError("candidate migration schema must exactly equal the saved semantic and turn schemas")
    if (type(policy.mlp_extractor) is not DefenseSemanticTurnExtractor
            or len(model.observation_space.shape) != 1 or model.observation_space.dtype != np.float32
            or model.observation_space.shape[0] != 7930
            or not np.array_equal(getattr(model.action_space, "nvec", None), [9, 3, 4])
            or type(policy.optimizer) is not torch.optim.Adam or len(policy.optimizer.param_groups) != 1
            or type(model.rollout_buffer) is not MaskableRolloutBuffer or model.get_vec_normalize_env() is not None):
        raise ValueError("requires the 7930 semantic-turn policy, float32 [9,3,4], native Adam and masked buffer")
    if any(type(extractor) is not FlattenExtractor for extractor in
           (policy.features_extractor, policy.pi_features_extractor, policy.vf_features_extractor)):
        raise ValueError("requires the preserved native FlattenExtractor")
    selection = light_candidate_feature_selection(observation_schema, model.observation_space.shape[0])
    old = dict(policy.named_parameters())
    old_parameter_order = list(policy.parameters())
    old_scope = {name: parameter.requires_grad for name, parameter in old.items()}
    if (len(policy.optimizer.param_groups[0]["params"]) != len(old_parameter_order)
            or any(current is not expected for current, expected in
                   zip(policy.optimizer.param_groups[0]["params"], old_parameter_order))):
        raise ValueError("optimizer membership/order must match semantic-turn policy parameters")
    before_parameters, before_optimizer = parameter_hashes(model), optimizer_state_hashes(model)
    counters = {key: getattr(model, key) for key in ("num_timesteps", "_n_updates", "_episode_num")}
    if hasattr(model, "boundary_policy_version"):
        counters["boundary_policy_version"] = model.boundary_policy_version
    old_variant = getattr(model, "policy_variant", "first_hidden_layernorm_tanh_v1")
    discarded = {"pos": model.rollout_buffer.pos, "full": model.rollout_buffer.full,
                 "last_observation_present": model._last_obs is not None}
    replacement = LightCandidateExtractor(policy.mlp_extractor, selection)
    new_buffer = MaskableRolloutBuffer(model.n_steps, model.observation_space, model.action_space,
                                       model.device, gamma=model.gamma, gae_lambda=model.gae_lambda,
                                       n_envs=model.n_envs, **model.rollout_buffer_kwargs)
    try:
        policy.mlp_extractor = replacement
        policy.light_candidate_schema = deepcopy(observation_schema)
        policy.light_candidate_hidden_size = LIGHT_CANDIDATE_HIDDEN_SIZE
        policy.__class__ = LightCandidateMaskablePolicy
        model.policy_class = LightCandidateMaskablePolicy
        model.policy_kwargs = {**model.policy_kwargs, "light_candidate_schema": deepcopy(observation_schema),
                               "light_candidate_hidden_size": LIGHT_CANDIDATE_HIDDEN_SIZE}
        policy.optimizer.param_groups[0]["params"] = list(policy.parameters())
        model.rollout_buffer = new_buffer
        model._last_obs = model._last_original_obs = None
        model._last_episode_starts = np.ones(model.n_envs, dtype=bool)
        if hasattr(model, "_batch_ready"):
            model._batch_ready = False
        now = dict(policy.named_parameters())
        if any(now[name] is not parameter for name, parameter in old.items()):
            raise RuntimeError("an existing semantic-turn Parameter object changed")
        # The new extractor child naturally appears before native action heads
        # in ``Module.parameters()``.  Its insertion may shift absolute slots,
        # but the complete old sequence must retain its relative order; the
        # rebuilt optimizer deliberately follows the constructor's exact
        # parameter order so native SB3 save/load maps it identically.
        old_ids = {id(parameter) for parameter in old_parameter_order}
        preserved_order = [parameter for parameter in policy.parameters() if id(parameter) in old_ids]
        if len(preserved_order) != len(old_parameter_order) or any(
                current is not expected for current, expected in zip(preserved_order, old_parameter_order)):
            raise RuntimeError("existing optimizer parameter order changed")
        if any(parameter_hashes(model)[name] != digest for name, digest in before_parameters.items()):
            raise RuntimeError("an existing learned tensor changed")
        if optimizer_state_hashes(model)["state"] != before_optimizer["state"]:
            raise RuntimeError("existing Adam state changed")
        if any(now[name].requires_grad is not frozen for name, frozen in old_scope.items()):
            raise RuntimeError("existing training scope changed")
        new_names = sorted(set(now) - set(old))
        if any(now[name] in policy.optimizer.state for name in new_names):
            raise RuntimeError("new candidate residual parameters inherited unrelated Adam state")
        if counters != {key: getattr(model, key) for key in counters}:
            raise RuntimeError("training counters changed")
        manifest = {
            "schema": VARIANT, "migration_id": uuid.uuid4().hex, "source_policy_variant": old_variant,
            "hidden_size": LIGHT_CANDIDATE_HIDDEN_SIZE,
            "observation_schema_sha256": hashlib.sha256(json.dumps(observation_schema, sort_keys=True).encode()).hexdigest(),
            "feature_selection": selection, "new_parameter_names": new_names,
            "new_parameter_count": sum(now[name].numel() for name in new_names),
            "existing_parameters_and_adam_preserved": True, "existing_training_scope_preserved": True,
            "new_adam_state": "empty", "initial_forward_function_preserved": True,
            "residual_last_layer_initialization": "zero", "actor_only_critic_unchanged": True,
            "rng_preserved": True, "counters": counters, "discarded_rollout": discarded,
            "restart_requires_new_episode": True, "training_performed": False,
        }
        model.light_candidate_migration_manifest = deepcopy(manifest)
        model.policy_variant = old_variant + "+" + VARIANT
        return manifest
    except BaseException:
        model._architecture_migration_failed = True
        if hasattr(model, "_optimizer_tainted"):
            model._optimizer_tainted = True
        raise
