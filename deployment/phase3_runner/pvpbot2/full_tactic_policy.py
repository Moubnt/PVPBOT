"""Append-only full-tactic policy migration; no game, input, I/O or training.

The 8433-dimensional categorical prefix and its learned parameters stay intact.
Appended numeric observations enter zero-output residual branches. Newly opened
tactics start at 1% of None's unnormalized probability, with no probability floor.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
import uuid

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer
from stable_baselines3.common.torch_layers import FlattenExtractor

from .animation_categories import validate_animation_category_schema
from .animation_category_policy import AnimationCategoryExtractor, AnimationCategoryMaskablePolicy
from .checkpoint import capture_rng_state, restore_rng_state
from .model_migration import optimizer_state_hashes, parameter_hashes
from .sprint_attack_distribution import (
    SprintAttackDistribution, sprint_attack_context_from_observation, sprint_attack_observation_layout,
)

SCHEMA = "pvpbot2_observation_v7_full_tactics"
VARIANT = "full_tactic_actor_critic_residual_v1"
PREFIX_DIMENSION = 8433
ACTION_DIMS = (9, 3, 15)
TACTIC_NAMES = ("none", "roll", "light", "heavy_tap", "heavy_hold", "heavy_release",
                "skill_tap", "skill_hold", "skill_release", "guard_tap", "guard_hold",
                "guard_release", "jump", "crouch", "charge_evade")
REQUIRED_FEATURE = "self_w_held_100ms"
GUARD_RESET_FEATURE = "self_guard_reset_attack_ready"
NEW_TACTIC_NONE_RATIO = .01
HIDDEN_SIZE = 32
SOURCE_ACTION_SEMANTICS = 'pvpbot2_legacy_slot3_semantics_v1'
HEAD_LAYOUT_V1 = 'legacy16_extra11_v1'
HEAD_LAYOUT_V2 = 'legacy15_new12_v2'
TACTIC_ONLY_RESIDUAL_V1 = 'normalized_actor_and_tail_tactic15_v1'
SPRINT_ONLY_RESIDUAL_V1 = 'normalized_actor_and_tail_sprint3_v1'
HEAD_INPUT_SCALE_VERSION = 'full_tactic_head_input_scale512_v1'
HEAD_OPTIMIZER_SCALE_VERSION = 'scale512_adam_coordinate_v1'
HEAD_RANK1_VERSION = 'semantic_rank1_scale512_fp64_v1'
SEMANTIC_ACTOR_FIRST_LR_VERSION = 'semantic_actor_first_lr_0p01_v1'
SEMANTIC_ACTOR_FIRST_LR_MULTIPLIER = .01
DEFENSE_ROLL_READOUT_LR_VERSION = 'direct_roll_readout_adam_lr_multiplier_v1'
DEFENSE_ROLL_READOUT_LR_CHOICES = (10., 30.)
SEMANTIC_ACTOR_FIRST_PARAMETERS = ('mlp_extractor.semantic_policy.0.weight',
                                 'mlp_extractor.semantic_policy.0.bias')
FP_FEATURES = ('self_fp_fraction', 'self_fp_valid', 'enemy_fp_fraction', 'enemy_fp_valid')
FP_VALID_FEATURES = ('self_fp_valid', 'enemy_fp_valid')


def validate_source_action_semantics(contract):
    """Slot numbering is transport, never sufficient proof of action meaning."""
    if (not isinstance(contract, dict) or contract.get('schema') != SOURCE_ACTION_SEMANTICS
            or contract.get('slot3_semantic') not in ('disabled', 'wait_light', 'heavy_tap')
            or type(contract.get('slot3_enabled')) is not bool or not contract.get('evidence')
            or (contract['slot3_semantic'] == 'disabled' and contract['slot3_enabled'])):
        raise ValueError('Unknown or inconsistent legacy slot3 action semantics; explicit source evidence required')
    return deepcopy(contract)


def source_action_semantics_from_manifest(manifest):
    """Read the verified checkpoint's actual enabled actions, not its new profile."""
    actual = manifest.get('actual_live_configuration', {}) if isinstance(manifest, dict) else {}
    tactics = actual.get('D_execution', {}).get('tactics')
    explicit = manifest.get('source_action_semantics') if isinstance(manifest, dict) else None
    if tactics is None:
        return validate_source_action_semantics(explicit)
    if (not isinstance(tactics, list) or not tactics or any(type(t) is not str for t in tactics)
            or len(set(tactics)) != len(tactics) or 'none' not in tactics
            or set(tactics) - {'none', 'roll', 'light', 'heavy', 'heavy_tap', 'wait_light'}
            or len(set(tactics) & {'heavy', 'heavy_tap', 'wait_light'}) > 1):
        raise ValueError('Unknown legacy enabled tactic list in source manifest')
    semantic = ('heavy_tap' if set(tactics) & {'heavy', 'heavy_tap'} else
                'wait_light' if 'wait_light' in tactics else 'disabled')
    choice = actual.get('light_wait_choice', {})
    if choice.get('slot3_open') is True and semantic != 'wait_light':
        raise ValueError('Source WaitLight mapping conflicts with enabled slot3 semantics')
    result = validate_source_action_semantics(dict(schema=SOURCE_ACTION_SEMANTICS,
        slot3_semantic=semantic, slot3_enabled=semantic != 'disabled', evidence={
            'source': 'verified_checkpoint_manifest.actual_live_configuration.D_execution.tactics',
            'enabled_tactics': list(tactics), 'light_wait_mode': choice.get('mode'),
            'light_wait_slot3_open': choice.get('slot3_open')}))
    if explicit is not None:
        supplied = validate_source_action_semantics(explicit)
        if any(supplied[key] != result[key] for key in ('slot3_semantic', 'slot3_enabled')):
            raise ValueError('Explicit source semantics conflict with actual live configuration')
    return result


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def make_full_tactic_schema(prefix_schema, appended_names, *, feature_bounds=None, resource_action=False):
    """Lock caller-owned numeric semantics without moving any prefix field.

    Names must express observed state, validity, and normalized table semantics;
    raw animation identities remain in the existing categorical embedding path.
    Bounds default to [-1,1]. Out-of-range values are rejected, never clipped.
    """
    validate_animation_category_schema(prefix_schema)
    if prefix_schema["flat_shape"] != [PREFIX_DIMENSION]:
        raise ValueError("full tactics require the exact 8433 categorical prefix")
    names = list(appended_names)
    if (not names or any(type(name) is not str or not name for name in names)
            or len(set(names)) != len(names) or REQUIRED_FEATURE not in names):
        raise ValueError("unique nonempty feature names including self_w_held_100ms required")
    if set(names) & set(FP_FEATURES) and tuple(names[-4:]) != FP_FEATURES:
        raise ValueError('FP resource fields must be the complete ordered four-field suffix')
    bounds = ([[0., 1.] if name in FP_FEATURES else [-1., 1.] for name in names]
              if feature_bounds is None else [list(pair) for pair in feature_bounds])
    if (len(bounds) != len(names) or any(len(pair) != 2 or any(
            isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in pair)
            or pair[0] > pair[1] for pair in bounds)):
        raise ValueError("one finite ordered low/high bound per appended feature required")
    value = {"schema": SCHEMA, "prefix_schema": deepcopy(prefix_schema),
             "prefix_dimension": PREFIX_DIMENSION, "flat_shape": [PREFIX_DIMENSION + len(names)],
             "appended_names": names, "feature_bounds": bounds, "action_dimensions": list(ACTION_DIMS),
             "tactic_names": list(TACTIC_NAMES), "target_period_s": prefix_schema.get("control_period_s", .05),
             "sprint_attack_gate": "Light_HeavyTap_HeavyHold_require_sampled_W_and_actual_W_100ms",
             "standing_none_space_exception_preserved": True,
             "transport": "appended_numeric_observations_only_prefix_categories_unchanged"}
    if GUARD_RESET_FEATURE in names:
        value["guard_reset_attack_exception"] = {
            "feature": GUARD_RESET_FEATURE,
            "evidence": "runs/live/full_tactics_probe_004/probe_result.json:cases_0_to_2",
            "semantics": "observed_reviewed_guard_upper_and_body_with_RightAttack_permission",
            "effect": "exclude_locomotion_sprint_intent_only_actual_running_stays_gated"}
    if resource_action:
        from .fp_resource import VERSION as RESOURCE_VERSION
        value.update(action_dimensions=[9,3,16], tactic_names=[*TACTIC_NAMES, 'blue_flask'],
                     resource_action_version=RESOURCE_VERSION)
    return {**value, "sha256": _hash(value)}


def validate_full_tactic_schema(schema):
    if not isinstance(schema, dict) or schema.get("schema") != SCHEMA:
        raise ValueError("full tactic appended schema required")
    expected = make_full_tactic_schema(schema.get("prefix_schema"), schema.get("appended_names", ()),
                                      feature_bounds=schema.get("feature_bounds"),
                                      resource_action=schema.get('resource_action_version') is not None)
    if expected != schema:
        raise ValueError("full tactic schema or fingerprint mismatch")
    return schema


def full_tactic_observation_space(prefix_box, schema):
    validate_full_tactic_schema(schema)
    if not isinstance(prefix_box, gym.spaces.Box) or prefix_box.shape != (PREFIX_DIMENSION,) or prefix_box.dtype != np.float32:
        raise ValueError("full tactics require original float32 8433 Box")
    bounds = np.asarray(schema["feature_bounds"], dtype=np.float32)
    return gym.spaces.Box(np.concatenate((prefix_box.low, bounds[:, 0])),
                          np.concatenate((prefix_box.high, bounds[:, 1])), dtype=np.float32)


def append_full_tactic_observation(prefix, features, schema):
    """Strict transport: every named field must be provided, including unknown validity."""
    validate_full_tactic_schema(schema)
    prefix = np.asarray(prefix)
    names = schema["appended_names"]
    if prefix.shape != (PREFIX_DIMENSION,) or prefix.dtype != np.float32:
        raise ValueError("unchanged float32 8433 observation prefix required")
    if not isinstance(features, dict) or set(features) != set(names):
        raise ValueError("exact named feature mapping required; missing fields cannot become known zero")
    tail = np.asarray([features[name] for name in names], dtype=np.float32)
    bounds = np.asarray(schema["feature_bounds"], dtype=np.float32)
    if not np.isfinite(tail).all() or (tail < bounds[:, 0]).any() or (tail > bounds[:, 1]).any():
        raise ValueError("appended observation must be finite and within saved bounds")
    for name in (REQUIRED_FEATURE, GUARD_RESET_FEATURE, *FP_VALID_FEATURES):
        if name in names and tail[names.index(name)] not in (0, 1):
            raise ValueError(f"{name} is an observed boolean, not a duration or estimate")
    return np.concatenate((prefix, tail))


@dataclass(frozen=True, init=False)
class CompiledFullTacticObservation:
    """Validated, detached layout for one manager's unchanged observation schema.

    Only static schema reconstruction is moved out of the live frame path.
    Every sample retains the public transport's shape, field, finite, bound and
    boolean checks. Public append remains strict for caller-owned schemas.
    """
    names: tuple
    name_set: frozenset
    bounds: np.ndarray
    boolean_indices: tuple

    def __init__(self, schema):
        validate_full_tactic_schema(schema)
        names = tuple(schema["appended_names"])
        # An immutable bytes backing also prevents re-enabling array writes.
        bounds = np.frombuffer(np.asarray(schema["feature_bounds"], dtype=np.float32).tobytes(),
                               dtype=np.float32).reshape((-1, 2))
        object.__setattr__(self, "names", names)
        object.__setattr__(self, "name_set", frozenset(names))
        object.__setattr__(self, "bounds", bounds)
        object.__setattr__(self, "boolean_indices", tuple((name, names.index(name))
            for name in (REQUIRED_FEATURE, GUARD_RESET_FEATURE, *FP_VALID_FEATURES) if name in names))

    def append(self, prefix, features):
        prefix = np.asarray(prefix)
        if prefix.shape != (PREFIX_DIMENSION,) or prefix.dtype != np.float32:
            raise ValueError("unchanged float32 8433 observation prefix required")
        if not isinstance(features, dict) or set(features) != self.name_set:
            raise ValueError("exact named feature mapping required; missing fields cannot become known zero")
        tail = np.asarray([features[name] for name in self.names], dtype=np.float32)
        if (not np.isfinite(tail).all() or (tail < self.bounds[:, 0]).any()
                or (tail > self.bounds[:, 1]).any()):
            raise ValueError("appended observation must be finite and within saved bounds")
        for name, index in self.boolean_indices:
            if tail[index] not in (0, 1):
                raise ValueError(f"{name} is an observed boolean, not a duration or estimate")
        return np.concatenate((prefix, tail))


class FullTacticExtractor(AnimationCategoryExtractor):
    def __init__(self, original, schema):
        nn.Module.__init__(self)
        validate_full_tactic_schema(schema)
        self.latent_dim_pi, self.latent_dim_vf = original.latent_dim_pi, original.latent_dim_vf
        for name, module in original._modules.items():
            self.add_module(name, module)
        for name, parameter in original._parameters.items():
            self.register_parameter(name, parameter)
        for name, buffer in original._buffers.items():
            self.register_buffer(name, buffer, persistent=name not in original._non_persistent_buffers_set)
        reference = next(original.parameters())
        def branch(size):
            return nn.Sequential(nn.Linear(len(schema["appended_names"]), HIDDEN_SIZE,
                                           device=reference.device, dtype=reference.dtype), nn.Tanh(),
                                 nn.Linear(HIDDEN_SIZE, size, device=reference.device, dtype=reference.dtype))
        self.full_tactic_policy = branch(self.latent_dim_pi)
        self.full_tactic_value = branch(self.latent_dim_vf)
        self.zero_full_tactic_outputs()
        self.train(original.training)

    def zero_full_tactic_outputs(self):
        for branch in (self.full_tactic_policy, self.full_tactic_value):
            nn.init.zeros_(branch[-1].weight)
            nn.init.zeros_(branch[-1].bias)

    def zero_residual_outputs(self):
        super().zero_residual_outputs()
        self.zero_full_tactic_outputs()

    def forward(self, features):
        actor, critic = super().forward(features[..., :PREFIX_DIMENSION])
        tail = features[..., PREFIX_DIMENSION:]
        return actor + self.full_tactic_policy(tail), critic + self.full_tactic_value(tail)

    def forward_actor(self, features):
        return super().forward_actor(features[..., :PREFIX_DIMENSION]) + self.full_tactic_policy(features[..., PREFIX_DIMENSION:])

    def forward_critic(self, features):
        return super().forward_critic(features[..., :PREFIX_DIMENSION]) + self.full_tactic_value(features[..., PREFIX_DIMENSION:])


def _head_input_scale(value):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value not in (1., 512.)):
        raise ValueError('Full tactic head input scale must be the explicit supported 1 or 512')
    return float(value)


def _head_rank1_axis(version, axis, dimension=None):
    if version is None:
        if axis is not None:
            raise ValueError('A head rank1 axis requires an explicit version')
        return None
    if version != HEAD_RANK1_VERSION or not isinstance(axis, (list, tuple)):
        raise ValueError('Unknown head rank1 version or axis encoding')
    value = torch.as_tensor(axis, dtype=torch.float64)
    if (value.ndim != 1 or not value.numel() or (dimension is not None and value.numel() != dimension)
            or not torch.isfinite(value).all() or abs(float(value.norm()) - 1.) > 1e-10):
        raise ValueError('Head rank1 axis must be a finite unit vector of the latent dimension')
    return value


class AppendTacticHead(nn.Module):
    """Explicit parameter layout; both versions emit the same 27 ordered logits."""
    def __init__(self, original, *, head_layout=HEAD_LAYOUT_V1, input_scale=1.,
                 rank1_version=None, rank1_axis=None):
        super().__init__()
        self.input_scale = _head_input_scale(input_scale)
        if type(original) is not nn.Linear or original.out_features != 16:
            raise ValueError("original 16-logit Linear head required")
        if head_layout not in (HEAD_LAYOUT_V1,HEAD_LAYOUT_V2):
            raise ValueError('Unknown full tactic head layout')
        self.head_layout = head_layout
        if head_layout==HEAD_LAYOUT_V1:
            self.weight, self.bias = original.weight, original.bias
        else:
            self.weight = nn.Parameter(original.weight.detach()[:15].clone(),requires_grad=original.weight.requires_grad)
            self.bias = nn.Parameter(original.bias.detach()[:15].clone(),requires_grad=original.bias.requires_grad)
        self.in_features, self.out_features = original.in_features, 27
        extra_rows = 11 if head_layout==HEAD_LAYOUT_V1 else 12
        self.weight_extra = nn.Parameter(self.weight.detach()[12:13].repeat(extra_rows, 1))
        self.bias_extra = nn.Parameter(self.bias.detach()[12:13].repeat(extra_rows) + math.log(NEW_TACTIC_NONE_RATIO))
        axis = _head_rank1_axis(rank1_version, rank1_axis, self.in_features)
        self.rank1_version = rank1_version
        if axis is not None:
            if self.input_scale != 1.:
                raise ValueError('Rank1 head replaces uniform input scaling')
            self.register_buffer('rank1_axis', axis.to(device=self.weight.device))
            self.weight = nn.Parameter(self.weight.detach().double(), requires_grad=self.weight.requires_grad)
            self.weight_extra = nn.Parameter(self.weight_extra.detach().double(), requires_grad=self.weight_extra.requires_grad)

    def forward(self, latent):
        if self.rank1_version is not None:
            # A fixed saved axis, not state-dependent normalization. FP64 avoids
            # cancellation along the dominant semantic direction; output joins
            # the unchanged float32 residual/critic paths in their native dtype.
            transformed = latent.double()
            transformed = transformed + (1. / 512. - 1.) * (transformed @ self.rank1_axis)[..., None] * self.rank1_axis
            return torch.cat((F.linear(transformed, self.weight, self.bias.double()),
                              F.linear(transformed, self.weight_extra, self.bias_extra.double())), dim=-1).to(latent.dtype)
        # The explicit migration compensates both weight tensors. Output-only
        # residuals still receive the original latent, outside this module.
        if self.input_scale != 1.:
            latent = latent / self.input_scale
        return torch.cat((F.linear(latent, self.weight, self.bias),
                          F.linear(latent, self.weight_extra, self.bias_extra)), dim=-1)


class TacticOnlyResidual(nn.Module):
    """Bounded context and zero output; each instance has its own Adam clock."""
    def __init__(self, actor_dimension, tail_dimension, *, device, dtype, output_dimension=15):
        super().__init__()
        self.actor_dimension = actor_dimension
        self.net = nn.Sequential(nn.Linear(actor_dimension + tail_dimension, 32, device=device, dtype=dtype),
                                 nn.Tanh(), nn.Linear(32, output_dimension, device=device, dtype=dtype))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, actor, tail):
        # The existing actor can have very large norms. Parameter-free layer
        # normalization supplies context without amplifying that latent scale.
        actor = F.layer_norm(actor, (self.actor_dimension,))
        return self.net(torch.cat((actor, tail), dim=-1))


class FullTacticMaskablePolicy(AnimationCategoryMaskablePolicy):
    def __init__(self, *args, full_tactic_schema, full_tactic_head_layout=HEAD_LAYOUT_V1,
                 full_tactic_head_input_scale=1.,
                 full_tactic_head_optimizer_version=None,
                 full_tactic_head_rank1_version=None, full_tactic_head_rank1_axis=None,
                 semantic_actor_first_optimizer_version=None,
                 tactic_only_residual_version=None, sprint_only_residual_version=None, attack_facing_rule=None,
                 heavy_tap_scope=None, defense_roll_readout_version=None,
                 defense_roll_readout_optimizer_version=None, defense_roll_readout_lr_multiplier=None, distance_local_roll_version=None,
                 distance_local_roll_lr_multiplier=None, distance_local_light_version=None, spacing_light_readout_version=None,
                 direction_entropy_multiplier=1., light_choice_exploration=None, punish_light_exploration=None,
                 guard_reset_exploration=None, retreat_roll_exploration=None, **kwargs):
        from .retreat_roll_exploration import validate as validate_retreat
        self.retreat_roll_exploration = validate_retreat(retreat_roll_exploration)
        from .guard_reset_exploration import validate_guard_reset_exploration
        self.guard_reset_exploration = validate_guard_reset_exploration(guard_reset_exploration)
        from .punish_light_exploration import validate_config
        self.punish_light_exploration = validate_config(punish_light_exploration)
        from .direction_exploration import validate_direction_entropy_multiplier
        from .light_choice_exploration import validate_light_choice_exploration
        self.light_choice_exploration = validate_light_choice_exploration(light_choice_exploration)
        self.direction_entropy_multiplier = validate_direction_entropy_multiplier(direction_entropy_multiplier)
        from .attack_facing_gate import normalize_rule
        self.attack_facing_rule=normalize_rule(attack_facing_rule)
        from .heavy_tap_scope import normalize_heavy_tap_scope
        self.heavy_tap_scope=normalize_heavy_tap_scope(heavy_tap_scope)
        if self.heavy_tap_scope is not None:
            from .attack_facing_gate import INTRINSIC_RUN_SCOPE_VERSIONS
            if self.attack_facing_rule is None or self.attack_facing_rule['version'] not in INTRINSIC_RUN_SCOPE_VERSIONS:
                raise ValueError('HeavyTap scope requires the v4 running/jumping rule')
        validate_full_tactic_schema(full_tactic_schema)
        self.full_tactic_schema = deepcopy(full_tactic_schema)
        if full_tactic_head_layout not in (HEAD_LAYOUT_V1,HEAD_LAYOUT_V2):
            raise ValueError('Unknown full tactic head layout')
        self.full_tactic_head_layout = full_tactic_head_layout
        self.full_tactic_head_input_scale = _head_input_scale(full_tactic_head_input_scale)
        if (full_tactic_head_optimizer_version not in (None, HEAD_OPTIMIZER_SCALE_VERSION)
                or (full_tactic_head_optimizer_version is not None
                    and self.full_tactic_head_input_scale != 512.)):
            raise ValueError('Head optimizer coordinate version requires explicit input scale512')
        self.full_tactic_head_optimizer_version = full_tactic_head_optimizer_version
        _head_rank1_axis(full_tactic_head_rank1_version, full_tactic_head_rank1_axis)
        if full_tactic_head_rank1_version is not None and (
                self.full_tactic_head_input_scale != 1. or full_tactic_head_optimizer_version is not None):
            raise ValueError('Rank1 head requires scale1 metadata and the native unscaled optimizer')
        self.full_tactic_head_rank1_version = full_tactic_head_rank1_version
        self.full_tactic_head_rank1_axis = deepcopy(full_tactic_head_rank1_axis)
        if (semantic_actor_first_optimizer_version not in (None, SEMANTIC_ACTOR_FIRST_LR_VERSION)
                or (semantic_actor_first_optimizer_version is not None
                    and (full_tactic_head_optimizer_version is not None or self.full_tactic_head_input_scale != 1.))):
            raise ValueError('Semantic actor first-layer LR requires its explicit version and an unscaled head optimizer')
        self.semantic_actor_first_optimizer_version = semantic_actor_first_optimizer_version
        if tactic_only_residual_version not in (None, TACTIC_ONLY_RESIDUAL_V1):
            raise ValueError('Unknown tactic-only residual version')
        self.tactic_only_residual_version = tactic_only_residual_version
        if (sprint_only_residual_version not in (None, SPRINT_ONLY_RESIDUAL_V1)
                or (sprint_only_residual_version is not None and tactic_only_residual_version is None)):
            raise ValueError('Sprint residual requires the explicit existing tactic residual')
        self.sprint_only_residual_version = sprint_only_residual_version
        from .defense_roll_readout import VERSION as DIRECT_ROLL_VERSION
        if (defense_roll_readout_version not in (None, DIRECT_ROLL_VERSION)
                or (defense_roll_readout_version is not None and tactic_only_residual_version is None)):
            raise ValueError('Direct Roll readout requires its explicit version and the existing tactic residual')
        self.defense_roll_readout_version = defense_roll_readout_version
        if defense_roll_readout_optimizer_version is None:
            if defense_roll_readout_lr_multiplier is not None:
                raise ValueError('Direct Roll LR multiplier requires an explicit optimizer version')
        elif (defense_roll_readout_optimizer_version != DEFENSE_ROLL_READOUT_LR_VERSION
              or defense_roll_readout_version is None
              or semantic_actor_first_optimizer_version != SEMANTIC_ACTOR_FIRST_LR_VERSION
              or type(defense_roll_readout_lr_multiplier) not in (int, float)
              or defense_roll_readout_lr_multiplier not in DEFENSE_ROLL_READOUT_LR_CHOICES):
            raise ValueError('Direct Roll LR requires its branch, semantic two-group base and multiplier 10 or 30')
        self.defense_roll_readout_optimizer_version = defense_roll_readout_optimizer_version
        self.defense_roll_readout_lr_multiplier = defense_roll_readout_lr_multiplier
        from .distance_local_roll_readout import VERSION as DISTANCE_LOCAL_ROLL_VERSION
        if (distance_local_roll_version not in (None, DISTANCE_LOCAL_ROLL_VERSION)
                or (distance_local_roll_version is not None and (
                    defense_roll_readout_optimizer_version != DEFENSE_ROLL_READOUT_LR_VERSION
                    or defense_roll_readout_lr_multiplier != 30.))):
            raise ValueError('Distance-local Roll requires its explicit version and the existing direct LR30 branch')
        self.distance_local_roll_version = distance_local_roll_version
        self.distance_local_roll_lr_multiplier = distance_local_roll_lr_multiplier
        _distance_local_roll_lr_multiplier(self)
        from .distance_local_roll_readout import LIGHT_VERSION
        if (distance_local_light_version not in (None, LIGHT_VERSION)
                or (distance_local_light_version is not None and distance_local_roll_lr_multiplier is None)):
            raise ValueError('Distance-local Light requires the explicit existing local-distance optimizer group')
        self.distance_local_light_version = distance_local_light_version
        from .spacing_light_readout import VERSION as SPACING_LIGHT_VERSION
        if spacing_light_readout_version not in (None, SPACING_LIGHT_VERSION) or (spacing_light_readout_version is not None and defense_roll_readout_optimizer_version is None):
            raise ValueError('Spacing Light requires explicit version and direct-readout optimizer')
        self.spacing_light_readout_version = spacing_light_readout_version
        if kwargs.get("animation_category_schema") != full_tactic_schema["prefix_schema"]:
            raise ValueError("saved animation category schema must equal unchanged full-tactic prefix")
        super().__init__(*args, **kwargs)
        if list(self.action_space.nvec) != self.full_tactic_schema['action_dimensions']:
            raise ValueError("full tactic action space differs from saved schema")

    def _build_mlp_extractor(self):
        dimension = self.features_dim
        if dimension != self.full_tactic_schema["flat_shape"][0]:
            raise ValueError("full tactic observation dimension differs from saved schema")
        try:
            self.features_dim = PREFIX_DIMENSION
            super()._build_mlp_extractor()
        finally:
            self.features_dim = dimension
        self.mlp_extractor = FullTacticExtractor(self.mlp_extractor, self.full_tactic_schema)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        old = self.action_net
        if type(old) is not nn.Linear or old.out_features != sum(self.action_space.nvec):
            raise ValueError("native full-tactic output constructor mismatch")
        legacy = nn.Linear(old.in_features, 16, device=old.weight.device, dtype=old.weight.dtype)
        with torch.no_grad():
            legacy.weight.copy_(old.weight[:16])
            legacy.bias.copy_(old.bias[:16])
        self.action_net = AppendTacticHead(legacy,head_layout=self.full_tactic_head_layout,
            input_scale=self.full_tactic_head_input_scale, rank1_version=self.full_tactic_head_rank1_version,
            rank1_axis=self.full_tactic_head_rank1_axis)
        if self.tactic_only_residual_version is not None:
            self.tactic_only_residual = TacticOnlyResidual(old.in_features,
                len(self.full_tactic_schema['appended_names']), device=old.weight.device, dtype=old.weight.dtype)
        if self.sprint_only_residual_version is not None:
            self.sprint_only_residual = TacticOnlyResidual(old.in_features,
                len(self.full_tactic_schema['appended_names']), device=old.weight.device, dtype=old.weight.dtype,
                output_dimension=3)
        if self.defense_roll_readout_version is not None:
            from .defense_roll_readout import DirectDefenseRollReadout
            self.defense_roll_readout = DirectDefenseRollReadout(self.full_tactic_schema,
                device=old.weight.device, dtype=old.weight.dtype)
        if self.distance_local_roll_version is not None:
            from .distance_local_roll_readout import DistanceLocalRollReadout
            self.distance_local_roll = DistanceLocalRollReadout(self.full_tactic_schema,
                device=old.weight.device, dtype=old.weight.dtype)
        if self.distance_local_light_version is not None:
            from .distance_local_roll_readout import DistanceLocalLightReadout
            self.distance_local_light = DistanceLocalLightReadout(self.full_tactic_schema,
                device=old.weight.device, dtype=old.weight.dtype)
        if self.spacing_light_readout_version is not None:
            from .spacing_light_readout import SpacingLightReadout
            self.spacing_light_readout = SpacingLightReadout(self.full_tactic_schema, device=old.weight.device, dtype=old.weight.dtype)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)
        if self.full_tactic_head_optimizer_version is not None:
            _split_full_tactic_head_optimizer_groups(self)
        if self.semantic_actor_first_optimizer_version is not None:
            _split_semantic_actor_first_optimizer_groups(self)
        if self.defense_roll_readout_optimizer_version is not None:
            _split_defense_roll_readout_optimizer_group(self)
        if self.distance_local_roll_lr_multiplier is not None:
            _split_distance_local_roll_optimizer_group(self)
        if self.full_tactic_schema.get('resource_action_version') is not None:
            self._install_blue_flask_readout(lr_schedule(1))

    def _install_blue_flask_readout(self, learning_rate):
        # Separate parameters have fresh Adam clocks; append to the existing
        # base-LR group without replacing old tensors, moments or group order.
        self.blue_flask_readout = nn.Linear(self.action_net.in_features, 1,
            device=self.action_net.bias.device, dtype=self.action_net.bias.dtype)
        with torch.no_grad():
            self.blue_flask_readout.weight.zero_()
            self.blue_flask_readout.bias.fill_(math.log(.1))
        self.optimizer.param_groups[0]['params'].extend(self.blue_flask_readout.parameters())

    def _set_sprint_attack_context(self, obs, *, include_retreat=True):
        schema = self.full_tactic_schema
        if obs.ndim != 2 or obs.shape[1] != schema["flat_shape"][0]:
            raise ValueError("full tactic sprint context requires exact saved observation shape")
        if (getattr(self,'light_choice_exploration',None) or {}).get('followup'):
            from .light_choice_exploration import FollowupLightContext
            if not hasattr(self,'_followup_light_context'):
                self._followup_light_context=FollowupLightContext(schema)
            self._followup_light_rows=self._followup_light_context(obs)
        if not hasattr(self, "_full_tactic_sprint_layout"):
            self._full_tactic_sprint_layout = sprint_attack_observation_layout(self.animation_category_schema)
        context = sprint_attack_context_from_observation(obs[:, :PREFIX_DIMENSION], self._full_tactic_sprint_layout,
            include_move_cancel=True, include_crouch_sprint_entry=True,
            facing_rule=getattr(self,'attack_facing_rule',None))
        value = obs[:, PREFIX_DIMENSION + schema["appended_names"].index(REQUIRED_FEATURE)]
        # A malformed value must never open a running attack. Encoder rejects it;
        # this exact equality also fails closed during saved-trajectory replay.
        context["w_held_100ms"] = value == 1
        if GUARD_RESET_FEATURE in schema["appended_names"]:
            ready = obs[:, PREFIX_DIMENSION + schema["appended_names"].index(GUARD_RESET_FEATURE)] == 1
            # Probe004: confirmed Guard upper + 10020110 walking body produced
            # standing R1 after only one 50ms W/Space interval. Space-held
            # locomotion is therefore not running-attack evidence in this state.
            # A real running body remains authoritative through context.running.
            context["locomotion"] = context["locomotion"] & ~ready
            context["move_cancel_ready"] = context["move_cancel_ready"] & ~ready
        from .attack_facing_gate import GUARD_ORIGIN_VERSION
        if (getattr(self,'attack_facing_rule',None) or {}).get('version')==GUARD_ORIGIN_VERSION:
            if GUARD_RESET_FEATURE not in schema['appended_names'] or 'self_guard_active' not in schema['appended_names']:
                raise ValueError('Guard-origin rule requires existing Guard active/ready observation fields')
            guard=obs[:,PREFIX_DIMENSION+schema['appended_names'].index('self_guard_active')]==1
            context['locomotion']=context['locomotion'] | (guard & ~ready)
        self._sprint_attack_context = context
        if include_retreat and getattr(self, 'retreat_roll_exploration', None) is not None:
            from .retreat_roll_exploration import RetreatPrior
            if not hasattr(self, '_retreat_prior'):
                self._retreat_prior = RetreatPrior(schema)
            self._retreat_eligible, _ = self._retreat_prior.estimate(obs.detach(), self.retreat_roll_exploration)
        from .guard_reset_exploration import (HIT_VERSION, SOURCE_VERSION, MIX_VERSION,
            WHIFF_MIX_VERSION, OUTCOME_MIX_VERSION, RunningHeavyHitPrior, ResetMixPrior)
        guard_config = getattr(self, 'guard_reset_exploration', None) or {}
        self._guard_running_source = None
        if guard_config.get('version') in (MIX_VERSION, WHIFF_MIX_VERSION, OUTCOME_MIX_VERSION):
            if not hasattr(self, '_guard_mix_prior'):
                self._guard_mix_prior = ResetMixPrior(schema)
            context['guard_reset_mix'] = self._guard_mix_prior.mixture(obs, guard_config)
            if guard_config['version'] == OUTCOME_MIX_VERSION:
                self._guard_running_source = self._guard_mix_prior.running_heavy_source(obs)
        if (getattr(self, 'guard_reset_exploration', None) or {}).get('version') in (HIT_VERSION, SOURCE_VERSION):
            if not hasattr(self, '_guard_running_hit_prior'):
                self._guard_running_hit_prior = RunningHeavyHitPrior(schema)
            self._guard_running_hit = self._guard_running_hit_prior.context(obs)
            self._guard_light1 = self._guard_running_hit_prior.light1_context(obs)
        if getattr(self, 'punish_light_exploration', None) is not None:
            context.update(self._punish_context(obs))
        if getattr(self, 'tactic_only_residual_version', None) is not None:
            # Cache only observation data, never an autograd result. Frozen CPU
            # policy copies can safely deepcopy this transient context.
            self._tactic_only_tail = obs[:, PREFIX_DIMENSION:].detach()
        if getattr(self, 'defense_roll_readout_version', None) is not None:
            self._defense_roll_observation = obs.detach()

    def _punish_context(self, obs):
        if not hasattr(self, '_punish_light_prior'):
            from .punish_light_exploration import TimingPrior
            build = TimingPrior
            if self.punish_light_exploration.get('space_fit', {}).get('feature_names', [])[-1:] == ['pressure29']:
                from .pressure29 import make_prior
                build = make_prior
            self._punish_light_prior = build(self.full_tactic_schema, self.punish_light_exploration)
        return self._punish_light_prior.context(obs)

    def _get_action_dist_from_latent(self, latent_pi):
        base = self._get_base_action_dist_from_latent(latent_pi)
        if getattr(self, 'retreat_roll_exploration', None) is None:
            return base
        from .retreat_roll_exploration import RetreatDistribution
        return RetreatDistribution(base, self._retreat_eligible,
                                   self.retreat_roll_exploration['mixture_fraction'])

    def _get_base_action_dist_from_latent(self, latent_pi):
        if getattr(self, 'punish_light_exploration', None) is not None:
            from .punish_light_exploration import PunishLightDistribution
            distribution_type = PunishLightDistribution
            if self.punish_light_exploration.get('space_fit', {}).get('feature_names', [])[-1:] == ['pressure29']:
                from .pressure29 import PressureDistribution
                distribution_type = PressureDistribution
            if type(self.action_dist) is not distribution_type:
                self.action_dist = distribution_type(tuple(self.action_space.nvec),
                    attack_facing_rule=self.attack_facing_rule, heavy_tap_scope=self.heavy_tap_scope,
                    punish_config=self.punish_light_exploration)
            self.action_dist.lazy_conditional_inference = (
                not self.training and not torch.is_grad_enabled()
                and latent_pi.device.type == 'cpu' and latent_pi.shape[0] == 1)
            return self.action_dist.proba_distribution(self.action_logits_from_latent(latent_pi)).set_context(
                **self._sprint_attack_context)
        if (getattr(self, 'tactic_only_residual_version', None) is None
                and getattr(self, 'light_choice_exploration', None) is None
                and getattr(self, 'guard_reset_exploration', None) is None
                and not hasattr(self, 'blue_flask_readout')):
            return super()._get_action_dist_from_latent(latent_pi)
        rule=getattr(self,'attack_facing_rule',None)
        scope=getattr(self,'heavy_tap_scope',None)
        if (not isinstance(self.action_dist, SprintAttackDistribution) or self.action_dist.attack_facing_rule!=rule
                or getattr(self.action_dist,'heavy_tap_scope',None)!=scope):
            self.action_dist = SprintAttackDistribution(tuple(self.action_space.nvec),attack_facing_rule=rule,heavy_tap_scope=scope)
        logits = self.action_logits_from_latent(latent_pi)
        return self.action_dist.proba_distribution(action_logits=logits).set_context(**self._sprint_attack_context)

    def evaluate_actions(self, obs, actions, action_masks=None):
        values, log_prob, entropy = super().evaluate_actions(obs, actions, action_masks=action_masks)
        multiplier = getattr(self, 'direction_entropy_multiplier', 1.)
        if multiplier != 1.:
            # Keep true joint-distribution entropy intact. Only the native PPO
            # exploration-loss output gains this extra masked marginal term.
            direction_entropy = self.action_dist.distributions[0].entropy()
            if getattr(self, 'retreat_roll_exploration', None) is not None:
                from .retreat_roll_exploration import RetreatDistribution
                direction_entropy = RetreatDistribution(self.action_dist, self._retreat_eligible,
                    self.retreat_roll_exploration['mixture_fraction']).direction_entropy()
            entropy = entropy + (multiplier - 1.) * direction_entropy
        return values, log_prob, entropy

    def action_logits_from_latent(self, latent_pi):
        from .guard_reset_exploration import boost_guard_reset_logits
        logits = boost_guard_reset_logits(self._action_logits_before_guard_bonus(latent_pi),
                                         getattr(self, 'guard_reset_exploration', None),
                                         getattr(self, '_guard_running_hit', None),
                                         getattr(self, '_guard_light1', None),
                                         getattr(self, '_guard_running_source', None))
        if hasattr(self, 'blue_flask_readout'):
            logits = torch.cat((logits, logits[:, 12:13] + self.blue_flask_readout(latent_pi)), dim=-1)
        fit = (getattr(self, 'punish_light_exploration', None) or {}).get('contact_response')
        if fit is not None:
            from .thrust_response import Response
            if not hasattr(self, '_response_fit') or self._response_fit.config != fit:
                self._response_fit = Response(self.full_tactic_schema, fit)
            roll, light = self._response_fit(self._defense_roll_observation)
            logits = torch.cat((logits[:, :13], logits[:, 13:14] + roll[:, None],
                                logits[:, 14:15] + light[:, None], logits[:, 15:]), dim=-1)
        return logits

    def _action_logits_before_guard_bonus(self, latent_pi):
        """Emitted logits after the explicitly enabled output-only residuals."""
        from .light_choice_exploration import temper_light_logits
        exploration = getattr(self, 'light_choice_exploration', None)
        logits = self.action_net(latent_pi)
        if getattr(self, 'tactic_only_residual_version', None) is None:
            return temper_light_logits(logits, exploration, getattr(self,'_followup_light_rows',None))
        sprint = logits[:, 9:12]
        if getattr(self, 'sprint_only_residual_version', None) is not None:
            sprint = sprint + self.sprint_only_residual(latent_pi, self._tactic_only_tail)
        tactic = logits[:, 12:] + self.tactic_only_residual(latent_pi, self._tactic_only_tail)
        if getattr(self, 'defense_roll_readout_version', None) is not None:
            delta = self.defense_roll_readout(self._defense_roll_observation)
            tactic = torch.cat((tactic[:, :1], tactic[:, 1:2] + delta, tactic[:, 2:]), dim=-1)
        if getattr(self, 'distance_local_roll_version', None) is not None:
            delta = self.distance_local_roll(self._defense_roll_observation)
            tactic = torch.cat((tactic[:, :1], tactic[:, 1:2] + delta, tactic[:, 2:]), dim=-1)
        all_light_readouts = (exploration or {}).get('scope') == 'all_light_readouts_v1'
        emitted = temper_light_logits(torch.cat((logits[:, :9], sprint, tactic), dim=-1),
                                      None if all_light_readouts else exploration)
        if getattr(self, 'distance_local_light_version', None) is not None:
            delta = self.distance_local_light(self._defense_roll_observation)
            emitted = torch.cat((emitted[:, :14], emitted[:, 14:15] + delta, emitted[:, 15:]), dim=-1)
        if getattr(self, 'spacing_light_readout_version', None) is not None:
            delta = self.spacing_light_readout(self._defense_roll_observation, self.mlp_extractor.animation_embedding)
            emitted = torch.cat((emitted[:, :14], emitted[:, 14:15] + delta, emitted[:, 15:]), dim=-1)
        return temper_light_logits(emitted, exploration, getattr(self,'_followup_light_rows',None)) if all_light_readouts else emitted

    def _get_constructor_parameters(self):
        return {**super()._get_constructor_parameters(), "full_tactic_schema": deepcopy(self.full_tactic_schema),
                'full_tactic_head_layout':self.full_tactic_head_layout,
            'full_tactic_head_input_scale':getattr(self, 'full_tactic_head_input_scale', 1.),
            'full_tactic_head_optimizer_version':getattr(self, 'full_tactic_head_optimizer_version', None),
            'full_tactic_head_rank1_version':getattr(self, 'full_tactic_head_rank1_version', None),
            'full_tactic_head_rank1_axis':deepcopy(getattr(self, 'full_tactic_head_rank1_axis', None)),
            'semantic_actor_first_optimizer_version':getattr(self, 'semantic_actor_first_optimizer_version', None),
                'tactic_only_residual_version':getattr(self, 'tactic_only_residual_version', None),
                'sprint_only_residual_version':getattr(self, 'sprint_only_residual_version', None),
                'defense_roll_readout_version':getattr(self, 'defense_roll_readout_version', None),
                'defense_roll_readout_optimizer_version':getattr(self, 'defense_roll_readout_optimizer_version', None),
                'defense_roll_readout_lr_multiplier':getattr(self, 'defense_roll_readout_lr_multiplier', None),
                'distance_local_roll_version':getattr(self, 'distance_local_roll_version', None),
                'distance_local_roll_lr_multiplier':getattr(self, 'distance_local_roll_lr_multiplier', None),
                'direction_entropy_multiplier':getattr(self, 'direction_entropy_multiplier', 1.),
                'light_choice_exploration':deepcopy(getattr(self, 'light_choice_exploration', None)),
                'distance_local_light_version':getattr(self, 'distance_local_light_version', None),
                'spacing_light_readout_version':getattr(self, 'spacing_light_readout_version', None),
                'punish_light_exploration':deepcopy(getattr(self, 'punish_light_exploration', None)),
                'guard_reset_exploration':deepcopy(getattr(self, 'guard_reset_exploration', None)),
                'retreat_roll_exploration':deepcopy(getattr(self, 'retreat_roll_exploration', None)),
                'attack_facing_rule':deepcopy(getattr(self,'attack_facing_rule',None)),
            'heavy_tap_scope':deepcopy(getattr(self,'heavy_tap_scope',None))}


def migrate_distance_local_light_readout(model, *, evidence_source):
    """Append eleven zero weights to the existing local-distance Adam group.

    Detached, empty-rollout migration only. No reward, gate, old parameter,
    Adam moment, learning rate, or native counter is changed.
    """
    from .boundary_ppo import BoundaryMaskablePPO
    from .distance_local_roll_readout import DistanceLocalLightReadout, LIGHT_VERSION
    rng = capture_rng_state()
    mutated = False
    try:
        if (type(model) is not BoundaryMaskablePPO or type(model.policy) is not FullTacticMaskablePolicy
                or model.get_env() is not None or model.get_vec_normalize_env() is not None
                or type(model.rollout_buffer) is not MaskableRolloutBuffer
                or model.rollout_buffer.pos or model.rollout_buffer.full
                or not isinstance(evidence_source, str) or not evidence_source.strip()
                or any(getattr(model, k, False) for k in
                       ('_optimizer_tainted', '_architecture_migration_failed', '_observation_migration_failed', '_batch_ready'))):
            raise ValueError('Light distance migration requires a clean detached model, empty rollout and evidence')
        policy, optimizer = model.policy, model.policy.optimizer
        if (getattr(policy, 'distance_local_light_version', None) is not None
                or model.policy_kwargs.get('distance_local_light_version') is not None
                or hasattr(policy, 'distance_local_light')
                or getattr(policy, 'distance_local_roll_lr_multiplier', None) is None
                or getattr(model, 'frozen_policy_parameter_names', ())
                or any(p.grad is not None or not p.requires_grad for p in policy.parameters())):
            raise ValueError('Light distance migration requires an unfrozen existing local-distance optimizer')
        scales = _validate_defense_roll_readout_optimizer_groups(policy, optimizer)
        lrs = [g['lr'] for g in optimizer.param_groups]
        if lrs != [lrs[0]*scale for scale in scales]:
            raise ValueError('Existing learning rates disagree with the saved optimizer contract')
        before, adam = parameter_hashes(model), optimizer_state_hashes(model)
        old_parameters = dict(policy.named_parameters())
        counts = {k:getattr(model, k) for k in ('num_timesteps', '_n_updates', '_episode_num',
                  '_total_timesteps', '_current_progress_remaining', 'boundary_policy_version')}
        reference = policy.distance_local_roll.weight
        branch = DistanceLocalLightReadout(policy.full_tactic_schema,
            device=reference.device, dtype=reference.dtype)
        mutated = True
        policy.distance_local_light_version = LIGHT_VERSION
        policy.distance_local_light = branch
        optimizer.param_groups[3]['params'].append(branch.weight)
        model.policy_kwargs = {**model.policy_kwargs, 'distance_local_light_version': LIGHT_VERSION}
        _validate_defense_roll_readout_optimizer_groups(policy, optimizer)
        after, after_adam = parameter_hashes(model), optimizer_state_hashes(model)
        wanted_groups = deepcopy(adam['groups'])
        wanted_groups[3]['params'].append('distance_local_light.weight')
        if (any(after[k] != v for k,v in before.items()) or after_adam['state'] != adam['state']
                or after_adam['groups'] != wanted_groups or branch.weight in optimizer.state
                or any(dict(policy.named_parameters())[k] is not v for k,v in old_parameters.items())
                or counts != {k:getattr(model,k) for k in counts}):
            raise RuntimeError('Light distance migration changed protected predecessor state')
        model._last_obs = model._last_original_obs = None
        model._last_episode_starts = np.ones(model.n_envs, dtype=bool)
        report = dict(schema=LIGHT_VERSION, evidence_source=evidence_source, new_parameter_count=11,
            new_parameter_names=['distance_local_light.weight'], optimizer_group_index=3,
            learning_rate=lrs[3], zero_output_initialization=True,
            output='Light logit only after exploration transform; masks/rewards/actions unchanged',
            old_parameters_Adam_counters_RNG_preserved=True, no_training_performed=True,
            native_counters=counts, restart_requires_new_episode=True)
        model.distance_local_light_migration = deepcopy(report)
        return report
    except BaseException:
        if mutated:
            model._architecture_migration_failed = True
            model._optimizer_tainted = True
        raise
    finally:
        restore_rng_state(rng)


def _semantic_actor_first_group_members(policy):
    parameters = dict(policy.named_parameters())
    layer = policy.mlp_extractor.semantic_policy[0]
    if (type(policy) is not FullTacticMaskablePolicy or type(layer) is not nn.Linear
            or parameters.get(SEMANTIC_ACTOR_FIRST_PARAMETERS[0]) is not layer.weight
            or parameters.get(SEMANTIC_ACTOR_FIRST_PARAMETERS[1]) is not layer.bias
            or not layer.weight.requires_grad or not layer.bias.requires_grad):
        raise ValueError('Semantic LR scope requires the trainable actor first Linear weight and bias')
    selected = [parameters[name] for name in SEMANTIC_ACTOR_FIRST_PARAMETERS]
    selected_set = set(selected)
    return [p for p in parameters.values() if p not in selected_set], selected


def _split_semantic_actor_first_optimizer_groups(policy):
    """Keep native Adam and all state objects; partition only parameter groups."""
    optimizer = policy.optimizer
    if (getattr(policy, 'semantic_actor_first_optimizer_version', None) != SEMANTIC_ACTOR_FIRST_LR_VERSION
            or getattr(policy, 'full_tactic_head_optimizer_version', None) is not None
            or policy.action_net.input_scale != 1.
            or type(optimizer) is not torch.optim.Adam or len(optimizer.param_groups) != 1):
        raise ValueError('Semantic LR scope requires one unscaled native Adam group')
    original = optimizer.param_groups[0]
    parameters = list(policy.parameters())
    if (len(original['params']) != len(parameters)
            or any(a is not b for a, b in zip(original['params'], parameters))
            or any(key in original for key in ('lr_multiplier', 'head_coordinate_role', 'semantic_actor_first_role'))
            or original.get('weight_decay', 0.) != 0.):
        raise ValueError('Semantic LR scope requires canonical membership and zero weight decay')
    base, selected = _semantic_actor_first_group_members(policy)
    options = {key: value for key, value in original.items() if key != 'params'}
    optimizer.param_groups = [
        {**options, 'params': base, 'lr_multiplier': 1., 'semantic_actor_first_role': 'base'},
        {**options, 'params': selected, 'lr': original['lr'] * SEMANTIC_ACTOR_FIRST_LR_MULTIPLIER,
         'lr_multiplier': SEMANTIC_ACTOR_FIRST_LR_MULTIPLIER, 'semantic_actor_first_role': 'semantic_actor_first'}]


def apply_semantic_actor_first_lr_multiplier(policy, optimizer):
    """Use the native scheduled base LR; repeated calls never compound .01."""
    version = getattr(policy, 'semantic_actor_first_optimizer_version', None)
    if version is None:
        return
    if getattr(policy, 'defense_roll_readout_optimizer_version', None) is not None:
        return apply_defense_roll_readout_lr_multipliers(policy, optimizer)
    base, selected = _validate_semantic_actor_first_optimizer_groups(policy, optimizer)
    selected['lr'] = base['lr'] * SEMANTIC_ACTOR_FIRST_LR_MULTIPLIER


def _validate_semantic_actor_first_optimizer_groups(policy, optimizer):
    """Validate the existing two-group contract without assigning any LR."""
    version = getattr(policy, 'semantic_actor_first_optimizer_version', None)
    if (version != SEMANTIC_ACTOR_FIRST_LR_VERSION or optimizer is not policy.optimizer
            or type(optimizer) is not torch.optim.Adam or len(optimizer.param_groups) != 2
            or getattr(policy, 'full_tactic_head_optimizer_version', None) is not None
            or policy.action_net.input_scale != 1.):
        raise ValueError('Invalid saved semantic actor first-layer optimizer')
    expected = _semantic_actor_first_group_members(policy)
    for group, wanted, role, multiplier in zip(optimizer.param_groups, expected,
            ('base', 'semantic_actor_first'), (1., SEMANTIC_ACTOR_FIRST_LR_MULTIPLIER)):
        if (group.get('semantic_actor_first_role') != role or group.get('lr_multiplier') != multiplier
                or len(group['params']) != len(wanted)
                or any(a is not b for a, b in zip(group['params'], wanted))):
            raise ValueError('Semantic actor first-layer membership/multiplier changed')
    base, selected = optimizer.param_groups
    excluded = {'params', 'lr', 'lr_multiplier', 'semantic_actor_first_role'}
    if ({key: value for key, value in base.items() if key not in excluded}
            != {key: value for key, value in selected.items() if key not in excluded}):
        raise ValueError('Semantic actor first-layer Adam options differ from base')
    return base, selected


def _defense_roll_readout_group_members(policy):
    from .defense_roll_readout import DirectDefenseRollReadout, VERSION
    if (getattr(policy, 'defense_roll_readout_version', None) != VERSION
            or type(getattr(policy, 'defense_roll_readout', None)) is not DirectDefenseRollReadout):
        raise ValueError('Direct Roll LR requires the existing explicit readout branch')
    base, semantic = _semantic_actor_first_group_members(policy)
    direct = list(policy.defense_roll_readout.parameters())
    named = [p for name, p in policy.named_parameters() if name.startswith('defense_roll_readout.')]
    if (len(direct) != 4 or len(named) != 4 or any(a is not b for a, b in zip(direct, named))
            or any(not p.requires_grad or p not in set(base) for p in direct)):
        raise ValueError('Direct Roll LR requires four trainable, canonically ordered branch parameters')
    if getattr(policy, 'spacing_light_readout_version', None) is not None:
        from .spacing_light_readout import SpacingLightReadout, VERSION as SPACING_VERSION
        branch = getattr(policy, 'spacing_light_readout', None)
        extra = list(branch.parameters()) if branch is not None else []
        if policy.spacing_light_readout_version != SPACING_VERSION or type(branch) is not SpacingLightReadout or len(extra) != 4 or any(not p.requires_grad or p not in set(base) for p in extra):
            raise ValueError('Spacing Light optimizer branch contract mismatch')
        direct.extend(extra)
    elif hasattr(policy, 'spacing_light_readout'):
        raise ValueError('Spacing Light module lacks explicit saved version')
    if getattr(policy, 'distance_local_roll_version', None) is not None:
        from .distance_local_roll_readout import DistanceLocalRollReadout, VERSION as DISTANCE_VERSION
        branch = getattr(policy, 'distance_local_roll', None)
        named_local = [p for name, p in policy.named_parameters() if name.startswith('distance_local_roll.')]
        if (policy.distance_local_roll_version != DISTANCE_VERSION or type(branch) is not DistanceLocalRollReadout
                or policy.defense_roll_readout_lr_multiplier != 30. or len(named_local) != 1
                or named_local[0] is not branch.weight or tuple(branch.weight.shape) != (11,)
                or not branch.weight.requires_grad or branch.weight not in set(base)):
            raise ValueError('Distance-local Roll requires its canonical eleven-weight LR30 parameter')
        direct.append(branch.weight)
    elif hasattr(policy, 'distance_local_roll'):
        raise ValueError('Distance-local Roll module lacks its explicit saved version')
    if getattr(policy, 'distance_local_light_version', None) is not None:
        from .distance_local_roll_readout import DistanceLocalLightReadout, LIGHT_VERSION
        light = getattr(policy, 'distance_local_light', None)
        named_light = [p for name, p in policy.named_parameters() if name.startswith('distance_local_light.')]
        if (policy.distance_local_light_version != LIGHT_VERSION or type(light) is not DistanceLocalLightReadout
                or getattr(policy, 'distance_local_roll_lr_multiplier', None) is None
                or len(named_light) != 1 or named_light[0] is not light.weight
                or tuple(light.weight.shape) != (11,) or not light.weight.requires_grad
                or light.weight not in set(base)):
            raise ValueError('Distance-local Light requires its canonical eleven-weight parameter')
        direct.append(light.weight)
    elif hasattr(policy, 'distance_local_light'):
        raise ValueError('Distance-local Light module lacks its explicit saved version')
    direct_set = set(direct)
    return [p for p in base if p not in direct_set], semantic, direct


def _defense_roll_readout_multiplier(policy):
    value = getattr(policy, 'defense_roll_readout_lr_multiplier', None)
    if (getattr(policy, 'defense_roll_readout_optimizer_version', None) != DEFENSE_ROLL_READOUT_LR_VERSION
            or getattr(policy, 'semantic_actor_first_optimizer_version', None) != SEMANTIC_ACTOR_FIRST_LR_VERSION
            or type(value) not in (int, float) or value not in DEFENSE_ROLL_READOUT_LR_CHOICES):
        raise ValueError('Unknown Direct Roll optimizer version or LR multiplier')
    return float(value)


def _split_defense_roll_readout_optimizer_group(policy):
    """Move only direct readout parameters from base to group 3; keep Adam state."""
    multiplier = _defense_roll_readout_multiplier(policy)
    base_group, semantic_group = _validate_semantic_actor_first_optimizer_groups(policy, policy.optimizer)
    base, _, direct = _defense_roll_readout_group_members(policy)
    if semantic_group['lr'] != base_group['lr'] * SEMANTIC_ACTOR_FIRST_LR_MULTIPLIER:
        raise ValueError('Existing semantic LR must already match its native scheduled base')
    options = {key: value for key, value in base_group.items()
               if key not in ('params', 'lr', 'lr_multiplier', 'semantic_actor_first_role')}
    base_group['params'] = base
    policy.optimizer.param_groups.append({
        **options, 'params': direct, 'lr': base_group['lr'] * multiplier,
        'lr_multiplier': multiplier, 'defense_roll_readout_role': 'direct_roll_readout'})


def _distance_local_roll_lr_multiplier(policy):
    value = getattr(policy, 'distance_local_roll_lr_multiplier', None)
    if value is None:
        return None
    from .distance_local_roll_readout import VERSION
    if (type(value) not in (int, float) or not math.isfinite(value) or value <= 0.
            or getattr(policy, 'distance_local_roll_version', None) != VERSION
            or _defense_roll_readout_multiplier(policy) != 30.):
        raise ValueError('Distance-local LR requires a finite positive multiplier and the existing LR30 distance branch')
    return float(value)


def _validate_defense_roll_readout_optimizer_groups(policy, optimizer, *, before_local_split=False):
    """Check the saved three/four-group contract without assigning any LR."""
    multiplier = _defense_roll_readout_multiplier(policy)
    local_multiplier = _distance_local_roll_lr_multiplier(policy)
    split = local_multiplier is not None and not before_local_split
    if (optimizer is not policy.optimizer or type(optimizer) is not torch.optim.Adam
            or len(optimizer.param_groups) != (4 if split else 3)
            or getattr(policy, 'full_tactic_head_optimizer_version', None) is not None
            or policy.action_net.input_scale != 1.):
        raise ValueError('Direct Roll LR requires the canonical unscaled three/four-group Adam')
    expected = _defense_roll_readout_group_members(policy)
    roles = (('semantic_actor_first_role', 'base'),
             ('semantic_actor_first_role', 'semantic_actor_first'),
             ('defense_roll_readout_role', 'direct_roll_readout'))
    scales = (1., SEMANTIC_ACTOR_FIRST_LR_MULTIPLIER, multiplier)
    if split:
        base, semantic, direct = expected
        # Four direct-network parameters, then the existing Roll distance
        # parameter and (when explicitly enabled) independent Light weights.
        direct_count = 8 if getattr(policy, 'spacing_light_readout_version', None) is not None else 4
        expected = (base, semantic, direct[:direct_count], direct[direct_count:])
        roles += (('distance_local_roll_role', 'distance_local_roll'),)
        scales += (local_multiplier,)
    role_keys = {'semantic_actor_first_role', 'defense_roll_readout_role', 'distance_local_roll_role'}
    for group, wanted, (key, role), scale in zip(optimizer.param_groups, expected, roles, scales):
        if (group.get(key) != role or any(other in group for other in role_keys-{key})
                or group.get('lr_multiplier') != scale or len(group['params']) != len(wanted)
                or any(a is not b for a, b in zip(group['params'], wanted))):
            raise ValueError('Direct Roll optimizer membership/order/multiplier changed')
    excluded = {'params', 'lr', 'lr_multiplier'} | role_keys
    options = [{k: v for k, v in group.items() if k not in excluded} for group in optimizer.param_groups]
    if any(option != options[0] for option in options[1:]) or options[0].get('weight_decay', 0.) != 0.:
        raise ValueError('Direct Roll Adam options must equal unchanged base options')
    return scales


def apply_defense_roll_readout_lr_multipliers(policy, optimizer):
    """Assign saved three/four-group multipliers from native base, never accumulate."""
    scales = _validate_defense_roll_readout_optimizer_groups(policy, optimizer)
    base_lr = optimizer.param_groups[0]['lr']
    for group, scale in zip(optimizer.param_groups[1:], scales[1:]):
        group['lr'] = base_lr * scale


def _split_distance_local_roll_optimizer_group(policy):
    multiplier = _distance_local_roll_lr_multiplier(policy)
    if multiplier is None:
        raise ValueError('Distance-local optimizer split requires an explicit multiplier')
    optimizer = policy.optimizer
    scales = _validate_defense_roll_readout_optimizer_groups(policy, optimizer, before_local_split=True)
    base_lr = optimizer.param_groups[0]['lr']
    if [g['lr'] for g in optimizer.param_groups] != [base_lr*s for s in scales]:
        raise ValueError('Refusing to change inconsistent predecessor learning rates')
    direct = optimizer.param_groups[2]
    direct_count = 8 if getattr(policy, 'spacing_light_readout_version', None) is not None else 4
    local = direct['params'][direct_count:]
    options = {k: v for k, v in direct.items()
               if k not in ('params', 'lr', 'lr_multiplier', 'defense_roll_readout_role')}
    direct['params'] = direct['params'][:direct_count]
    optimizer.param_groups.append({**options, 'params': local, 'lr': base_lr*multiplier,
        'lr_multiplier': multiplier, 'distance_local_roll_role': 'distance_local_roll'})


def migrate_distance_local_roll_learning_rate(model, *, multiplier, evidence_source):
    """Detached LR-only split of existing eleven weights; retain every Adam state."""
    from .boundary_ppo import BoundaryMaskablePPO
    from .distance_local_roll_readout import VERSION
    rng = capture_rng_state()
    mutated = False
    try:
        if (type(model) is not BoundaryMaskablePPO or type(model.policy) is not FullTacticMaskablePolicy
                or model.get_env() is not None or model.get_vec_normalize_env() is not None
                or type(model.rollout_buffer) is not MaskableRolloutBuffer
                or model.rollout_buffer.pos or model.rollout_buffer.full
                or type(multiplier) not in (int, float) or not math.isfinite(multiplier) or multiplier <= 0.
                or not isinstance(evidence_source, str) or not evidence_source.strip()
                or any(getattr(model, k, False) for k in
                       ('_optimizer_tainted', '_architecture_migration_failed', '_observation_migration_failed', '_batch_ready'))):
            raise ValueError('Distance-local LR migration requires clean detached BoundaryPPO, empty rollout, positive multiplier and evidence')
        policy, optimizer = model.policy, model.policy.optimizer
        if (getattr(policy, 'distance_local_roll_lr_multiplier', None) is not None
                or model.policy_kwargs.get('distance_local_roll_lr_multiplier') is not None
                or getattr(policy, 'distance_local_roll_version', None) != VERSION
                or hasattr(model, 'distance_local_roll_lr_migration')
                or getattr(model, 'frozen_policy_parameter_names', ())
                or any(p.grad is not None or not p.requires_grad for p in policy.parameters())):
            raise ValueError('Distance-local LR migration requires the unfrozen unsplit distance branch without pending gradients')
        for name in ('distance_local_roll_version', 'defense_roll_readout_version',
                     'defense_roll_readout_optimizer_version', 'defense_roll_readout_lr_multiplier',
                     'semantic_actor_first_optimizer_version'):
            if model.policy_kwargs.get(name) != getattr(policy, name):
                raise ValueError('Distance-local LR predecessor constructor metadata mismatch')
        scales = _validate_defense_roll_readout_optimizer_groups(policy, optimizer)
        old_lrs = [g['lr'] for g in optimizer.param_groups]
        if old_lrs != [old_lrs[0]*s for s in scales]:
            raise ValueError('Refusing to change inconsistent predecessor learning rates')
        parameters = dict(policy.named_parameters())
        before, adam = parameter_hashes(model), optimizer_state_hashes(model)
        counts = {k: getattr(model, k) for k in ('num_timesteps', '_n_updates', '_episode_num',
                  '_total_timesteps', '_current_progress_remaining', 'boundary_policy_version')}
        mutated = True
        policy.distance_local_roll_lr_multiplier = float(multiplier)
        _split_distance_local_roll_optimizer_group(policy)
        model.policy_kwargs = {**model.policy_kwargs, 'distance_local_roll_lr_multiplier': float(multiplier)}
        apply_defense_roll_readout_lr_multipliers(policy, optimizer)
        after_adam = optimizer_state_hashes(model)
        expected_old_groups = deepcopy(adam['groups'])
        expected_old_groups[2]['params'].remove('distance_local_roll.weight')
        if (parameter_hashes(model) != before or after_adam['state'] != adam['state']
                or after_adam['groups'][:3] != expected_old_groups
                or any(parameters[n] is not p for n, p in policy.named_parameters())
                or counts != {k: getattr(model, k) for k in counts}):
            raise RuntimeError('Distance-local LR split changed protected parameters, Adam, old LR/order or counters')
        model._last_obs = model._last_original_obs = None
        model._last_episode_starts = np.ones(model.n_envs, dtype=bool)
        report = dict(schema='distance_local_roll_adam_lr_multiplier_v1', multiplier=float(multiplier),
            evidence_source=evidence_source, parameter_names=['distance_local_roll.weight'],
            optimizer_group_index=3, old_group_learning_rates=old_lrs,
            new_group_learning_rates=[g['lr'] for g in optimizer.param_groups],
            all_parameters_buffers_and_Adam_moments_steps_exact=True, old_learning_rates_preserved=True,
            optimizer_object_preserved=True, forward_unchanged=True, optimizer_trajectory_preserved=False,
            no_training_performed=True, native_counters=counts, sampling_RNG_preserved=True,
            restart_requires_new_episode=True)
        model.distance_local_roll_lr_migration = deepcopy(report)
        return report
    except BaseException:
        if mutated:
            model._architecture_migration_failed = True
            model._optimizer_tainted = True
        raise
    finally:
        restore_rng_state(rng)


def migrate_defense_roll_readout_learning_rate(model, *, multiplier, evidence_source):
    """Offline LR-only migration of an existing branch and native two-group Adam."""
    from .boundary_ppo import BoundaryMaskablePPO
    rng = capture_rng_state()
    mutated = False
    try:
        if (type(model) is not BoundaryMaskablePPO or type(model.policy) is not FullTacticMaskablePolicy
                or model.get_env() is not None or model.get_vec_normalize_env() is not None
                or type(model.rollout_buffer) is not MaskableRolloutBuffer
                or model.rollout_buffer.pos or model.rollout_buffer.full
                or not isinstance(evidence_source, str) or not evidence_source.strip()
                or type(multiplier) not in (int, float) or multiplier not in DEFENSE_ROLL_READOUT_LR_CHOICES
                or any(getattr(model, k, False) for k in
                       ('_optimizer_tainted', '_architecture_migration_failed', '_observation_migration_failed', '_batch_ready'))):
            raise ValueError('Direct Roll LR migration requires detached clean BoundaryPPO, empty rollout, evidence and multiplier 10 or 30')
        policy, optimizer = model.policy, model.policy.optimizer
        if (getattr(policy, 'defense_roll_readout_optimizer_version', None) is not None
                or model.policy_kwargs.get('defense_roll_readout_optimizer_version') is not None
                or model.policy_kwargs.get('defense_roll_readout_lr_multiplier') is not None
                or model.policy_kwargs.get('semantic_actor_first_optimizer_version') != SEMANTIC_ACTOR_FIRST_LR_VERSION
                or model.policy_kwargs.get('defense_roll_readout_version') != getattr(policy, 'defense_roll_readout_version', None)
                or hasattr(model, 'defense_roll_readout_lr_migration')
                or any(p.grad is not None or not p.requires_grad for p in policy.parameters())):
            raise ValueError('Direct Roll LR migration requires unfrozen parameters, no pending gradients and no previous LR migration')
        old_base, old_semantic = _validate_semantic_actor_first_optimizer_groups(policy, optimizer)
        _defense_roll_readout_group_members(policy)
        if old_semantic['lr'] != old_base['lr'] * SEMANTIC_ACTOR_FIRST_LR_MULTIPLIER:
            raise ValueError('Refusing to change inconsistent old semantic LR')
        before, adam = parameter_hashes(model), optimizer_state_hashes(model)
        parameters = dict(policy.named_parameters())
        counts = {k: getattr(model, k) for k in
                  ('num_timesteps', '_n_updates', '_episode_num', '_total_timesteps',
                   '_current_progress_remaining', 'boundary_policy_version')}
        old_lrs = [old_base['lr'], old_semantic['lr']]
        mutated = True
        policy.defense_roll_readout_optimizer_version = DEFENSE_ROLL_READOUT_LR_VERSION
        policy.defense_roll_readout_lr_multiplier = float(multiplier)
        _split_defense_roll_readout_optimizer_group(policy)
        model.policy_kwargs = {**model.policy_kwargs,
            'defense_roll_readout_optimizer_version': DEFENSE_ROLL_READOUT_LR_VERSION,
            'defense_roll_readout_lr_multiplier': float(multiplier)}
        apply_defense_roll_readout_lr_multipliers(policy, optimizer)
        if (parameter_hashes(model) != before or optimizer_state_hashes(model)['state'] != adam['state']
                or any(parameters[name] is not p for name, p in policy.named_parameters())
                or old_lrs != [group['lr'] for group in optimizer.param_groups[:2]]
                or counts != {k: getattr(model, k) for k in counts}):
            raise RuntimeError('Direct Roll LR migration changed protected weights, Adam state, old LR or counters')
        model._last_obs = model._last_original_obs = None
        model._last_episode_starts = np.ones(model.n_envs, dtype=bool)
        report = dict(schema=DEFENSE_ROLL_READOUT_LR_VERSION, multiplier=float(multiplier),
            evidence_source=evidence_source, parameter_names=[name for name in parameters if name.startswith('defense_roll_readout.')],
            old_group_learning_rates=old_lrs, new_group_learning_rates=[group['lr'] for group in optimizer.param_groups],
            all_parameters_and_Adam_moments_steps_exact=True, old_learning_rates_preserved=True,
            optimizer_object_preserved=True, forward_unchanged=True, optimizer_trajectory_preserved=False,
            no_training_performed=True, native_counters=counts, sampling_RNG_preserved=True,
            restart_requires_new_episode=True,
            scheduler='native base assignment, then semantic=base*.01 and direct=base*saved_multiplier; never cumulative')
        model.defense_roll_readout_lr_migration = deepcopy(report)
        return report
    except BaseException:
        if mutated:
            model._architecture_migration_failed = True
            model._optimizer_tainted = True
        raise
    finally:
        restore_rng_state(rng)


def migrate_semantic_actor_first_learning_rate(model, *, evidence_source):
    """Detached LR-only experiment: preserve weights, Adam state, RNG and counters.

    Only the semantic actor first Linear's weight and bias use base LR * .01.
    Native Adam, losses, clipping and all other learning rates are unchanged.
    This does not repair global gradient conditioning or guarantee improvement.
    """
    rng = capture_rng_state()
    try:
        return _migrate_semantic_actor_first_learning_rate(model, evidence_source)
    finally:
        restore_rng_state(rng)


def _migrate_semantic_actor_first_learning_rate(model, evidence_source):
    from .boundary_ppo import BoundaryMaskablePPO
    if (not isinstance(evidence_source, str) or not evidence_source.strip()
            or not isinstance(model, BoundaryMaskablePPO) or type(model.policy) is not FullTacticMaskablePolicy
            or model.get_env() is not None or tuple(model.action_space.nvec) != ACTION_DIMS
            or hasattr(model, 'semantic_actor_first_lr_migration')
            or any(getattr(model, key, False) for key in
                   ('_optimizer_tainted', '_architecture_migration_failed', '_observation_migration_failed', '_batch_ready'))):
        raise ValueError('Semantic LR migration requires detached clean BoundaryMaskablePPO and evidence')
    policy, optimizer = model.policy, model.policy.optimizer
    parameters = dict(policy.named_parameters())
    if (getattr(policy, 'semantic_actor_first_optimizer_version', None) is not None
            or model.policy_kwargs.get('semantic_actor_first_optimizer_version') is not None
            or getattr(policy, 'full_tactic_head_optimizer_version', None) is not None
            or model.policy_kwargs.get('full_tactic_head_optimizer_version') is not None
            or policy.full_tactic_head_input_scale != 1. or policy.action_net.input_scale != 1.
            or model.policy_kwargs.get('full_tactic_head_input_scale', 1.) != 1.
            or type(optimizer) is not torch.optim.Adam or len(optimizer.param_groups) != 1
            or type(model.rollout_buffer) is not MaskableRolloutBuffer
            or model.rollout_buffer.pos or model.rollout_buffer.full or model.get_vec_normalize_env() is not None
            or getattr(model, 'frozen_policy_parameter_names', ())
            or getattr(model, 'tactic_only_critic_training_scope', None) is not None
            or any(p.grad is not None or not p.requires_grad for p in parameters.values())):
        raise ValueError('Semantic LR migration requires empty rollout, unfrozen parameters and one native unscaled Adam group')
    original = optimizer.param_groups[0]
    if (len(original['params']) != len(parameters)
            or any(a is not b for a, b in zip(original['params'], parameters.values()))
            or any(key in original for key in ('lr_multiplier', 'head_coordinate_role', 'semantic_actor_first_role'))
            or original.get('weight_decay', 0.) != 0.):
        raise ValueError('Semantic LR migration requires canonical Adam membership/options')
    _semantic_actor_first_group_members(policy)
    before, adam_before = parameter_hashes(model), optimizer_state_hashes(model)
    counters = {key: getattr(model, key) for key in
                ('num_timesteps', '_n_updates', '_episode_num', 'boundary_policy_version')}
    try:
        policy.semantic_actor_first_optimizer_version = SEMANTIC_ACTOR_FIRST_LR_VERSION
        _split_semantic_actor_first_optimizer_groups(policy)
        model.policy_kwargs = {**model.policy_kwargs,
            'semantic_actor_first_optimizer_version': SEMANTIC_ACTOR_FIRST_LR_VERSION}
        if (parameter_hashes(model) != before or optimizer_state_hashes(model)['state'] != adam_before['state']
                or any(p is not parameters[name] for name, p in policy.named_parameters())
                or counters != {key: getattr(model, key) for key in counters}):
            raise RuntimeError('Semantic LR migration changed parameters, Adam state or counters')
        model._last_obs = model._last_original_obs = None
        model._last_episode_starts = np.ones(model.n_envs, dtype=bool)
        report = dict(schema=SEMANTIC_ACTOR_FIRST_LR_VERSION, migration_id=uuid.uuid4().hex,
            evidence_source=evidence_source, parameter_names=list(SEMANTIC_ACTOR_FIRST_PARAMETERS),
            learning_rate_multiplier=SEMANTIC_ACTOR_FIRST_LR_MULTIPLIER,
            base_learning_rate=original['lr'], semantic_first_learning_rate=original['lr'] * SEMANTIC_ACTOR_FIRST_LR_MULTIPLIER,
            scheduler='Native SB3 base schedule followed by base_lr * .01 assignment; never cumulative',
            all_parameters_and_Adam_exact=True, parameter_objects_unchanged=True,
            optimizer_object_preserved=True, adam_moments_and_steps_reset=False, forward_unchanged=True,
            frozen_parameters=[], native_PPO_GAE_loss_clipping_and_Adam_preserved=True,
            optimizer_trajectory_preserved=False, sampling_RNG_preserved=True, counters=counters,
            restart_requires_new_episode=True, training_performed=False)
        model.semantic_actor_first_lr_migration = deepcopy(report)
        model.policy_variant = str(getattr(model, 'policy_variant', VARIANT)) + '+' + SEMANTIC_ACTOR_FIRST_LR_VERSION
        return report
    except BaseException:
        model._architecture_migration_failed = True
        model._optimizer_tainted = True
        raise


def _split_full_tactic_head_optimizer_groups(policy):
    """Split native Adam membership without replacing any parameter or state."""
    optimizer = policy.optimizer
    parameters = list(policy.parameters())
    if (type(optimizer) is not torch.optim.Adam or len(optimizer.param_groups) != 1
            or policy.action_net.input_scale != 512.
            or policy.full_tactic_head_optimizer_version != HEAD_OPTIMIZER_SCALE_VERSION):
        raise ValueError('Head coordinate groups require one native Adam group and scale512')
    original = optimizer.param_groups[0]
    if (len(original['params']) != len(parameters)
            or any(a is not b for a, b in zip(original['params'], parameters))
            or any(key in original for key in ('lr_multiplier', 'head_coordinate_role'))
            or original.get('weight_decay', 0.) != 0.):
        raise ValueError('Head coordinate groups require canonical membership and zero weight decay')
    head = [policy.action_net.weight, policy.action_net.weight_extra]
    head_set = set(head)
    options = {key: value for key, value in original.items() if key != 'params'}
    optimizer.param_groups = [
        {**options, 'params': [p for p in parameters if p not in head_set],
         'lr_multiplier': 1., 'head_coordinate_role': 'base'},
        {**options, 'params': head, 'lr': original['lr'] * 512., 'eps': original['eps'] / 512.,
         'lr_multiplier': 512., 'head_coordinate_role': 'scaled_head_weight'}]


def apply_full_tactic_head_optimizer_lr_multipliers(policy, optimizer):
    """Apply explicit saved coordinate factors after SB3 sets the base schedule."""
    version = getattr(policy, 'full_tactic_head_optimizer_version', None)
    if version is None:
        return
    if (version != HEAD_OPTIMIZER_SCALE_VERSION or optimizer is not policy.optimizer
            or type(optimizer) is not torch.optim.Adam or len(optimizer.param_groups) != 2
            or policy.action_net.input_scale != 512.):
        raise ValueError('Invalid saved head coordinate optimizer')
    base, head = optimizer.param_groups
    wanted_head = [policy.action_net.weight, policy.action_net.weight_extra]
    head_set = set(wanted_head)
    wanted_base = [p for p in policy.parameters() if p not in head_set]
    for group, wanted, role, multiplier in (
            (base, wanted_base, 'base', 1.), (head, wanted_head, 'scaled_head_weight', 512.)):
        if (group.get('head_coordinate_role') != role or group.get('lr_multiplier') != multiplier
                or len(group['params']) != len(wanted)
                or any(a is not b for a, b in zip(group['params'], wanted))):
            raise ValueError('Head coordinate membership/multiplier was changed')
    if head['eps'] != base['eps'] / 512.:
        raise ValueError('Head coordinate epsilon ratio was changed')
    # Native scheduling has just assigned the same base LR to both groups.
    for group in optimizer.param_groups:
        group['lr'] *= group['lr_multiplier']


def prepare_heavy_tap_scope(model, scope, *, migrate=False):
    """Explicit detached support migration; actual masks carry the finite scope.

    No parameters, optimizer state or RNG are changed. Old transitions may not
    be reevaluated under the narrower action space.
    """
    from .heavy_tap_scope import normalize_heavy_tap_scope
    from .attack_facing_gate import INTRINSIC_RUN_SCOPE_VERSIONS
    scope=normalize_heavy_tap_scope(scope)
    policy=model.policy
    if type(policy) is not FullTacticMaskablePolicy:
        raise ValueError('HeavyTap scope requires the explicit full15 policy')
    if scope is not None and (getattr(policy,'attack_facing_rule',None) or {}).get('version') not in INTRINSIC_RUN_SCOPE_VERSIONS:
        raise ValueError('HeavyTap scope requires the v4 running/jumping rule')
    current=normalize_heavy_tap_scope(getattr(policy,'heavy_tap_scope',None))
    if current==scope:return None
    if not migrate:
        raise ValueError('checkpoint HeavyTap scope differs: explicit --migrate-heavy-tap-scope required')
    if scope is None or (getattr(policy,'attack_facing_rule',None) or {}).get('version') not in INTRINSIC_RUN_SCOPE_VERSIONS:
        raise ValueError('HeavyTap migration requires an enabled scope and the v4 running/jumping rule')
    old_buffer=getattr(model,'rollout_buffer',None)
    discarded=dict(pos=getattr(old_buffer,'pos',0),full=getattr(old_buffer,'full',False),
                   last_observation_present=getattr(model,'_last_obs',None) is not None)
    if old_buffer is not None:old_buffer.reset()
    model._last_obs=None
    policy.heavy_tap_scope=deepcopy(scope)
    policy.action_dist=SprintAttackDistribution(tuple(policy.action_space.nvec),attack_facing_rule=policy.attack_facing_rule,
                                                heavy_tap_scope=scope)
    model.policy_kwargs={**model.policy_kwargs,'heavy_tap_scope':deepcopy(scope)}
    manifest=dict(version=scope['version'],from_scope=current,to_scope=deepcopy(scope),
        changed_action_support=True,old_rollout_discarded=discarded,old_samples_reinterpreted=False,
        observation_schema_sha256=policy.full_tactic_schema['sha256'],
        parameters_optimizer_and_rng_unchanged=True,requires_new_episode=True,
        physical_Heavy_must_be_released_at_new_boundary=True,
        final_actual_mask_saved_and_used_for_PPO=True)
    model.heavy_tap_scope_migration_manifest=manifest
    return manifest


def prepare_attack_facing_rule(model, rule, *, migrate=False):
    """Explicit checkpoint rule transition at a detached boundary, never training.

    Parameters/Adam/RNG and input schema are untouched. Any existing rollout is
    discarded, never reevaluated under the changed support/probability rule.
    """
    from .attack_facing_gate import normalize_rule
    rule=normalize_rule(rule)
    policy=model.policy
    current=normalize_rule(getattr(policy,'attack_facing_rule',None))
    if getattr(policy,'heavy_tap_scope',None) is not None:
        from .attack_facing_gate import INTRINSIC_RUN_SCOPE_VERSIONS
        if rule is None or rule['version'] not in INTRINSIC_RUN_SCOPE_VERSIONS:
            raise ValueError('active HeavyTap scope requires the v4 running/jumping rule')
    from .attack_facing_gate import GUARD_ORIGIN_VERSION
    if rule is not None and rule['version']==GUARD_ORIGIN_VERSION:
        if any(name not in policy.full_tactic_schema['appended_names'] for name in ('self_guard_active',GUARD_RESET_FEATURE)):
            raise ValueError('Guard-origin rule requires existing Guard active/ready observation fields')
    if type(policy) is not FullTacticMaskablePolicy:
        raise ValueError('attack-facing rule requires the explicit full15 policy')
    if current==rule:return None
    if not migrate:
        raise ValueError('checkpoint attack rule differs: explicit --migrate-attack-facing-rule required')
    if rule is None:
        raise ValueError('facing migration needs an enabled explicit runtime rule')
    old_buffer=getattr(model,'rollout_buffer',None)
    discarded=dict(pos=getattr(old_buffer,'pos',0),full=getattr(old_buffer,'full',False),
                   last_observation_present=getattr(model,'_last_obs',None) is not None)
    if old_buffer is not None:old_buffer.reset()
    model._last_obs=None
    policy.attack_facing_rule=deepcopy(rule)
    # A live in-memory legacy policy may carry a cached pre-facing layout.
    # Recompile named offsets once, before its first new-rule observation.
    policy.__dict__.pop('_full_tactic_sprint_layout',None)
    policy.action_dist=SprintAttackDistribution(tuple(policy.action_space.nvec),attack_facing_rule=rule,
                                                heavy_tap_scope=getattr(policy,'heavy_tap_scope',None))
    model.policy_kwargs={**model.policy_kwargs,'attack_facing_rule':deepcopy(rule)}
    manifest=dict(version=rule['version'],from_rule=current,to_rule=deepcopy(rule),
        changed_action_support=True,old_rollout_discarded=discarded,old_samples_reinterpreted=False,
        observation_schema_sha256=policy.full_tactic_schema['sha256'],
        parameters_optimizer_and_rng_unchanged=True,requires_new_episode=True,
        threshold_is_user_rule_not_validated_future_hit_guarantee=True)
    model.attack_facing_migration_manifest=manifest
    return manifest


def migrate_tactic_only_residual(model):
    """Explicit detached zero-output extension, not BC/PPO or an implicit resume change."""
    return _migrate_output_residual(model, sprint=False)


def migrate_sprint_only_residual(model):
    """Separate fresh Adam parameters; never append rows to an aged tactic tensor."""
    return _migrate_output_residual(model, sprint=True)


def _migrate_output_residual(model, *, sprint):
    rng = capture_rng_state()
    try:
        policy = model.policy
        branch_name = 'sprint_only_residual' if sprint else 'tactic_only_residual'
        version_name = branch_name + '_version'
        version = SPRINT_ONLY_RESIDUAL_V1 if sprint else TACTIC_ONLY_RESIDUAL_V1
        if (type(policy) is not FullTacticMaskablePolicy or model.get_env() is not None
                or getattr(policy, version_name, None) is not None
                or (sprint and getattr(policy, 'tactic_only_residual_version', None) != TACTIC_ONLY_RESIDUAL_V1)
                or tuple(model.action_space.nvec) != ACTION_DIMS
                or type(policy.optimizer) is not torch.optim.Adam
                or len(policy.optimizer.param_groups) != 1
                or any(getattr(model, name, False) for name in ('_batch_ready', '_optimizer_tainted',
                                                               '_architecture_migration_failed'))
                or any(p.grad is not None for p in policy.parameters())):
            raise ValueError('Output residual migration needs a clean detached full policy and a valid explicit predecessor')
        old = dict(policy.named_parameters())
        group = policy.optimizer.param_groups[0]['params']
        if len(group) != len(old) or any(a is not b for a, b in zip(group, old.values())):
            raise ValueError('Optimizer parameter membership/order mismatch')
        before, adam = parameter_hashes(model), optimizer_state_hashes(model)
        counts = {name: getattr(model, name) for name in ('num_timesteps', '_n_updates', '_episode_num')}
        reference = policy.action_net.weight
        setattr(policy, branch_name, TacticOnlyResidual(policy.mlp_extractor.latent_dim_pi,
            len(policy.full_tactic_schema['appended_names']), device=reference.device, dtype=reference.dtype,
            output_dimension=3 if sprint else 15))
        setattr(policy, version_name, version)
        model.policy_kwargs = {**model.policy_kwargs, version_name: version}
        policy.optimizer.param_groups[0]['params'] = list(policy.parameters())
        now = dict(policy.named_parameters())
        new_names = sorted(set(now) - set(old))
        if (any(now[n] is not p for n, p in old.items())
                or any(parameter_hashes(model)[n] != value for n, value in before.items())
                or optimizer_state_hashes(model)['state'] != adam['state']
                or any(now[n] in policy.optimizer.state for n in new_names)):
            raise RuntimeError('Residual migration changed protected parameters/Adam')
        model.rollout_buffer.reset()
        model._last_obs = model._last_original_obs = None
        model._last_episode_starts = np.ones(model.n_envs, dtype=bool)
        model._batch_ready = False
        if counts != {name: getattr(model, name) for name in counts}:
            raise RuntimeError('Residual migration changed PPO counters')
        report = {'schema': version, 'migration_id': uuid.uuid4().hex,
            'zero_output_initialized': True, 'no_training_performed': True,
            'new_parameter_names': new_names, 'new_Adam_state': 'empty_until_first_standard_Adam_update',
            'old_parameters_and_Adam_exact': True, 'PPO_counters_unchanged': counts,
            'input': 'parameter_free_layer_norm_of_current_actor_latent_plus_saved_normalized_full_tail',
            'output': ('3_sprint_logits_only_direction_and_existing_tactic_logits_unchanged' if sprint else
                       '15_tactic_logits_only_first12_direction_sprint_logits_unchanged'),
            'hidden_size': 32, 'rollout_discarded': True, 'restart_requires_new_episode': True}
        setattr(model, branch_name + '_migration', report)
        return deepcopy(report)
    finally:
        restore_rng_state(rng)


def migrate_defense_roll_readout(model):
    """Explicit zero-output Roll extension at a clean, detached episode boundary."""
    from .defense_roll_readout import DirectDefenseRollReadout, VERSION
    rng = capture_rng_state()
    mutated = False
    try:
        policy = model.policy
        if (type(policy) is not FullTacticMaskablePolicy or model.get_env() is not None
                or getattr(policy, 'defense_roll_readout_version', None) is not None
                or getattr(policy, 'tactic_only_residual_version', None) != TACTIC_ONLY_RESIDUAL_V1
                or getattr(policy, 'full_tactic_head_optimizer_version', None) is not None
                or policy.full_tactic_head_input_scale != 1.
                or type(policy.optimizer) is not torch.optim.Adam
                or model.rollout_buffer.pos or model.rollout_buffer.full
                or any(getattr(model, name, False) for name in
                       ('_batch_ready', '_optimizer_tainted', '_architecture_migration_failed', '_observation_migration_failed'))
                or any(p.grad is not None or not p.requires_grad for p in policy.parameters())):
            raise ValueError('Direct Roll migration requires a clean detached unfrozen full policy and empty rollout')
        optimizer = policy.optimizer
        semantic = getattr(policy, 'semantic_actor_first_optimizer_version', None)
        if semantic is None:
            if len(optimizer.param_groups) != 1:
                raise ValueError('Unexpected optimizer groups')
            expected = [list(policy.parameters())]
        else:
            apply_semantic_actor_first_lr_multiplier(policy, optimizer)
            expected = _semantic_actor_first_group_members(policy)
        if any(len(g['params']) != len(w) or any(a is not b for a,b in zip(g['params'],w))
               for g,w in zip(optimizer.param_groups, expected)):
            raise ValueError('Direct Roll migration optimizer membership mismatch')
        old = dict(policy.named_parameters())
        before, adam = parameter_hashes(model), optimizer_state_hashes(model)
        counts = {k:getattr(model,k) for k in ('num_timesteps','_n_updates','_episode_num')}
        # The compensated rank1 head stores FP64 weights but emits FP32 logits.
        # Match the existing output residual, not those internal coordinates;
        # otherwise even a zero branch promotes the whole distribution to FP64.
        ref = policy.tactic_only_residual.net[0].weight
        branch = DirectDefenseRollReadout(policy.full_tactic_schema, device=ref.device, dtype=ref.dtype)
        mutated = True
        policy.defense_roll_readout = branch
        policy.defense_roll_readout_version = VERSION
        model.policy_kwargs = {**model.policy_kwargs, 'defense_roll_readout_version':VERSION}
        # Constructor registers the new module last; preserve canonical base
        # ordering and the existing semantic-first group, including every Adam state.
        optimizer.param_groups[0]['params'].extend(branch.parameters())
        now = dict(policy.named_parameters())
        new_names = [n for n in now if n not in old]
        after = parameter_hashes(model)
        if (any(now[n] is not p for n,p in old.items())
                or any(after[n] != v for n,v in before.items())
                or optimizer_state_hashes(model)['state'] != adam['state']
                or any(now[n] in optimizer.state for n in new_names)):
            raise RuntimeError('Direct Roll migration changed protected parameters/Adam')
        if semantic is not None:
            apply_semantic_actor_first_lr_multiplier(policy, optimizer)
        model.rollout_buffer.reset()
        model._last_obs = model._last_original_obs = None
        model._last_episode_starts = np.ones(model.n_envs, dtype=bool)
        model._batch_ready = False
        assert counts == {k:getattr(model,k) for k in counts}
        report = dict(schema=VERSION, no_training_performed=True,
            zero_output_initialized=True, old_parameters_and_Adam_exact=True,
            new_parameter_names=new_names, new_parameter_count=sum(p.numel() for p in branch.parameters()),
            new_Adam_state='empty_until_first_standard_Adam_update',
            input_contract=branch.get_config(), output='global_Roll_logit13_only_before_masks',
            optimizer_groups=len(optimizer.param_groups), PPO_counters_unchanged=counts,
            restart_requires_new_episode=True)
        model.defense_roll_readout_migration = report
        return deepcopy(report)
    except BaseException:
        if mutated:
            model._architecture_migration_failed = True
            model._optimizer_tainted = True
        raise
    finally:
        restore_rng_state(rng)



def migrate_distance_local_roll_readout(model, *, evidence_source):
    """Detached zero-output extension; append eleven new weights to existing LR30 group."""
    from .boundary_ppo import BoundaryMaskablePPO
    from .distance_local_roll_readout import DistanceLocalRollReadout, VERSION
    rng = capture_rng_state()
    mutated = False
    try:
        if (type(model) is not BoundaryMaskablePPO or type(model.policy) is not FullTacticMaskablePolicy
                or model.get_env() is not None or model.get_vec_normalize_env() is not None
                or type(model.rollout_buffer) is not MaskableRolloutBuffer
                or model.rollout_buffer.pos or model.rollout_buffer.full
                or not isinstance(evidence_source, str) or not evidence_source.strip()
                or any(getattr(model, k, False) for k in
                       ('_optimizer_tainted', '_architecture_migration_failed', '_observation_migration_failed', '_batch_ready'))):
            raise ValueError('Distance-local Roll migration requires clean detached BoundaryPPO, empty rollout and evidence')
        policy, optimizer = model.policy, model.policy.optimizer
        if (getattr(policy, 'distance_local_roll_version', None) is not None
                or model.policy_kwargs.get('distance_local_roll_version') is not None
                or hasattr(policy, 'distance_local_roll') or hasattr(model, 'distance_local_roll_migration')
                or getattr(model, 'frozen_policy_parameter_names', ())
                or any(p.grad is not None or not p.requires_grad for p in policy.parameters())
                or _defense_roll_readout_multiplier(policy) != 30.
                or type(optimizer) is not torch.optim.Adam or len(optimizer.param_groups) != 3):
            raise ValueError('Distance-local Roll migration requires unfrozen LR30 predecessor without pending gradients')
        for name in ('defense_roll_readout_version', 'defense_roll_readout_optimizer_version',
                     'defense_roll_readout_lr_multiplier', 'semantic_actor_first_optimizer_version'):
            if model.policy_kwargs.get(name) != getattr(policy, name):
                raise ValueError('Distance-local Roll predecessor constructor metadata mismatch')
        # Validate before assigning anything. The existing helper only assigns
        # these same LRs once membership and options have passed its checks.
        base_lr = optimizer.param_groups[0]['lr']
        if [g['lr'] for g in optimizer.param_groups] != [base_lr, base_lr*.01, base_lr*30.]:
            raise ValueError('Refusing to change inconsistent predecessor learning rates')
        apply_defense_roll_readout_lr_multipliers(policy, optimizer)
        old = dict(policy.named_parameters())
        before, adam = parameter_hashes(model), optimizer_state_hashes(model)
        counts = {k: getattr(model, k) for k in ('num_timesteps', '_n_updates', '_episode_num',
                  '_total_timesteps', '_current_progress_remaining', 'boundary_policy_version')}
        reference = policy.defense_roll_readout.net[0].weight
        branch = DistanceLocalRollReadout(policy.full_tactic_schema,
            device=reference.device, dtype=reference.dtype)
        mutated = True
        policy.distance_local_roll = branch
        policy.distance_local_roll_version = VERSION
        model.policy_kwargs = {**model.policy_kwargs, 'distance_local_roll_version': VERSION}
        optimizer.param_groups[2]['params'].append(branch.weight)
        apply_defense_roll_readout_lr_multipliers(policy, optimizer)
        now, hashes, after_adam = dict(policy.named_parameters()), parameter_hashes(model), optimizer_state_hashes(model)
        expected_groups = deepcopy(adam['groups'])
        expected_groups[2]['params'].append('distance_local_roll.weight')
        if (any(now[n] is not p for n, p in old.items()) or any(hashes[n] != v for n, v in before.items())
                or after_adam['state'] != adam['state'] or after_adam['groups'] != expected_groups
                or branch.weight in optimizer.state or list(now)[-1] != 'distance_local_roll.weight'
                or counts != {k: getattr(model, k) for k in counts}):
            raise RuntimeError('Distance-local Roll extension changed protected parameters, Adam, LR, order or counters')
        model._last_obs = model._last_original_obs = None
        model._last_episode_starts = np.ones(model.n_envs, dtype=bool)
        report = dict(schema=VERSION, evidence_source=evidence_source, no_training_performed=True,
            zero_output_initialized=True, old_parameters_and_Adam_exact=True,
            old_learning_rates_preserved=True, optimizer_object_preserved=True,
            new_parameter_names=['distance_local_roll.weight'], new_parameter_count=11,
            new_Adam_state='empty_until_first_standard_Adam_update',
            optimizer_group_index=2, learning_rate_multiplier=30.,
            input_contract=branch.get_config(), output='global_Roll_logit13_only_before_unchanged_masks',
            native_counters=counts, sampling_RNG_preserved=True, restart_requires_new_episode=True)
        model.distance_local_roll_migration = deepcopy(report)
        return report
    except BaseException:
        if mutated:
            model._architecture_migration_failed = True
            model._optimizer_tainted = True
        raise
    finally:
        restore_rng_state(rng)


def migrate_full_tactic_policy(model, *, observation_schema, source_action_semantics=None):
    """Explicit migration of a detached checkpoint; discard incompatible rollout.

    Old-mask probabilities are preserved when the old/new running gates agree.
    Opening new choices intentionally renormalizes tactic probabilities. This
    operation is not learning and does not certify newly enabled input mappings.
    """
    rng = capture_rng_state()
    try:
        return _migrate(model, observation_schema, source_action_semantics)
    finally:
        restore_rng_state(rng)


def _migrate(model, schema, source_action_semantics):
    validate_full_tactic_schema(schema)
    if not isinstance(model, MaskablePPO) or type(model.policy) is not AnimationCategoryMaskablePolicy:
        raise ValueError("requires original 8433 AnimationCategory policy, exactly once")
    if model.get_env() is not None:
        raise ValueError("full tactic migration requires detached env=None checkpoint")
    if any(getattr(model, name, False) for name in ("_optimizer_tainted", "_architecture_migration_failed",
                                                   "_observation_migration_failed", "_batch_ready")):
        raise ValueError("cannot migrate tainted parameters or pending optimization")
    semantics = validate_source_action_semantics(source_action_semantics)
    reset_heavy = not (semantics['slot3_semantic'] == 'heavy_tap' and semantics['slot3_enabled'])
    policy = model.policy
    if (policy.animation_category_schema != schema["prefix_schema"]
            or model.policy_kwargs.get("animation_category_schema") != schema["prefix_schema"]
            or model.observation_space.shape != (PREFIX_DIMENSION,)
            or model.observation_space.dtype != np.float32
            or tuple(model.action_space.nvec) != (9, 3, 4)
            or type(policy.mlp_extractor) is not AnimationCategoryExtractor
            or type(policy.action_net) is not nn.Linear or policy.action_net.out_features != 16
            or type(policy.optimizer) is not torch.optim.Adam or len(policy.optimizer.param_groups) != 1
            or type(model.rollout_buffer) is not MaskableRolloutBuffer or model.get_vec_normalize_env() is not None):
        raise ValueError("requires exact prefix, [9,3,4], original extractor/head, Adam and fixed normalization")
    if any(type(extractor) is not FlattenExtractor for extractor in (
            policy.features_extractor, policy.pi_features_extractor, policy.vf_features_extractor)):
        raise ValueError("requires preserved native FlattenExtractor")
    old = dict(policy.named_parameters())
    old_order = list(old.values())
    group = policy.optimizer.param_groups[0]["params"]
    if len(group) != len(old_order) or any(a is not b for a, b in zip(group, old_order)):
        raise ValueError("optimizer parameter membership/order mismatch")
    hashes, states = parameter_hashes(model), optimizer_state_hashes(model)
    head_names = ('action_net.weight', 'action_net.bias')
    old_head = {name: old[name].detach().clone() for name in head_names}
    old_head_adam = {name: deepcopy(policy.optimizer.state.get(old[name], {})) for name in head_names}
    if reset_heavy:
        for name, state in old_head_adam.items():
            for key, value in state.items():
                if key == 'step':continue
                if key not in ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq') or value.shape != old[name].shape:
                    raise ValueError('Unrecognized Adam row state; cannot safely reset only legacy slot3')
    scopes = {name: parameter.requires_grad for name, parameter in old.items()}
    counters = {name: getattr(model, name) for name in ("num_timesteps", "_n_updates", "_episode_num")}
    if hasattr(model, "boundary_policy_version"):
        counters["boundary_policy_version"] = model.boundary_policy_version
    discarded = {"pos": model.rollout_buffer.pos, "full": model.rollout_buffer.full,
                 "last_observation_present": model._last_obs is not None}
    space = full_tactic_observation_space(model.observation_space, schema)
    actions = gym.spaces.MultiDiscrete(ACTION_DIMS)
    extractor, head = FullTacticExtractor(policy.mlp_extractor, schema), AppendTacticHead(policy.action_net)
    buffer = MaskableRolloutBuffer(model.n_steps, space, actions, model.device, gamma=model.gamma,
                                   gae_lambda=model.gae_lambda, n_envs=model.n_envs, **model.rollout_buffer_kwargs)
    old_variant = getattr(model, "policy_variant", "animation_category")
    try:
        policy.mlp_extractor, policy.action_net = extractor, head
        policy.full_tactic_schema = deepcopy(schema)
        policy.full_tactic_head_layout = HEAD_LAYOUT_V1
        policy.full_tactic_head_input_scale = 1.
        policy.__class__ = FullTacticMaskablePolicy
        policy.action_dist = SprintAttackDistribution(ACTION_DIMS)
        model.policy_class = FullTacticMaskablePolicy
        model.policy_kwargs = {**model.policy_kwargs, "full_tactic_schema": deepcopy(schema)}
        model.action_space = policy.action_space = actions
        model.observation_space = policy.observation_space = space
        policy.features_dim = space.shape[0]
        for item in (policy.features_extractor, policy.pi_features_extractor, policy.vf_features_extractor):
            item._features_dim, item._observation_space = space.shape[0], space
        policy.optimizer.param_groups[0]["params"] = list(policy.parameters())
        if reset_heavy:
            with torch.no_grad():
                head.weight[15].copy_(old_head['action_net.weight'][12])
                head.bias[15].copy_(old_head['action_net.bias'][12] + math.log(NEW_TACTIC_NONE_RATIO))
                for name in head_names:
                    for key, value in policy.optimizer.state.get(old[name], {}).items():
                        if key != 'step':value[15].zero_()
        model.rollout_buffer = buffer
        model._last_obs = model._last_original_obs = None
        model._last_episode_starts = np.ones(model.n_envs, dtype=bool)
        if hasattr(model, "_batch_ready"):
            model._batch_ready = False
        now = dict(policy.named_parameters())
        if any(now[name] is not parameter or now[name].requires_grad != scopes[name] for name, parameter in old.items()):
            raise RuntimeError("old parameter identity or trainability changed")
        preserved = [parameter for parameter in policy.parameters() if id(parameter) in {id(p) for p in old_order}]
        if len(preserved) != len(old_order) or any(a is not b for a, b in zip(preserved, old_order)):
            raise RuntimeError("old relative parameter ordering changed")
        after = parameter_hashes(model)
        modified_names = set(head_names) if reset_heavy else set()
        if any(after[name] != digest for name, digest in hashes.items() if name not in modified_names):
            raise RuntimeError("old tensor or buffer changed")
        after_states = optimizer_state_hashes(model)['state']
        if any(after_states.get(name) != state for name, state in states['state'].items() if name not in modified_names):
            raise RuntimeError("old Adam state changed")
        for name in modified_names:
            torch.testing.assert_close(old[name][:15], old_head[name][:15], rtol=0, atol=0)
            expected_row = old_head[name][12] + (math.log(NEW_TACTIC_NONE_RATIO) if name.endswith('.bias') else 0)
            torch.testing.assert_close(old[name][15], expected_row, rtol=0, atol=0)
            current_state = policy.optimizer.state.get(old[name], {})
            if current_state.keys() != old_head_adam[name].keys():
                raise RuntimeError('Adam keys changed during slot3 row reset')
            for key, prior in old_head_adam[name].items():
                expected = prior.clone() if torch.is_tensor(prior) else deepcopy(prior)
                if key != 'step':expected[15].zero_()
                if torch.is_tensor(expected):torch.testing.assert_close(current_state[key], expected, rtol=0, atol=0)
                elif current_state[key] != expected:raise RuntimeError('Adam scalar changed during slot3 row reset')
        if counters != {name: getattr(model, name) for name in counters}:
            raise RuntimeError("training counters changed")
        new_names = sorted(set(now) - set(old))
        if any(not now[name].requires_grad or now[name] in policy.optimizer.state for name in new_names):
            raise RuntimeError("new parameters require trainable, empty Adam state")
        manifest = {"schema": VARIANT, "migration_id": uuid.uuid4().hex,
                    "source_policy_variant": old_variant, "observation_schema_sha256": schema["sha256"],
                    "prefix_dimension": PREFIX_DIMENSION, "new_dimension": space.shape[0],
                    "source_action_dimensions": [9, 3, 4], "new_action_dimensions": list(ACTION_DIMS),
                    "new_parameter_names": new_names, "new_parameter_count": sum(now[n].numel() for n in new_names),
                    "source_action_semantics": semantics,
                    "legacy_slot3_reinitialized_as_new_Heavy": reset_heavy,
                    "preserved_legacy_tactic_slots": [0, 1, 2] if reset_heavy else [0, 1, 2, 3],
                    "legacy_logits_and_value_preserved": not reset_heavy,
                    "legacy_first_three_logits_direction_sprint_and_value_preserved": True,
                    "legacy_joint_probabilities_preserved_when_old_mask_and_gate_agree": not reset_heavy,
                    "old_three_joint_probabilities_preserved_when_old_mask_and_gate_agree": True,
                    "probability_comparison_float32_absolute_tolerance": 2e-6,
                    "new_tactic_initial_logit_relative_to_none": math.log(NEW_TACTIC_NONE_RATIO),
                    "new_tactic_initial_probability_ratio_to_none": NEW_TACTIC_NONE_RATIO,
                    "new_tactic_probability_floor": None,
                    "existing_parameters_and_adam_preserved": not reset_heavy,
                    "preservation_exception": ({'head_parameter_rows': {'action_net.weight': [15], 'action_net.bias': [15]},
                        'new_weight_source_row': 12, 'new_bias_relative_to_none': math.log(NEW_TACTIC_NONE_RATIO),
                        'Adam_moment_rows_zeroed': [15], 'Adam_shared_step_preserved': True,
                        'all_other_parameter_rows_and_Adam_values_exact': True} if reset_heavy else None),
                    "newly_initialized_tactic_slots": list(range(3 if reset_heavy else 4, 15)),
                    "new_adam_state": "empty", "residual_last_layer_initialization": "zero",
                    "rng_preserved": True, "counters": counters, "discarded_rollout": discarded,
                    "restart_requires_new_episode": True, "training_performed": False}
        model.full_tactic_migration_manifest = deepcopy(manifest)
        model.policy_variant = old_variant + "+" + VARIANT
        return manifest
    except BaseException:
        model._architecture_migration_failed = True
        if hasattr(model, "_optimizer_tainted"):
            model._optimizer_tainted = True
        raise


def migrate_full_tactic_head_clock(model, *, clock_contract):
    """Explicit v1 -> v2 standard-Adam layout migration, without optimization.

    A verified birth checkpoint establishes when disabled legacy row15 became
    Heavy. All current weights/moments survive; only Heavy's scalar Adam age is
    corrected by placing it with the eleven actions born in that migration.
    """
    rng=capture_rng_state()
    try:
        return _migrate_head_clock(model,clock_contract)
    finally:
        restore_rng_state(rng)


def migrate_full_tactic_head_input_scale(model, *, input_scale=512., evidence_source):
    """Preserve the frozen forward function, deliberately change optimization.

    Only the two main-head weights are rescaled; their Adam state is retired.
    Bias, critic and output residuals keep their parameters and optimizer state.
    This is an offline, once-only migration, not a runtime probability rule.
    """
    rng = capture_rng_state()
    try:
        return _migrate_full_tactic_head_input_scale(model, input_scale, evidence_source)
    finally:
        restore_rng_state(rng)


def _migrate_full_tactic_head_input_scale(model, input_scale, evidence_source):
    scale = _head_input_scale(input_scale)
    if (scale != 512. or not isinstance(evidence_source, str) or not evidence_source.strip()
            or not isinstance(model, MaskablePPO) or type(model.policy) is not FullTacticMaskablePolicy
            or model.get_env() is not None or tuple(model.action_space.nvec) != ACTION_DIMS
            or hasattr(model, 'full_tactic_head_input_scale_migration')
            or any(getattr(model, key, False) for key in
                   ('_optimizer_tainted', '_architecture_migration_failed', '_observation_migration_failed', '_batch_ready'))):
        raise ValueError('Head input scale migration requires a detached clean Full15 checkpoint, evidence, and one 1-to-512 change')
    policy = model.policy
    head, optimizer = policy.action_net, policy.optimizer
    if (type(head) is not AppendTacticHead or getattr(head, 'input_scale', 1.) != 1.
            or getattr(policy, 'full_tactic_head_input_scale', 1.) != 1.
            or model.policy_kwargs.get('full_tactic_head_input_scale', 1.) != 1.
            or type(optimizer) is not torch.optim.Adam
            or type(model.rollout_buffer) is not MaskableRolloutBuffer
            or model.get_vec_normalize_env() is not None):
        raise ValueError('Head input scale migration requires scale1, native Adam/buffer and fixed normalization')
    parameters = dict(policy.named_parameters())
    grouped = [p for group in optimizer.param_groups for p in group['params']]
    if (len(grouped) != len(set(grouped)) or set(grouped) != set(parameters.values())
            or any(p.grad is not None for p in parameters.values())):
        raise ValueError('Optimizer membership mismatch or pending gradients')
    names = ('action_net.weight', 'action_net.weight_extra')
    staged = {}
    for name in names:
        parameter = parameters[name]
        if parameter.dtype != torch.float32 or not torch.isfinite(parameter).all():
            raise ValueError('Head input scale migration requires finite float32 weights')
        staged[name] = parameter.detach() * scale
        if not torch.isfinite(staged[name]).all():
            raise ValueError('Head input scaling would overflow')
    before, adam_before = parameter_hashes(model), optimizer_state_hashes(model)
    counters = {key: getattr(model, key) for key in ('num_timesteps', '_n_updates', '_episode_num')}
    if hasattr(model, 'boundary_policy_version'):
        counters['boundary_policy_version'] = model.boundary_policy_version
    discarded = {'pos': model.rollout_buffer.pos, 'full': model.rollout_buffer.full,
                 'last_observation_present': model._last_obs is not None}
    flags = {name: parameter.requires_grad for name, parameter in parameters.items()}
    try:
        with torch.no_grad():
            for name in names:
                parameters[name].copy_(staged[name])
                optimizer.state.pop(parameters[name], None)
        head.input_scale = policy.full_tactic_head_input_scale = scale
        model.policy_kwargs = {**model.policy_kwargs, 'full_tactic_head_input_scale': scale}
        after, adam_after = parameter_hashes(model), optimizer_state_hashes(model)
        for name, parameter in parameters.items():
            if parameter.requires_grad != flags[name]:
                raise RuntimeError('Head scale migration changed trainability')
            if name not in names and (before[name] != after[name]
                    or adam_before['state'].get(name) != adam_after['state'].get(name)):
                raise RuntimeError('Head scale migration changed an unrelated parameter/Adam state')
        if (adam_before['groups'] != adam_after['groups']
                or any(parameters[name] in optimizer.state for name in names)
                or counters != {key: getattr(model, key) for key in counters}):
            raise RuntimeError('Head scale migration changed optimizer settings/counters or retained affected moments')
        model.rollout_buffer.reset()
        model._last_obs = model._last_original_obs = None
        model._last_episode_starts = np.ones(model.n_envs, dtype=bool)
        if hasattr(model, '_batch_ready'):
            model._batch_ready = False
        report = dict(schema=HEAD_INPUT_SCALE_VERSION, migration_id=uuid.uuid4().hex,
            evidence_source=evidence_source, old_input_scale=1., new_input_scale=scale,
            changed_parameters=list(names), weight_multiplier=scale, head_input_divisor=scale,
            biases_critic_output_residuals_unchanged=True, parameter_objects_unchanged=True,
            adam_reset_parameters=list(names), adam_reset='entire affected weight state removed; next native Adam step starts at age0',
            other_parameters_and_Adam_exact=True, optimizer_settings_unchanged=True,
            frozen_forward='algebraically equivalent power-of-two scaling; device-specific replay must verify numerical equality',
            optimizer_trajectory_preserved=False,
            optimization_change='head parameter gradients divide by512; global clipping balance and effective head learning speed change; no immediate Skill probability improvement claimed',
            parameters_before=before, parameters_after=after, counters=counters,
            discarded_rollout=discarded, replay_old_rollout_allowed=False, restart_requires_new_episode=True,
            training_performed=False, sampling_RNG_preserved=True)
        model.full_tactic_head_input_scale_migration = deepcopy(report)
        model.policy_variant = str(getattr(model, 'policy_variant', VARIANT)) + '+' + HEAD_INPUT_SCALE_VERSION
        return report
    except BaseException:
        model._architecture_migration_failed = True
        model._optimizer_tainted = True
        raise


def migrate_full_tactic_head_optimizer_scale(model, *, evidence_source):
    """Compensate the scale512 Adam coordinates without changing frozen output.

    Existing scaled-coordinate moments and clocks are preserved. This changes
    only subsequent optimization and is not evidence of policy improvement.
    """
    rng = capture_rng_state()
    try:
        return _migrate_full_tactic_head_optimizer_scale(model, evidence_source)
    finally:
        restore_rng_state(rng)


def _migrate_full_tactic_head_optimizer_scale(model, evidence_source):
    from .boundary_ppo import BoundaryMaskablePPO
    if (not isinstance(evidence_source, str) or not evidence_source.strip()
            or not isinstance(model, BoundaryMaskablePPO)
            or type(model.policy) is not FullTacticMaskablePolicy
            or model.get_env() is not None or tuple(model.action_space.nvec) != ACTION_DIMS
            or hasattr(model, 'full_tactic_head_optimizer_scale_migration')
            or any(getattr(model, key, False) for key in
                   ('_optimizer_tainted', '_architecture_migration_failed', '_observation_migration_failed', '_batch_ready'))):
        raise ValueError('Head optimizer migration requires detached clean BoundaryMaskablePPO and evidence')
    policy = model.policy
    optimizer = policy.optimizer
    if (type(policy.action_net) is not AppendTacticHead or policy.action_net.input_scale != 512.
            or policy.full_tactic_head_input_scale != 512.
            or model.policy_kwargs.get('full_tactic_head_input_scale') != 512.
            or getattr(policy, 'full_tactic_head_optimizer_version', None) is not None
            or model.policy_kwargs.get('full_tactic_head_optimizer_version') is not None
            or type(optimizer) is not torch.optim.Adam or len(optimizer.param_groups) != 1
            or type(model.rollout_buffer) is not MaskableRolloutBuffer
            or model.get_vec_normalize_env() is not None):
        raise ValueError('Head optimizer migration requires ungrouped scale512 Adam and fixed normalization')
    parameters = dict(policy.named_parameters())
    original = optimizer.param_groups[0]
    if (len(original['params']) != len(parameters)
            or any(a is not b for a, b in zip(original['params'], parameters.values()))
            or any(p.grad is not None for p in parameters.values())
            or any(key in original for key in ('lr_multiplier', 'head_coordinate_role'))
            or original.get('weight_decay', 0.) != 0.):
        raise ValueError('Head optimizer migration requires canonical membership, no gradients and zero decay')
    before, adam_before = parameter_hashes(model), optimizer_state_hashes(model)
    counters = {key: getattr(model, key) for key in
                ('num_timesteps', '_n_updates', '_episode_num', 'boundary_policy_version')}
    discarded = dict(pos=model.rollout_buffer.pos, full=model.rollout_buffer.full,
                     last_observation_present=model._last_obs is not None)
    base_lr, base_eps = original['lr'], original['eps']
    try:
        policy.full_tactic_head_optimizer_version = HEAD_OPTIMIZER_SCALE_VERSION
        _split_full_tactic_head_optimizer_groups(policy)
        model.policy_kwargs = {**model.policy_kwargs,
            'full_tactic_head_optimizer_version': HEAD_OPTIMIZER_SCALE_VERSION}
        if (parameter_hashes(model) != before
                or optimizer_state_hashes(model)['state'] != adam_before['state']
                or counters != {key: getattr(model, key) for key in counters}):
            raise RuntimeError('Head coordinate migration changed parameters, Adam state or counters')
        model.rollout_buffer.reset()
        model._last_obs = model._last_original_obs = None
        model._last_episode_starts = np.ones(model.n_envs, dtype=bool)
        model._batch_ready = False
        report = dict(schema=HEAD_OPTIMIZER_SCALE_VERSION, migration_id=uuid.uuid4().hex,
            evidence_source=evidence_source, head_input_scale=512.,
            head_weight_parameters=['action_net.weight', 'action_net.weight_extra'],
            base_learning_rate=base_lr, head_learning_rate=base_lr * 512.,
            base_epsilon=base_eps, head_epsilon=base_eps / 512., head_lr_multiplier=512.,
            scheduler='BoundaryMaskablePPO applies saved group multipliers after native SB3 schedule',
            all_parameters_and_Adam_exact=True, parameter_objects_unchanged=True,
            optimizer_object_preserved=True, adam_moments_and_steps_reset=False,
            native_PPO_GAE_loss_clipping_and_Adam_preserved=True,
            forward_unchanged=True, optimizer_trajectory_preserved=False,
            optimization_change='Restores head effective coordinate step scale; shared-axis coupling remains and Skill decrease or PVP improvement is not guaranteed',
            sampling_RNG_preserved=True, counters=counters, discarded_rollout=discarded,
            replay_old_rollout_allowed=False, restart_requires_new_episode=True, training_performed=False)
        model.full_tactic_head_optimizer_scale_migration = deepcopy(report)
        model.policy_variant = str(getattr(model, 'policy_variant', VARIANT)) + '+' + HEAD_OPTIMIZER_SCALE_VERSION
        return report
    except BaseException:
        model._architecture_migration_failed = True
        model._optimizer_tainted = True
        raise


def migrate_full_tactic_head_rank1(model, *, evidence_source):
    """Replace uniform scale512 coordinates with a fixed semantic-axis scale.

    Preserves the initial function to verified numerical tolerance. The two
    non-diagonally transformed weight moments cannot be preserved as Adam
    coordinates; all other parameters, moments and clocks remain untouched.
    """
    rng = capture_rng_state()
    try:
        return _migrate_full_tactic_head_rank1(model, evidence_source)
    finally:
        restore_rng_state(rng)


def _migrate_full_tactic_head_rank1(model, evidence_source):
    from .boundary_ppo import BoundaryMaskablePPO
    if (not isinstance(evidence_source, str) or not evidence_source.strip()
            or not isinstance(model, BoundaryMaskablePPO) or type(model.policy) is not FullTacticMaskablePolicy
            or model.get_env() is not None or tuple(model.action_space.nvec) != ACTION_DIMS
            or hasattr(model, 'full_tactic_head_rank1_migration')
            or any(getattr(model, key, False) for key in
                   ('_optimizer_tainted', '_architecture_migration_failed', '_observation_migration_failed', '_batch_ready'))):
        raise ValueError('Rank1 migration requires detached clean BoundaryMaskablePPO and evidence')
    policy = model.policy
    head, optimizer = policy.action_net, policy.optimizer
    if (type(head) is not AppendTacticHead or head.input_scale != 512.
            or policy.full_tactic_head_input_scale != 512.
            or model.policy_kwargs.get('full_tactic_head_input_scale') != 512.
            or getattr(head, 'rank1_version', None) is not None
            or getattr(policy, 'full_tactic_head_rank1_version', None) is not None
            or getattr(policy, 'full_tactic_head_optimizer_version', None) != HEAD_OPTIMIZER_SCALE_VERSION
            or model.policy_kwargs.get('full_tactic_head_optimizer_version') != HEAD_OPTIMIZER_SCALE_VERSION
            or type(optimizer) is not torch.optim.Adam or len(optimizer.param_groups) != 2
            or type(model.rollout_buffer) is not MaskableRolloutBuffer
            or model.get_vec_normalize_env() is not None):
        raise ValueError('Rank1 migration requires the explicit scale512 coordinate-compensated source')
    parameters = dict(policy.named_parameters())
    changed = ('action_net.weight', 'action_net.weight_extra')
    old_head = [parameters[name] for name in changed]
    head_set = set(old_head)
    base_group, head_group = optimizer.param_groups
    for group, wanted, role, multiplier in (
            (base_group, [p for p in parameters.values() if p not in head_set], 'base', 1.),
            (head_group, old_head, 'scaled_head_weight', 512.)):
        if (group.get('head_coordinate_role') != role or group.get('lr_multiplier') != multiplier
                or len(group['params']) != len(wanted)
                or any(a is not b for a, b in zip(group['params'], wanted))):
            raise ValueError('Rank1 migration source group membership or multiplier mismatch')
    if (head_group['eps'] != base_group['eps'] / 512.
            or head_group['lr'] != base_group['lr'] * 512.
            or any(p.grad is not None for p in parameters.values())
            or any(p.dtype != torch.float32 or not torch.isfinite(p).all() for p in old_head)):
        raise ValueError('Rank1 migration requires expected LR/epsilon and finite float32 source without gradients')
    ignored_options = {'params', 'lr', 'eps', 'lr_multiplier', 'head_coordinate_role'}
    if ({k: v for k, v in base_group.items() if k not in ignored_options}
            != {k: v for k, v in head_group.items() if k not in ignored_options}):
        raise ValueError('Rank1 migration cannot merge differing native optimizer settings')
    semantic_weight = policy.mlp_extractor.semantic_policy[-1].weight.detach().cpu().double()
    if not torch.isfinite(semantic_weight).all() or not torch.count_nonzero(semantic_weight):
        raise ValueError('Rank1 migration requires a finite nonzero semantic output matrix')
    left, singular, _ = torch.linalg.svd(semantic_weight, full_matrices=False)
    axis = left[:, 0]
    if axis[axis.abs().argmax()] < 0:
        axis = -axis
    _head_rank1_axis(HEAD_RANK1_VERSION, axis.tolist(), head.in_features)
    axis_device = axis.to(device=head.weight.device)
    staged = {}
    for name in changed:
        theta = parameters[name].detach().double()
        staged[name] = theta / 512. + (1. - 1. / 512.) * (theta @ axis_device)[:, None] * axis_device
        if not torch.isfinite(staged[name]).all():
            raise ValueError('Rank1 weight transform overflow')
    before, adam_before = parameter_hashes(model), optimizer_state_hashes(model)
    counters = {key: getattr(model, key) for key in
                ('num_timesteps', '_n_updates', '_episode_num', 'boundary_policy_version')}
    discarded = dict(pos=model.rollout_buffer.pos, full=model.rollout_buffer.full,
                     last_observation_present=model._last_obs is not None)
    base_options = {k: v for k, v in base_group.items()
                    if k not in ('params', 'lr_multiplier', 'head_coordinate_role')}
    try:
        for name in changed:
            setattr(head, name.split('.')[-1], nn.Parameter(staged[name], requires_grad=parameters[name].requires_grad))
            optimizer.state.pop(parameters[name], None)
        head.register_buffer('rank1_axis', axis_device)
        head.rank1_version = policy.full_tactic_head_rank1_version = HEAD_RANK1_VERSION
        head.input_scale = policy.full_tactic_head_input_scale = 1.
        policy.full_tactic_head_rank1_axis = axis.tolist()
        policy.full_tactic_head_optimizer_version = None
        optimizer.param_groups = [{**base_options, 'params': list(policy.parameters())}]
        model.policy_kwargs = {**model.policy_kwargs, 'full_tactic_head_input_scale': 1.,
            'full_tactic_head_optimizer_version': None, 'full_tactic_head_rank1_version': HEAD_RANK1_VERSION,
            'full_tactic_head_rank1_axis': axis.tolist()}
        now = dict(policy.named_parameters())
        after, adam_after = parameter_hashes(model), optimizer_state_hashes(model)
        for name, parameter in parameters.items():
            if name not in changed and (now[name] is not parameter or after[name] != before[name]
                    or adam_after['state'].get(name) != adam_before['state'].get(name)):
                raise RuntimeError('Rank1 migration changed an unrelated parameter or Adam state')
        if (any(now[name] in optimizer.state for name in changed)
                or counters != {key: getattr(model, key) for key in counters}):
            raise RuntimeError('Rank1 migration retained invalid head moments or changed counters')
        model.rollout_buffer.reset()
        model._last_obs = model._last_original_obs = None
        model._last_episode_starts = np.ones(model.n_envs, dtype=bool)
        model._batch_ready = False
        report = dict(schema=HEAD_RANK1_VERSION, migration_id=uuid.uuid4().hex,
            evidence_source=evidence_source, source_optimizer_version=HEAD_OPTIMIZER_SCALE_VERSION,
            source_input_scale=512., rank1_scale=512., input_scale_metadata=1.,
            axis_source='source checkpoint mlp_extractor.semantic_policy[-1].weight leading left singular vector; CPU float64 SVD',
            axis_sign='largest absolute component positive', axis=axis.tolist(),
            axis_sha256=hashlib.sha256(axis.numpy().tobytes()).hexdigest(),
            source_semantic_weight_sha256=before['mlp_extractor.semantic_policy.2.weight'],
            dominant_squared_energy_fraction=float(singular[0].square() / singular.square().sum()),
            head_input='h + (1/512 - 1) * (h @ u) * u',
            head_weight='theta/512 + (1 - 1/512) * (theta @ u) * u',
            head_weight_dtype='float64', head_arithmetic_dtype='float64', output_dtype='latent.dtype',
            replaced_parameters=list(changed), adam_reset_parameters=list(changed),
            adam_reset_reason='Non-diagonal coordinate transform has no exact diagonal Adam second-moment transform',
            native_learning_rate=base_options['lr'], native_epsilon=base_options['eps'], optimizer_groups=1,
            other_parameter_objects_and_Adam_exact=True, optimizer_object_preserved=True,
            sampling_RNG_preserved=True, counters=counters, optimizer_trajectory_preserved=False,
            frozen_forward='algebraically equivalent; requires device-specific probability/logp tolerance validation',
            optimization_change='Only dominant axis remains input-scaled; orthogonal head axes regain native feature scale. Representation-conditioning experiment, no learning success promised.',
            training_performed=False, discarded_rollout=discarded, replay_old_rollout_allowed=False,
            restart_requires_new_episode=True)
        model.full_tactic_head_rank1_migration = deepcopy(report)
        model.policy_variant = str(getattr(model, 'policy_variant', VARIANT)) + '+' + HEAD_RANK1_VERSION
        return report
    except BaseException:
        model._architecture_migration_failed = True
        model._optimizer_tainted = True
        raise


def migrate_full_tactic_fp_observations(model, *, normalization):
    """Explicit four-resource suffix for an existing detached Full15 policy.

    Reuses standard zero-column/Adam padding. Existing tensor Adam ages remain
    unchanged; new moment columns are zero, not independently age-zero states.
    No actor head, old feature column, reward, mask or native counter changes.
    """
    rng = capture_rng_state()
    try:
        return _migrate_full_tactic_fp_observations(model, normalization)
    finally:
        restore_rng_state(rng)


def _migrate_full_tactic_fp_observations(model, normalization):
    from .model_migration import _padded_linear_plan
    if (not isinstance(model, MaskablePPO) or type(model.policy) is not FullTacticMaskablePolicy
            or model.get_env() is not None or tuple(model.action_space.nvec) != ACTION_DIMS
            or any(getattr(model, key, False) for key in
                   ('_optimizer_tainted', '_architecture_migration_failed', '_observation_migration_failed', '_batch_ready'))):
        raise ValueError('FP append requires detached untainted Full15 policy at a closed boundary')
    policy = model.policy
    old_schema = validate_full_tactic_schema(normalization.get('schema'))
    if (normalization.get('kind') != 'fixed_observable_scaling'
            or normalization.get('action_dimensions') != list(ACTION_DIMS)
            or old_schema != policy.full_tactic_schema
            or old_schema != model.policy_kwargs.get('full_tactic_schema')
            or model.observation_space.shape != tuple(old_schema['flat_shape'])
            or set(old_schema['appended_names']) & set(FP_FEATURES)):
        raise ValueError('Exact existing normalization required; FP fields cannot be migrated twice')
    new_schema = make_full_tactic_schema(old_schema['prefix_schema'],
        old_schema['appended_names'] + list(FP_FEATURES),
        feature_bounds=old_schema['feature_bounds'] + [[0., 1.]] * 4)
    new_normalization = {**deepcopy(normalization), 'schema': new_schema}
    old_space = model.observation_space
    if (type(old_space) is not gym.spaces.Box or old_space.dtype != np.float32
            or type(policy.optimizer) is not torch.optim.Adam
            or type(model.rollout_buffer) is not MaskableRolloutBuffer):
        raise ValueError('FP append requires float32 Box, standard Adam and native masked rollout')
    optimizer = policy.optimizer
    parameters = dict(policy.named_parameters())
    grouped = [p for group in optimizer.param_groups for p in group['params']]
    if (len(grouped) != len(set(grouped)) or set(grouped) != set(parameters.values())
            or any(p.grad is not None for p in parameters.values())):
        raise ValueError('Optimizer membership mismatch or unretired parameter gradients')
    extractors = set((policy.features_extractor, policy.pi_features_extractor, policy.vf_features_extractor))
    if any(type(e) is not FlattenExtractor or e.features_dim != old_space.shape[0] for e in extractors):
        raise ValueError('FP append requires the existing full FlattenExtractor transport')
    tail = len(old_schema['appended_names'])
    branches = [('mlp_extractor.full_tactic_policy.0.weight', policy.mlp_extractor.full_tactic_policy, tail),
                ('mlp_extractor.full_tactic_value.0.weight', policy.mlp_extractor.full_tactic_value, tail)]
    for name in ('tactic_only_residual', 'sprint_only_residual'):
        if getattr(policy, name+'_version', None) is not None:
            branch = getattr(policy, name)
            branches.append((name+'.net.0.weight', branch.net, branch.actor_dimension + tail))
    before, adam_before = parameter_hashes(model), optimizer_state_hashes(model)
    flags = {name: p.requires_grad for name, p in parameters.items()}
    counters = {key: getattr(model, key) for key in ('num_timesteps', '_n_updates', '_episode_num')}
    if hasattr(model, 'boundary_policy_version'):
        counters['boundary_policy_version'] = model.boundary_policy_version
    plans = []
    original_states = {}
    for name, sequence, width in branches:
        state = optimizer.state.get(sequence[0].weight, {})
        if state and (set(state) not in ({'step','exp_avg','exp_avg_sq'}, {'step','exp_avg','exp_avg_sq','max_exp_avg_sq'})
                      or any(not torch.is_tensor(v) or not torch.isfinite(v).all() for v in state.values())):
            raise ValueError('Unknown/nonfinite first-layer Adam state')
        if state and (state['step'].numel()!=1 or float(state['step'])<0 or float(state['step'])!=int(float(state['step']))):
            raise ValueError('Invalid first-layer Adam clock')
        original_states[name] = deepcopy(state)
        plans.append(_padded_linear_plan(name, sequence, old_input_dimension=width, optimizer=optimizer))
    new_space = gym.spaces.Box(np.r_[old_space.low, np.zeros(4, np.float32)],
                               np.r_[old_space.high, np.ones(4, np.float32)], dtype=np.float32)
    new_buffer = MaskableRolloutBuffer(model.n_steps, new_space, model.action_space, model.device,
        gamma=model.gamma, gae_lambda=model.gae_lambda, n_envs=model.n_envs, **model.rollout_buffer_kwargs)
    try:
        replacements = {old.weight: new.weight for _, _, old, new, _, _, _ in plans}
        for group in optimizer.param_groups:
            group['params'] = [replacements.get(p, p) for p in group['params']]
        for name, sequence, old, new, state, width, _ in plans:
            sequence[0] = new
            had_state = old.weight in optimizer.state
            optimizer.state.pop(old.weight, None)
            if had_state: optimizer.state[new.weight] = state
            torch.testing.assert_close(new.weight[:, :width], old.weight, rtol=0, atol=0)
            if torch.count_nonzero(new.weight[:, width:]): raise RuntimeError('New FP weights are nonzero')
            for key, value in original_states[name].items():
                if key == 'step': torch.testing.assert_close(state[key], value, rtol=0, atol=0)
                else:
                    torch.testing.assert_close(state[key][:, :width], value, rtol=0, atol=0)
                    if torch.count_nonzero(state[key][:, width:]): raise RuntimeError('New FP moments are nonzero')
        model.observation_space = policy.observation_space = new_space
        policy.features_dim = new_space.shape[0]
        for extractor in extractors:
            extractor._features_dim = new_space.shape[0]
            extractor._observation_space = new_space
        policy.full_tactic_schema = deepcopy(new_schema)
        model.policy_kwargs = {**model.policy_kwargs, 'full_tactic_schema': deepcopy(new_schema)}
        policy.__dict__.pop('_tactic_only_tail', None)
        model.rollout_buffer = new_buffer
        model._last_obs = model._last_original_obs = None
        model._last_episode_starts = np.ones(model.n_envs, dtype=bool)
        after, adam_after = parameter_hashes(model), optimizer_state_hashes(model)
        names = {name for name, _, _ in branches}
        for name, old_parameter in parameters.items():
            current = dict(policy.named_parameters())[name]
            if name not in names and (current is not old_parameter or before[name] != after[name]
                                     or adam_before['state'].get(name) != adam_after['state'].get(name)):
                raise RuntimeError('Unrelated parameter or Adam state changed')
            if current.requires_grad != flags[name]: raise RuntimeError('Trainability changed')
        if adam_before['groups'] != adam_after['groups'] or counters != {key:getattr(model,key) for key in counters}:
            raise RuntimeError('Optimizer settings/order or counters changed')
        report = {'schema':'full_tactic_FP_append_v1', 'old_shape':list(old_space.shape),
            'new_shape':list(new_space.shape), 'appended_names':list(FP_FEATURES),
            'absolute_indices':list(range(old_space.shape[0],new_space.shape[0])),
            'old_schema_sha256':old_schema['sha256'], 'new_schema_sha256':new_schema['sha256'],
            'padded_parameters':[{'name':name,'old_shape':list(old.weight.shape),'new_shape':list(new.weight.shape),
                'new_columns_start':width,'Adam_step_preserved':float(state.get('step',0))}
                for name, _, old, new, state, width, _ in plans],
            'old_parameter_columns_and_Adam_moments_exact':True,'unrelated_parameters_and_Adam_exact':True,
            'new_columns':'zero_weights_and_zero_moments_with_existing_tensor_Adam_step',
            'Adam_column_age_warning':'New columns share the retained tensor step, not age0; first updates can have larger bias-correction magnitude than a fresh tensor. No optimizer algorithm or old moments reset. Inspect new columns after the next real 3e-5 PPO update.',
            'sampling_RNG_preserved':True,'counters':counters,'training_performed':False,
            'action_heads_and_rule_contracts_unchanged':True,'old_8818_prefix_unchanged':old_space.shape==(8818,),
            'old_rollout_discarded':True,'restart_requires_new_episode':True}
        model.full_tactic_fp_observation_migration_manifest = deepcopy(report)
        return new_normalization, report
    except BaseException:
        model._observation_migration_failed = True
        model._optimizer_tainted = True
        raise


def _migrate_head_clock(model,contract):
    if (not isinstance(model,MaskablePPO) or type(model.policy) is not FullTacticMaskablePolicy
            or model.get_env() is not None or tuple(model.action_space.nvec)!=ACTION_DIMS
            or any(getattr(model,key,False) for key in
                   ('_optimizer_tainted','_architecture_migration_failed','_observation_migration_failed','_batch_ready'))):
        raise ValueError('Head clock migration requires detached, untainted full policy without pending update')
    policy=model.policy;head=policy.action_net;optimizer=policy.optimizer
    if (type(head) is not AppendTacticHead or getattr(head,'head_layout',HEAD_LAYOUT_V1)!=HEAD_LAYOUT_V1
            or getattr(policy,'full_tactic_head_layout',HEAD_LAYOUT_V1)!=HEAD_LAYOUT_V1
            or head.weight.shape[0]!=16 or head.weight_extra.shape[0]!=11
            or type(optimizer) is not torch.optim.Adam or len(optimizer.param_groups)!=1):
        raise ValueError('Only explicit legacy16/extra11 standard Adam may migrate once')
    if (not isinstance(contract,dict) or contract.get('schema')!='full_tactic_head_birth_clock_v1'
            or type(contract.get('birth_legacy_step')) is not int or contract['birth_legacy_step']<0
            or type(contract.get('new_action_age')) is not int or contract['new_action_age']<=0
            or not contract.get('birth_migration_id') or not contract.get('evidence')):
        raise ValueError('Unknown head birth clock; verified birth checkpoint evidence required')
    migration=getattr(model,'full_tactic_migration_manifest',{})
    if (migration.get('migration_id')!=contract['birth_migration_id']
            or migration.get('legacy_slot3_reinitialized_as_new_Heavy') is not True):
        raise ValueError('Clock contract must identify the verified disabled-slot Heavy birth migration')
    birth,age=contract['birth_legacy_step'],contract['new_action_age']
    before=dict(policy.named_parameters());order=list(before.values())
    group=optimizer.param_groups[0]['params']
    if len(group)!=len(order) or any(a is not b for a,b in zip(group,order)):
        raise ValueError('Optimizer membership/order differs from policy')
    names=('action_net.weight','action_net.bias','action_net.weight_extra','action_net.bias_extra')
    states={name:deepcopy(optimizer.state.get(before[name],{})) for name in names}
    for name,state in states.items():
        parameter=before[name]
        if (set(state) not in ({'step','exp_avg','exp_avg_sq'},{'step','exp_avg','exp_avg_sq','max_exp_avg_sq'})
                or parameter.grad is not None):
            raise ValueError('Unknown/uninitialized Adam state or pending gradient')
        step=state['step']
        if (not torch.is_tensor(step) or step.numel()!=1 or not torch.isfinite(step).all()
                or float(step)!=int(float(step))):
            raise ValueError('Unknown/nonintegral Adam clock')
        expected=age if name.endswith('_extra') else birth+age
        if int(step)!=expected:
            raise ValueError('Heavy and extra rows are not proven to be from the same birth/update age')
        for key,value in state.items():
            if key!='step' and (not torch.is_tensor(value) or value.shape!=parameter.shape or not torch.isfinite(value).all()):
                raise ValueError('Invalid Adam moment tensor')
    for name in ('weight','bias'):
        left,right=states['action_net.'+name],states['action_net.'+name+'_extra']
        if left.keys()!=right.keys() or getattr(head,name).requires_grad!=getattr(head,name+'_extra').requires_grad:
            raise ValueError('Cannot merge incompatible Adam state or per-row trainability')
    hashes,adam_hashes=parameter_hashes(model),optimizer_state_hashes(model)
    flags={name:p.requires_grad for name,p in before.items()}
    counters={name:getattr(model,name) for name in ('num_timesteps','_n_updates','_episode_num')}
    if hasattr(model,'boundary_policy_version'):counters['boundary_policy_version']=model.boundary_policy_version
    packed_weight=torch.cat((head.weight.detach(),head.weight_extra.detach()),0)
    packed_bias=torch.cat((head.bias.detach(),head.bias_extra.detach()),0)
    old_normalization_schema=deepcopy(policy.full_tactic_schema)
    legacy=nn.Linear(head.in_features,16,device=head.weight.device,dtype=head.weight.dtype)
    replacement=AppendTacticHead(legacy,head_layout=HEAD_LAYOUT_V2,
        input_scale=getattr(head, 'input_scale', 1.))
    new_states={}
    with torch.no_grad():
        for name in ('weight','bias'):
            old_value,old_extra=getattr(head,name),getattr(head,name+'_extra')
            new_value,new_extra=getattr(replacement,name),getattr(replacement,name+'_extra')
            new_value.copy_(old_value[:15]);new_extra.copy_(torch.cat((old_value[15:],old_extra),0))
            new_value.requires_grad_(old_value.requires_grad);new_extra.requires_grad_(old_extra.requires_grad)
            old_state,extra_state=states['action_net.'+name],states['action_net.'+name+'_extra']
            new_states[new_value]={key:value.clone() if key=='step' else value[:15].clone()
                                   for key,value in old_state.items()}
            new_states[new_extra]={key:extra_state[key].clone() if key=='step' else
                                   torch.cat((value[15:],extra_state[key]),0).clone()
                                   for key,value in old_state.items()}
    replacement.train(head.training)
    try:
        policy.action_net=replacement
        for name in names:optimizer.state.pop(before[name])
        optimizer.state.update(new_states)
        optimizer.param_groups[0]['params']=list(policy.parameters())
        policy.full_tactic_head_layout=HEAD_LAYOUT_V2
        model.policy_kwargs={**model.policy_kwargs,'full_tactic_head_layout':HEAD_LAYOUT_V2}
        now=dict(policy.named_parameters())
        after_hashes,after_adam=parameter_hashes(model),optimizer_state_hashes(model)
        for name,value in before.items():
            if name not in names:
                if now[name] is not value or after_hashes[name]!=hashes[name] or after_adam['state'].get(name)!=adam_hashes['state'].get(name):
                    raise RuntimeError('Unrelated parameter or Adam state changed')
            if now[name].requires_grad!=flags[name]:raise RuntimeError('Trainability changed')
        if after_adam['groups']!=adam_hashes['groups']:raise RuntimeError('Optimizer hyperparameters/order changed')
        torch.testing.assert_close(torch.cat((replacement.weight,replacement.weight_extra),0),packed_weight,rtol=0,atol=0)
        torch.testing.assert_close(torch.cat((replacement.bias,replacement.bias_extra),0),packed_bias,rtol=0,atol=0)
        for name in ('weight','bias'):
            main,extra=optimizer.state[getattr(replacement,name)],optimizer.state[getattr(replacement,name+'_extra')]
            old,old_extra=states['action_net.'+name],states['action_net.'+name+'_extra']
            for key in old:
                if key=='step':
                    torch.testing.assert_close(main[key],old[key],rtol=0,atol=0)
                    torch.testing.assert_close(extra[key],old_extra[key],rtol=0,atol=0)
                else:
                    torch.testing.assert_close(torch.cat((main[key],extra[key]),0),
                        torch.cat((old[key],old_extra[key]),0),rtol=0,atol=0)
        if (counters!={name:getattr(model,name) for name in counters}
                or policy.full_tactic_schema!=old_normalization_schema):
            raise RuntimeError('Counter or observation schema changed')
        discarded={'pos':model.rollout_buffer.pos,'full':model.rollout_buffer.full,
                   'last_observation_present':model._last_obs is not None}
        model.rollout_buffer.reset();model._last_obs=model._last_original_obs=None
        model._last_episode_starts=np.ones(model.n_envs,dtype=bool)
        report={'schema':'full_tactic_head_adam_clock_migration_v2','source_layout':HEAD_LAYOUT_V1,
            'target_layout':HEAD_LAYOUT_V2,'clock_contract':deepcopy(contract),
            'legacy_15_Adam_step':birth+age,'new_12_Adam_step':age,
            'only_semantic_optimizer_change':'HeavyTap Adam step corrected to independently verified new-action age',
            'all_27_ordered_weights_and_moments_exact':True,'unrelated_parameters_and_Adam_exact':True,
            'optimizer_object_and_hyperparameters_preserved':True,'standard_torch_Adam':True,
            'observation_schema_and_action_masks_unchanged':True,'counters':counters,'RNG_preserved':True,
            'training_performed':False,'discarded_rollout':discarded,'restart_requires_new_episode':True}
        model.full_tactic_head_clock_migration_manifest=deepcopy(report)
        return report
    except BaseException:
        model._architecture_migration_failed=True
        model._optimizer_tainted=True
        raise
