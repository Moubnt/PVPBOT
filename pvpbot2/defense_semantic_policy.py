"""Opt-in current-frame semantic residual for native masked PPO.

No rollout, device control or optimization on import/migration. Existing actor,
critic and Adam objects survive; new residual outputs start exactly at zero.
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
from .layernorm_policy import FirstLayerNormMaskablePolicy
from .model_migration import parameter_hashes, optimizer_state_hashes

VARIANT = "current_frame_defense_semantic_residual_v2"
TURN_VARIANT = "current_held_direction_turn_residual_v1"
ROLL_FAMILY_SOURCE = {
    "kind": "common_table_properties_not_current_input_to_animation_mapping",
    "file": "data/frame_data/1.17/animations.json",
    "sha256": "02d6fe03f9530989db61b585197c009aa492d4c53685a2898b7fca89850111b6",
    "catalog_sha256": "9b9fb9cfe69a639518a23796405cefe6202eaeac32d239eefd68f982f856c638",
    "table_animation_ids": [27110, 27111, 27112, 27113],
    "tae_hz": 30,
    "mandatory_iframe_tae": [0, 13],
    "dodge_cancel_tae": 21,
    "move_cancel_tae": 22,
    "optional_iframe_not_assumed": True,
    "current_request_mapping_or_latency_verified": False,
}


def _schema_layout(schema):
    """Unwrap named append-only layouts; never guess flattened offsets."""
    if not isinstance(schema, dict):
        raise ValueError("a complete named observation schema is required")
    if "prefix_schema" in schema:
        base, dimension, appended = _schema_layout(schema["prefix_schema"])
        names = schema.get("appended_names")
        if (schema.get("prefix_dimension") != dimension or not isinstance(names, (list, tuple))
                or not names or len(set(names)) != len(names)
                or schema.get("flat_shape") != [dimension + len(names)]):
            raise ValueError("invalid named append-only observation schema")
        forbidden = ("seed", "future", "script", "answer", "planned")
        if any(not isinstance(n, str) or any(word in n.lower() for word in forbidden) for n in names):
            raise ValueError("appended features must be observable current control state")
        return base, dimension + len(names), appended + [(n, dimension + i) for i, n in enumerate(names)]
    required = ("short_shape", "short_names", "long_shape", "candidate_shape", "frame_catalog_sha256")
    if any(k not in schema for k in required):
        raise ValueError("missing structured observation layout")
    count, width = schema["short_shape"]
    if count < 1 or width != len(schema["short_names"]) or len(set(schema["short_names"])) != width:
        raise ValueError("invalid current-frame feature names")
    dimension = sum(int(np.prod(schema[k])) for k in ("short_shape", "long_shape", "candidate_shape"))
    return schema, dimension, []


def semantic_selection(observation_schema, observation_dimension):
    """Return named current-frame indices, physical scalings and source metadata."""
    base, total, appended = _schema_layout(observation_schema)
    if total != observation_dimension:
        raise ValueError("semantic schema and actual observation dimension differ")
    if base["frame_catalog_sha256"] != ROLL_FAMILY_SOURCE["catalog_sha256"]:
        raise ValueError("common roll semantics require the verified 1.17 frame catalog")
    names = base["short_names"]
    count, width = base["short_shape"]
    selected = ["sample_present", "age_fraction", "self_valid", "enemy_valid",
        "self_hp_valid", "self_hp_fraction", "self_stamina_raw_valid", "self_stamina_raw_fraction",
        "self_locked", "enemy_locked", "self_roll_iframe_effect_known", "self_roll_iframe_effect_present",
        "enemy_frame_animation_known", "enemy_frame_phase_known", "enemy_frame_attacks_known",
        "enemy_frame_attack_overflow", "enemy_frame_attack_count_over_32", "enemy_frame_attack_final_end_over_10"]
    for i in range(3):
        selected += [f"enemy_frame_attack{i}_{suffix}" for suffix in ("present", "start_over_3", "end_over_3", "active")]
    selected += ["self_frame_phase_known", "self_frame_iframes_known"]
    for i in range(2):
        selected += [f"self_frame_iframe{i}_{suffix}" for suffix in ("present", "start_over_3", "end_over_3", "active", "optional")]
    for action in ("Dodge", "Move"):
        for load in ("regular", "light_equip_load"):
            selected += [f"self_frame_{action}_{load}_{suffix}" for suffix in ("known", "open", "time_over_3")]
    selected += ["position_valid", "distance_over_20", "forward_over_20", "right_over_20", "height_over_5",
        "facing_valid", "self_toward_enemy", "enemy_toward_self", "velocity_valid",
        "relative_forward_speed_over_15", "relative_right_speed_over_15", "self_speed_over_15",
        "control_state_observed", "control_available", "maintenance_active", "held_keys_observed", "pending_observed",
        "held_w", "held_a", "held_s", "held_d", "held_space", "pending_roll", "last_tactic_roll",
        "last_action_age_known", "last_action_age_over_3"]
    if any(n not in names for n in selected):
        raise ValueError("required current-frame semantics missing: " + str([n for n in selected if n not in names]))
    indices = [(count - 1) * width + names.index(n) for n in selected]
    scales = []
    for name in selected:
        if name in ("self_roll_iframe_effect_known", "self_roll_iframe_effect_present"):
            # The old prefix remains intact, but the new branch must not treat
            # cached zero-timer SpEffect-list presence as actual invincibility.
            # 24-trial raw/TAE audit: defense_frame_alignment_001/result.json.
            # Retain these buffer slots for saved v1 checkpoint compatibility.
            scale = 0.0
        elif name.endswith("_over_3"):
            scale = 3.0  # actual seconds, with separate validity/presence bits
        elif name.endswith("_count_over_32"):
            scale = 32.0
        elif name.endswith("_final_end_over_10"):
            scale = 10.0
        elif name in ("distance_over_20", "forward_over_20", "right_over_20"):
            scale = 4.0  # distance / 5 metres, not an attack-range prediction
        elif name.endswith("speed_over_15"):
            scale = 3.0  # speed / 5 metres per second
        else:
            scale = 1.0
        scales.append(scale)
    # Appended states are declared by the observation producer. These are
    # lifecycle/current command cadence, never opponent scripts or seeds.
    selected += [n for n, _ in appended]
    indices += [i for _, i in appended]
    scales += [1.0] * len(appended)
    constant_names = ["roll_family_table_known", "roll_family_mandatory_iframe_start_s",
                      "roll_family_mandatory_iframe_end_s", "roll_family_dodge_cancel_s", "roll_family_move_cancel_s"]
    constants = [1.0, 0.0, 13 / 30, 21 / 30, 22 / 30]
    return {"names": selected, "indices": indices, "scales": scales,
            "constant_names": constant_names, "constants": constants, "roll_family_source": deepcopy(ROLL_FAMILY_SOURCE),
            "candidate_mapping_valid_changed": False, "raw_animation_ids_in_actor": False,
            "unverified_cached_roll_effect_presence_zero_scaled": True,
            "current_frame_only": True, "predicted_hit_or_damage": False}


# The integer order is the live scheduler's public `DIRECTIONS` tuple.  It is
# deliberately repeated here as data rather than importing input_runtime: a
# policy/checkpoint import must neither construct an input backend nor create
# the Windows input mutex.  Each vector is (forward, right), and diagonals
# have unit length.  Slot zero is None, so it has no heading/risk vector.
TURN_DIRECTION_ORDER = ("none", "forward", "left", "back", "right",
                        "forward_left", "back_left", "back_right", "forward_right")
TURN_DIRECTION_VECTORS = (
    (0., 0.), (1., 0.), (0., -1.), (-1., 0.), (0., 1.),
    (2 ** -.5, -2 ** -.5), (-2 ** -.5, -2 ** -.5),
    (-2 ** -.5, 2 ** -.5), (2 ** -.5, 2 ** -.5),
)
_TURN_SPEED_FEATURE_INDICES = (4, *(5 + 8 * index + 7 for index in range(9)))


def _turn_feature_table(selection):
    """Build the finite binary-control portion of turn features on CPU once."""
    vectors = np.asarray(selection["direction_vectors"], dtype=np.float32)
    table = np.zeros((256, len(selection["derived_names"])), dtype=np.float32)
    threshold = -(2 ** -.5) + 1e-6
    for code in range(len(table)):
        present, held_observed, held_w, held_a, held_s, held_d, held_space, velocity = (
            float((code >> bit) & 1) for bit in range(8))
        observed = present * held_observed
        forward, right = held_w - held_s, held_d - held_a
        norm = float(np.hypot(forward, right))
        direction_present = float(norm > .5) * observed
        unit = np.asarray((forward / max(norm, 1.), right / max(norm, 1.)), dtype=np.float32)
        candidate_present = (np.square(vectors).sum(axis=1) > 0).astype(np.float32)
        gate = direction_present * candidate_present
        cosine = (vectors @ unit) * gate
        sine = (unit[0] * vectors[:, 1] - unit[1] * vectors[:, 0]) * gate
        angle = np.arccos(np.clip(cosine, -1., 1.)) / np.pi * gate
        large = (cosine <= threshold).astype(np.float32) * gate
        sprint = float(held_space > .5) * observed
        state = (observed, direction_present, sprint, float(velocity > .5), float(velocity > .5))
        candidates = np.stack((candidate_present, cosine, sine, np.abs(sine), angle, large,
                               large * sprint, large * sprint * float(velocity > .5)), axis=-1)
        table[code] = np.concatenate((np.asarray(state, dtype=np.float32), candidates.reshape(-1)))
    return table


def turn_feature_selection(observation_schema, observation_dimension):
    """Locate only the current, observed control state for input-heading features.

    The policy scores each *currently available* direction against actual held
    WASD.  Candidate headings are policy-side alternatives, not a future
    sampled action or an opponent-script signal.  These are input-heading
    deltas only: 7926 exposes speed magnitude, not the character's velocity
    vector or a persistent world/camera heading, so they must not be labelled
    actual turn angles or a stumble prediction.  The returned features are
    advisory inputs to a learned zero-initialized residual; they do not alter
    masks, commands, or the executor's scheduling.
    """
    base, total, _ = _schema_layout(observation_schema)
    if total != observation_dimension:
        raise ValueError("turn schema and actual observation dimension differ")
    names = base["short_names"]
    count, width = base["short_shape"]
    if count < 1:
        raise ValueError("turn features require a current short-history row")
    selected = ("sample_present", "held_keys_observed", "held_w", "held_a", "held_s", "held_d",
                "held_space", "velocity_valid", "self_speed_over_15")
    missing = [name for name in selected if name not in names]
    if missing:
        raise ValueError("turn features require observed current controls: " + str(missing))
    offset = (count - 1) * width
    derived_names = ["current_held_direction_observed", "current_held_direction_present",
                     "sprint_input_held", "velocity_observed", "self_speed_fraction"]
    for direction in TURN_DIRECTION_ORDER:
        derived_names.extend((f"candidate_{direction}_direction_present",
                              f"candidate_{direction}_input_heading_cos", f"candidate_{direction}_input_heading_sin",
                              f"candidate_{direction}_input_heading_abs_sin", f"candidate_{direction}_input_heading_angle_over_pi",
                              f"candidate_{direction}_input_heading_at_or_over_135deg",
                              f"candidate_{direction}_sprint_input_heading_at_or_over_135deg",
                              f"candidate_{direction}_sprint_input_heading_speed_weighted"))
    return {"names": list(selected), "indices": [offset + names.index(name) for name in selected],
            "derived_names": derived_names, "direction_order": list(TURN_DIRECTION_ORDER),
            "direction_vectors": [list(vector) for vector in TURN_DIRECTION_VECTORS],
            "source": {"actual_held_wasd_only": True, "current_short_history_row_only": True,
                       "candidate_is_not_a_future_sample": True, "opponent_schedule_used": False,
                       "hard_mask_or_forced_path": False,
                       "input_heading_delta_is_not_character_turn_angle": True,
                       "sprint_input_is_not_a_claim_of_verified_running_animation": True}}


class DefenseSemanticExtractor(nn.Module):
    """Preserve native branch parameter paths and every actor/critic entry point."""

    def __init__(self, original, selection, hidden_size=32):
        super().__init__()
        self.policy_net, self.value_net = original.policy_net, original.value_net
        self.latent_dim_pi, self.latent_dim_vf = original.latent_dim_pi, original.latent_dim_vf
        parameter = next(self.policy_net.parameters())
        self.register_buffer("semantic_indices", torch.tensor(selection["indices"], dtype=torch.long, device=parameter.device))
        self.register_buffer("semantic_scales", torch.tensor(selection["scales"], dtype=parameter.dtype, device=parameter.device))
        self.register_buffer("semantic_constants", torch.tensor(selection["constants"], dtype=parameter.dtype, device=parameter.device))
        dimension = len(selection["indices"]) + len(selection["constants"])
        def branch(output_dim):
            return nn.Sequential(nn.Linear(dimension, hidden_size, device=parameter.device, dtype=parameter.dtype),
                                 nn.Tanh(), nn.Linear(hidden_size, output_dim, device=parameter.device, dtype=parameter.dtype))
        self.semantic_policy = branch(self.latent_dim_pi)
        self.semantic_value = branch(self.latent_dim_vf)
        self.zero_residual_outputs()
        self.train(original.training)

    def zero_residual_outputs(self):
        for branch in (self.semantic_policy, self.semantic_value):
            nn.init.zeros_(branch[-1].weight)
            nn.init.zeros_(branch[-1].bias)

    def semantic_features(self, features):
        current = features.index_select(-1, self.semantic_indices) * self.semantic_scales
        constants = self.semantic_constants.expand(*features.shape[:-1], -1)
        return torch.cat((current, constants), dim=-1)

    def forward(self, features):
        semantic = self.semantic_features(features)
        return (self.policy_net(features) + self.semantic_policy(semantic),
                self.value_net(features) + self.semantic_value(semantic))

    def forward_actor(self, features):
        return self.policy_net(features) + self.semantic_policy(self.semantic_features(features))

    def forward_critic(self, features):
        return self.value_net(features) + self.semantic_value(self.semantic_features(features))


class DefenseSemanticTurnExtractor(DefenseSemanticExtractor):
    """Add a separate, initially inert held-input-heading residual.

    This inherits the existing semantic parameter paths verbatim.  The new
    branch is separate so an existing semantic checkpoint keeps every learned
    tensor and Adam moment, while the first forward pass remains bit-identical.
    """

    def __init__(self, original, selection, hidden_size=16):
        # Do not call DefenseSemanticExtractor.__init__: `original` already
        # owns trained semantic modules, which must remain the same objects.
        nn.Module.__init__(self)
        self.policy_net, self.value_net = original.policy_net, original.value_net
        self.latent_dim_pi, self.latent_dim_vf = original.latent_dim_pi, original.latent_dim_vf
        for name in ("semantic_indices", "semantic_scales", "semantic_constants"):
            self.register_buffer(name, getattr(original, name))
        self.semantic_policy, self.semantic_value = original.semantic_policy, original.semantic_value
        parameter = next(self.policy_net.parameters())
        self.register_buffer("turn_indices", torch.tensor(selection["indices"], dtype=torch.long,
                                                            device=parameter.device))
        self.register_buffer("turn_candidate_vectors", torch.tensor(selection["direction_vectors"],
                                                                       dtype=parameter.dtype, device=parameter.device))
        self.register_buffer("turn_bit_weights", torch.tensor((1, 2, 4, 8, 16, 32, 64, 128),
                                                                dtype=parameter.dtype, device=parameter.device),
                             persistent=False)
        self.register_buffer("turn_feature_table", torch.tensor(_turn_feature_table(selection),
                                                                 dtype=parameter.dtype, device=parameter.device),
                             persistent=False)
        self.register_buffer("turn_speed_feature_indices", torch.tensor(_TURN_SPEED_FEATURE_INDICES,
                                                                          dtype=torch.long, device=parameter.device),
                             persistent=False)
        # current observed/present/sprint/velocity/speed plus eight values for
        # each of the nine public direction slots (including inert None).
        dimension = len(selection["derived_names"])
        def branch(output_dim):
            return nn.Sequential(nn.Linear(dimension, hidden_size, device=parameter.device, dtype=parameter.dtype),
                                 nn.Tanh(), nn.Linear(hidden_size, output_dim, device=parameter.device,
                                                      dtype=parameter.dtype))
        self.turn_policy = branch(self.latent_dim_pi)
        self.turn_value = branch(self.latent_dim_vf)
        self.zero_turn_residual_outputs()
        self.train(original.training)

    def zero_turn_residual_outputs(self):
        for branch in (self.turn_policy, self.turn_value):
            nn.init.zeros_(branch[-1].weight)
            nn.init.zeros_(branch[-1].bias)

    def zero_residual_outputs(self):
        # Used only by the policy constructor before state_dict loading.  The
        # explicit in-memory migration calls zero_turn_residual_outputs alone.
        super().zero_residual_outputs()
        self.zero_turn_residual_outputs()

    def _turn_features_reference(self, features):
        """Original algebra retained solely for CPU equivalence tests.

        Production uses the finite table in turn_features.  No history, future
        sampled action, animation-ID threshold, enemy schedule, or control
        command enters either calculation.  The speed term is a magnitude and
        is deliberately not used to infer character heading.
        """
        (present, held_observed, held_w, held_a, held_s, held_d, held_space,
         velocity_observed, speed) = features.index_select(-1, self.turn_indices).unbind(dim=-1)
        observed = (present > .5).to(features.dtype) * (held_observed > .5).to(features.dtype)
        forward, right = held_w - held_s, held_d - held_a
        norm = torch.sqrt(forward.square() + right.square())
        direction_present = (norm > .5).to(features.dtype) * observed
        denominator = norm.clamp_min(1.)
        unit = torch.stack((forward / denominator, right / denominator), dim=-1)
        candidates = self.turn_candidate_vectors
        candidate_present = (candidates.square().sum(dim=-1) > 0).to(features.dtype)
        gate = direction_present.unsqueeze(-1) * candidate_present
        cosine = torch.matmul(unit, candidates.transpose(0, 1)) * gate
        sine = (unit[..., :1] * candidates[:, 1] - unit[..., 1:] * candidates[:, 0]) * gate
        abs_sine = sine.abs()
        angle = torch.acos(cosine.clamp(-1., 1.)) / torch.pi * gate
        # A discrete input-heading indicator, deliberately not a game-motion
        # or stumble label.  Equality includes diagonal 135-degree entries.
        at_or_over_135 = (cosine <= -(2 ** -.5) + 1e-6).to(features.dtype) * gate
        sprint = (held_space > .5).to(features.dtype) * observed
        speed = speed.clamp_min(0.) * (velocity_observed > .5).to(features.dtype)
        sprint_large = at_or_over_135 * sprint.unsqueeze(-1)
        sprint_large_speed = sprint_large * speed.unsqueeze(-1)
        state = torch.stack((observed, direction_present, sprint,
                             (velocity_observed > .5).to(features.dtype), speed), dim=-1)
        candidate = torch.stack((candidate_present.expand_as(cosine), cosine, sine, abs_sine, angle,
                                 at_or_over_135, sprint_large, sprint_large_speed), dim=-1)
        return torch.cat((state, candidate.flatten(start_dim=-2)), dim=-1)

    def turn_features(self, features):
        """Fast current-control lookup plus continuous speed scaling.

        `present, held_observed, W, A, S, D, Space, velocity_valid` have only
        256 states.  The table fixes their 67 non-speed values and their ten
        speed coefficients; runtime applies the observed speed magnitude to
        those coefficients.  This avoids per-step candidate matmul/acos work.
        """
        current = features.index_select(-1, self.turn_indices)
        binary = torch.stack((current[..., 0], current[..., 1], current[..., 2], current[..., 3],
                              current[..., 4], current[..., 5], current[..., 6], current[..., 7]), dim=-1)
        # CUDA does not implement Long matrix-vector products.  A float32
        # binary dot is exact for this 0..255 lookup index, then becomes Long.
        code = (binary > .5).to(current.dtype).matmul(self.turn_bit_weights).to(torch.long)
        flat = code.reshape(-1)
        result = self.turn_feature_table.index_select(0, flat).reshape(*code.shape, -1)
        speed = current[..., 8].clamp_min(0.).unsqueeze(-1)
        scaled = result.index_select(-1, self.turn_speed_feature_indices) * speed
        return result.index_copy(-1, self.turn_speed_feature_indices, scaled)

    def forward(self, features):
        semantic, turn = self.semantic_features(features), self.turn_features(features)
        return (self.policy_net(features) + self.semantic_policy(semantic) + self.turn_policy(turn),
                self.value_net(features) + self.semantic_value(semantic) + self.turn_value(turn))

    def forward_actor(self, features):
        return (self.policy_net(features) + self.semantic_policy(self.semantic_features(features))
                + self.turn_policy(self.turn_features(features)))

    def forward_critic(self, features):
        return (self.value_net(features) + self.semantic_value(self.semantic_features(features))
                + self.turn_value(self.turn_features(features)))


class DefenseSemanticMaskablePolicy(FirstLayerNormMaskablePolicy):
    def __init__(self, *args, defense_semantic_schema, defense_semantic_hidden_size=32, **kwargs):
        self.defense_semantic_schema = deepcopy(defense_semantic_schema)
        self.defense_semantic_hidden_size = defense_semantic_hidden_size
        if type(defense_semantic_hidden_size) is not int or not 4 <= defense_semantic_hidden_size <= 128:
            raise ValueError("semantic hidden size must be an integer from 4 to 128")
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self):
        super()._build_mlp_extractor()
        selection = semantic_selection(self.defense_semantic_schema, self.features_dim)
        self.mlp_extractor = DefenseSemanticExtractor(self.mlp_extractor, selection, self.defense_semantic_hidden_size)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        # Native orthogonal initialization recursively visits new Linear layers;
        # re-zero only residual outputs after that initialization, before load.
        self.mlp_extractor.zero_residual_outputs()

    def _get_constructor_parameters(self):
        return {**super()._get_constructor_parameters(),
                "defense_semantic_schema": deepcopy(self.defense_semantic_schema),
                "defense_semantic_hidden_size": self.defense_semantic_hidden_size}


class DefenseSemanticTurnMaskablePolicy(DefenseSemanticMaskablePolicy):
    """Save/load constructor for the opt-in input-heading residual."""

    def __init__(self, *args, defense_turn_schema, defense_turn_hidden_size=16, **kwargs):
        self.defense_turn_schema = deepcopy(defense_turn_schema)
        self.defense_turn_hidden_size = defense_turn_hidden_size
        if type(defense_turn_hidden_size) is not int or not 4 <= defense_turn_hidden_size <= 128:
            raise ValueError("turn residual hidden size must be an integer from 4 to 128")
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self):
        super()._build_mlp_extractor()
        selection = turn_feature_selection(self.defense_turn_schema, self.features_dim)
        self.mlp_extractor = DefenseSemanticTurnExtractor(self.mlp_extractor, selection,
                                                          self.defense_turn_hidden_size)

    def _get_constructor_parameters(self):
        return {**super()._get_constructor_parameters(),
                "defense_turn_schema": deepcopy(self.defense_turn_schema),
                "defense_turn_hidden_size": self.defense_turn_hidden_size}


def migrate_defense_semantic_policy(model, *, observation_schema, hidden_size=32):
    """Explicit isolated candidate migration, after any observation append.

    A detached model or a closed BoundaryVecEnv is accepted. Existing learned
    tensors/Adam moments/RNG/counters survive; old rollout data are discarded.
    This function never initializes a game backend, resets an env, or trains.
    """
    rng = capture_rng_state()
    try:
        return _migrate(model, observation_schema, hidden_size)
    finally:
        restore_rng_state(rng)


def _migrate(model, observation_schema, hidden_size):
    if not isinstance(model, MaskablePPO) or type(model.policy) is not FirstLayerNormMaskablePolicy:
        raise ValueError("requires the existing first-LayerNorm policy, exactly once")
    env = model.get_env()
    if env is not None and (getattr(env, "waiting_for_begin", False) is not True or getattr(env, "updating", True)):
        raise ValueError("semantic migration requires a detached model or closed boundary environment")
    if any(getattr(model, key, False) for key in ("_optimizer_tainted", "_architecture_migration_failed",
                                                 "_observation_migration_failed", "_batch_ready")):
        raise ValueError("cannot migrate tainted parameters or a pending update")
    if type(hidden_size) is not int or not 4 <= hidden_size <= 128:
        raise ValueError("semantic hidden size must be an integer from 4 to 128")
    policy = model.policy
    if (len(model.observation_space.shape) != 1 or model.observation_space.dtype != np.float32
            or not np.array_equal(getattr(model.action_space, "nvec", None), [9, 3, 4])
            or type(policy.optimizer) is not torch.optim.Adam or len(policy.optimizer.param_groups) != 1
            or type(model.rollout_buffer) is not MaskableRolloutBuffer or model.get_vec_normalize_env() is not None):
        raise ValueError("requires fixed float32 observations, [9,3,4], native Adam and masked rollout buffer")
    if any(type(extractor) is not FlattenExtractor for extractor in
           (policy.features_extractor, policy.pi_features_extractor, policy.vf_features_extractor)):
        raise ValueError("requires the preserved native FlattenExtractor")
    selection = semantic_selection(observation_schema, model.observation_space.shape[0])
    old = dict(policy.named_parameters())
    if policy.optimizer.param_groups[0]["params"] != list(policy.parameters()):
        raise ValueError("optimizer membership/order must match native policy parameters")
    before_parameters, before_optimizer = parameter_hashes(model), optimizer_state_hashes(model)
    counters = {key: getattr(model, key) for key in ("num_timesteps", "_n_updates", "_episode_num")}
    old_variant = getattr(model, "policy_variant", "first_hidden_layernorm_tanh_v1")
    discarded = {"pos": model.rollout_buffer.pos, "full": model.rollout_buffer.full,
                 "last_observation_present": model._last_obs is not None}
    replacement = DefenseSemanticExtractor(policy.mlp_extractor, selection, hidden_size)
    new_buffer = MaskableRolloutBuffer(model.n_steps, model.observation_space, model.action_space,
                                     model.device, gamma=model.gamma, gae_lambda=model.gae_lambda,
                                     n_envs=model.n_envs, **model.rollout_buffer_kwargs)
    try:
        policy.mlp_extractor = replacement
        policy.defense_semantic_schema = deepcopy(observation_schema)
        policy.defense_semantic_hidden_size = hidden_size
        policy.__class__ = DefenseSemanticMaskablePolicy
        model.policy_class = DefenseSemanticMaskablePolicy
        model.policy_kwargs = {**model.policy_kwargs, "defense_semantic_schema": deepcopy(observation_schema),
                               "defense_semantic_hidden_size": hidden_size}
        policy.optimizer.param_groups[0]["params"] = list(policy.parameters())
        model.rollout_buffer = new_buffer
        model._last_obs = model._last_original_obs = None
        model._last_episode_starts = np.ones(model.n_envs, dtype=bool)
        if hasattr(model, "_batch_ready"):
            model._batch_ready = False
        now = dict(policy.named_parameters())
        if any(now[name] is not parameter for name, parameter in old.items()):
            raise RuntimeError("an existing Parameter object changed")
        if any(parameter_hashes(model)[name] != digest for name, digest in before_parameters.items()):
            raise RuntimeError("an existing learned tensor changed")
        if optimizer_state_hashes(model)["state"] != before_optimizer["state"]:
            raise RuntimeError("existing Adam state changed")
        new_names = sorted(set(now) - set(old))
        if any(now[name] in policy.optimizer.state for name in new_names):
            raise RuntimeError("new residual parameters inherited unrelated Adam state")
        if counters != {key: getattr(model, key) for key in counters}:
            raise RuntimeError("training counters changed")
        manifest = {"schema": VARIANT, "migration_id": uuid.uuid4().hex,
                    "source_policy_variant": old_variant, "hidden_size": hidden_size,
                    "observation_schema_sha256": hashlib.sha256(json.dumps(observation_schema, sort_keys=True).encode()).hexdigest(),
                    "feature_selection": selection, "new_parameter_names": new_names,
                    "new_parameter_count": sum(now[name].numel() for name in new_names),
                    "existing_parameters_and_adam_preserved": True, "new_adam_state": "empty",
                    "initial_forward_function_preserved": True, "residual_last_layer_initialization": "zero",
                    "rng_preserved": True, "counters": counters, "discarded_rollout": discarded,
                    "restart_requires_new_episode": True, "training_performed": False}
        model.defense_semantic_migration_manifest = deepcopy(manifest)
        model.policy_variant = old_variant + "+" + VARIANT
        return manifest
    except BaseException:
        model._architecture_migration_failed = True
        if hasattr(model, "_optimizer_tainted"):
            model._optimizer_tainted = True
        raise


def migrate_defense_turn_policy(model, *, observation_schema, hidden_size=16):
    """Append an inert held-input-heading residual to an existing semantic PPO.

    This is a checkpoint-only architecture migration.  It rebuilds the empty
    rollout buffer and requires a fresh episode, but never reads a game state,
    sends input, starts a device, or optimizes.  Existing policy parameters and
    their Adam state remain the same objects; only turn residual parameters are
    new and begin with no Adam state.
    """
    rng = capture_rng_state()
    try:
        return _migrate_turn(model, observation_schema, hidden_size)
    finally:
        restore_rng_state(rng)


def _migrate_turn(model, observation_schema, hidden_size):
    if not isinstance(model, MaskablePPO) or type(model.policy) is not DefenseSemanticMaskablePolicy:
        raise ValueError("requires an existing defense semantic policy, exactly once")
    env = model.get_env()
    if env is not None and (getattr(env, "waiting_for_begin", False) is not True or getattr(env, "updating", True)):
        raise ValueError("turn migration requires a detached model or closed boundary environment")
    if any(getattr(model, key, False) for key in ("_optimizer_tainted", "_architecture_migration_failed",
                                                  "_observation_migration_failed", "_batch_ready")):
        raise ValueError("cannot migrate tainted parameters or a pending update")
    if type(hidden_size) is not int or not 4 <= hidden_size <= 128:
        raise ValueError("turn residual hidden size must be an integer from 4 to 128")
    policy = model.policy
    if policy.defense_semantic_schema != observation_schema:
        raise ValueError("turn migration schema must exactly equal the saved semantic policy schema")
    if (type(policy.mlp_extractor) is not DefenseSemanticExtractor
            or len(model.observation_space.shape) != 1 or model.observation_space.dtype != np.float32
            or not np.array_equal(getattr(model.action_space, "nvec", None), [9, 3, 4])
            or type(policy.optimizer) is not torch.optim.Adam or len(policy.optimizer.param_groups) != 1
            or type(model.rollout_buffer) is not MaskableRolloutBuffer or model.get_vec_normalize_env() is not None):
        raise ValueError("requires the preserved semantic extractor, float32 [9,3,4], native Adam and masked buffer")
    if any(type(extractor) is not FlattenExtractor for extractor in
           (policy.features_extractor, policy.pi_features_extractor, policy.vf_features_extractor)):
        raise ValueError("requires the preserved native FlattenExtractor")
    selection = turn_feature_selection(observation_schema, model.observation_space.shape[0])
    old = dict(policy.named_parameters())
    if policy.optimizer.param_groups[0]["params"] != list(policy.parameters()):
        raise ValueError("optimizer membership/order must match semantic policy parameters")
    before_parameters, before_optimizer = parameter_hashes(model), optimizer_state_hashes(model)
    counters = {key: getattr(model, key) for key in ("num_timesteps", "_n_updates", "_episode_num")}
    old_variant = getattr(model, "policy_variant", "first_hidden_layernorm_tanh_v1+" + VARIANT)
    discarded = {"pos": model.rollout_buffer.pos, "full": model.rollout_buffer.full,
                 "last_observation_present": model._last_obs is not None}
    replacement = DefenseSemanticTurnExtractor(policy.mlp_extractor, selection, hidden_size)
    new_buffer = MaskableRolloutBuffer(model.n_steps, model.observation_space, model.action_space,
                                       model.device, gamma=model.gamma, gae_lambda=model.gae_lambda,
                                       n_envs=model.n_envs, **model.rollout_buffer_kwargs)
    try:
        policy.mlp_extractor = replacement
        policy.defense_turn_schema = deepcopy(observation_schema)
        policy.defense_turn_hidden_size = hidden_size
        policy.__class__ = DefenseSemanticTurnMaskablePolicy
        model.policy_class = DefenseSemanticTurnMaskablePolicy
        model.policy_kwargs = {**model.policy_kwargs, "defense_turn_schema": deepcopy(observation_schema),
                               "defense_turn_hidden_size": hidden_size}
        policy.optimizer.param_groups[0]["params"] = list(policy.parameters())
        model.rollout_buffer = new_buffer
        model._last_obs = model._last_original_obs = None
        model._last_episode_starts = np.ones(model.n_envs, dtype=bool)
        if hasattr(model, "_batch_ready"):
            model._batch_ready = False
        now = dict(policy.named_parameters())
        if any(now[name] is not parameter for name, parameter in old.items()):
            raise RuntimeError("an existing semantic Parameter object changed")
        if any(parameter_hashes(model)[name] != digest for name, digest in before_parameters.items()):
            raise RuntimeError("an existing learned tensor changed")
        if optimizer_state_hashes(model)["state"] != before_optimizer["state"]:
            raise RuntimeError("existing Adam state changed")
        new_names = sorted(set(now) - set(old))
        if any(now[name] in policy.optimizer.state for name in new_names):
            raise RuntimeError("new turn residual parameters inherited unrelated Adam state")
        if counters != {key: getattr(model, key) for key in counters}:
            raise RuntimeError("training counters changed")
        manifest = {"schema": TURN_VARIANT, "migration_id": uuid.uuid4().hex,
                    "source_policy_variant": old_variant, "hidden_size": hidden_size,
                    "observation_schema_sha256": hashlib.sha256(json.dumps(observation_schema, sort_keys=True).encode()).hexdigest(),
                    "feature_selection": selection, "new_parameter_names": new_names,
                    "new_parameter_count": sum(now[name].numel() for name in new_names),
                    "existing_parameters_and_adam_preserved": True, "new_adam_state": "empty",
                    "initial_forward_function_preserved": True, "residual_last_layer_initialization": "zero",
                    "input_heading_not_actual_turn_or_stumble_prediction": True,
                    "rng_preserved": True, "counters": counters, "discarded_rollout": discarded,
                    "restart_requires_new_episode": True, "training_performed": False}
        model.defense_turn_migration_manifest = deepcopy(manifest)
        model.policy_variant = old_variant + "+" + TURN_VARIANT
        return manifest
    except BaseException:
        model._architecture_migration_failed = True
        if hasattr(model, "_optimizer_tainted"):
            model._optimizer_tainted = True
        raise
