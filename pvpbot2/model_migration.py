"""Explicit append-only migration for the original-life tail observation.

No training, device startup, environment reset or file writes occur here. Load
an independent trusted checkpoint with env=None, then call this opt-in API.
Only native MaskablePPO MlpPolicy/FlattenExtractor/Adam is supported. The old
observation schema is nested unchanged so history layouts cannot silently move.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from numbers import Number
import uuid

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from stable_baselines3.common.torch_layers import FlattenExtractor
from stable_baselines3.common.vec_env import VecEnv, unwrap_vec_normalize

from .checkpoint import capture_rng_state, restore_rng_state


APPENDED_NAMES = ("self_original_dead", "enemy_original_dead", "death_draining", "drain_age_s_over_20")
APPEND_SCHEMA = "pvpbot2_observation_v3_original_life_tail"


def _canonical(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def _json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _tensor_hash(tensor):
    value = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256(str(value.dtype).encode() + str(tuple(value.shape)).encode())
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def parameter_hashes(model):
    """Stable values/shape hashes for evidence; does not sample or optimize."""
    return {name: _tensor_hash(value) for name, value in model.policy.state_dict().items()}


def optimizer_state_hashes(model):
    """Adam states keyed by policy parameter name, rather than transient ids."""
    names = {parameter: name for name, parameter in model.policy.named_parameters()}
    state = {}
    for parameter, values in model.policy.optimizer.state.items():
        if parameter not in names:
            raise ValueError("optimizer contains a parameter outside this policy")
        state[names[parameter]] = {
            key: {"shape": list(value.shape), "dtype": str(value.dtype), "sha256": _tensor_hash(value)}
            if isinstance(value, torch.Tensor) else _canonical(value)
            for key, value in values.items()}
    groups = [{**{key: value for key, value in group.items() if key != "params"},
               "params": [names[parameter] for parameter in group["params"]]}
              for group in model.policy.optimizer.param_groups]
    return {"state": state, "groups": _canonical(groups)}


def make_appended_normalization(old_normalization, *, old_dimension=7918):
    """Return the one accepted normalization extension; stage may change later.

    The last feature is elapsed seconds since first observed original-life
    death divided by 20, clipped into [0, 1]. At a fresh living episode baseline
    all four features are zero. This helper supplies schema, not game values.
    """
    old = _canonical(old_normalization)
    if (old.get("kind") != "fixed_observable_scaling" or old.get("action_dimensions") != [9, 3, 4]
            or not isinstance(old.get("schema"), dict)):
        raise ValueError("fixed observable normalization and action dimensions [9,3,4] required")
    if old["schema"].get("schema") == APPEND_SCHEMA:
        raise ValueError("original-life tail observations are already appended")
    if type(old_dimension) is not int or old_dimension <= 0:
        raise ValueError("positive integer prefix dimension required")
    prefix = old["schema"]
    shapes = ([prefix["flat_shape"]] if "flat_shape" in prefix else
              [prefix.get(key) for key in ("short_shape", "long_shape", "candidate_shape")])
    if (any(not isinstance(shape, list) or not shape or any(type(size) is not int or size <= 0 for size in shape)
            for shape in shapes) or sum(int(np.prod(shape)) for shape in shapes) != old_dimension):
        raise ValueError("prefix schema dimensions do not match the old observation space")
    schema = {
        "schema": APPEND_SCHEMA,
        "prefix_schema": old["schema"],
        "prefix_dimension": old_dimension,
        "appended_names": list(APPENDED_NAMES),
        "appended_scaling": {"boolean_encoding": [0, 1], "drain_age_divisor_s": 20.0,
                             "clip": [0.0, 1.0], "fresh_episode_values": [0.0, 0.0, 0.0, 0.0]},
        "flat_shape": [old_dimension + 4],
    }
    schema["sha256"] = _json_hash(schema)
    return {**old, "schema": schema}


def _normalization_contract(old, new, dimension):
    from .defense_cadence import SCHEMA as DEFENSE_SCHEMA
    from .light_wait_choice import SCHEMA as LIGHT_WAIT_SCHEMA
    if new.get("schema", {}).get("schema") == DEFENSE_SCHEMA:
        expected = make_defense_normalization(old, old_dimension=dimension)
    elif new.get("schema", {}).get("schema") == LIGHT_WAIT_SCHEMA:
        expected = make_light_wait_normalization(old, old_dimension=dimension)
    else:
        expected = make_appended_normalization(old, old_dimension=dimension)
    observed = _canonical(new)
    # Stage changes masks/scenarios; it must not change the old feature scales.
    expected.pop("stage", None)
    observed.pop("stage", None)
    if observed != expected:
        raise ValueError("new normalization must preserve the entire old prefix and append exactly four declared features")


def make_defense_normalization(old, *, old_dimension):
    """The second explicit four-column append; preserve the full old schema."""
    from .defense_cadence import NAMES, SCHEMA
    old = _canonical(old)
    if old.get("schema", {}).get("flat_shape") != [old_dimension]:
        raise ValueError("defense cadence requires an already-flat versioned prefix")
    schema = dict(schema=SCHEMA, prefix_schema=old["schema"], prefix_dimension=old_dimension,
                  appended_names=list(NAMES), flat_shape=[old_dimension+4],
                  appended_scaling=dict(clip=[0., 1.], clock="policy_source_observation",
                      remaining="seconds_until_decision / configured_period_seconds",
                      availability="clock_due_and_movement_control_available"))
    schema["sha256"] = _json_hash(schema)
    return {**old, "schema": schema}


def make_light_wait_normalization(old, *, old_dimension):
    """Append the declared current-control Light-wait choice features.

    The producer supplies only present-state scheduler values.  This helper is
    intentionally schema-only: it neither starts the scheduler nor assigns an
    action.  The nested prefix keeps every existing normalization scale and
    named layout intact.
    """
    from .light_wait_choice import NAMES, SCHEMA
    old = _canonical(old)
    if old.get("schema", {}).get("flat_shape") != [old_dimension]:
        raise ValueError("Light-wait choice requires an already-flat versioned prefix")
    if old["schema"].get("schema") == SCHEMA:
        raise ValueError("Light-wait choice observations are already appended")
    schema = dict(
        schema=SCHEMA,
        prefix_schema=old["schema"],
        prefix_dimension=old_dimension,
        appended_names=list(NAMES),
        flat_shape=[old_dimension + 4],
        appended_scaling=dict(
            clip=[0., 1.],
            clock="policy_source_observation",
            remaining="seconds_until_wait_deadline / configured_duration_s",
            active="deadline_present_and_not_due",
            choice_available="control_available_and_not_active_and_not_light_pending",
            configured_duration="duration_s / 2.",
        ),
    )
    schema["sha256"] = _json_hash(schema)
    return {**old, "schema": schema}


def _padded_linear_plan(name, sequential, *, old_input_dimension, optimizer, insert_at=None):
    """Build, but do not install, one zero-column Linear replacement."""
    if (not isinstance(sequential, nn.Sequential) or len(sequential) == 0
            or type(sequential[0]) is not nn.Linear or sequential[0].in_features != old_input_dimension):
        raise ValueError(f"{name} must begin with an ordinary Linear at the old input width")
    old_layer = sequential[0]
    if old_layer.weight.dtype != torch.float32:
        raise ValueError("only float32 native MLP weights are supported")
    if insert_at is None:
        insert_at = old_input_dimension
    if type(insert_at) is not int or not 0 <= insert_at <= old_input_dimension:
        raise ValueError("new columns need a valid insertion position")
    new_layer = nn.Linear(old_input_dimension + 4, old_layer.out_features,
                          bias=old_layer.bias is not None, device=old_layer.weight.device,
                          dtype=old_layer.weight.dtype)
    with torch.no_grad():
        new_layer.weight.zero_()
        new_layer.weight[:, :insert_at].copy_(old_layer.weight[:, :insert_at])
        new_layer.weight[:, insert_at + 4:].copy_(old_layer.weight[:, insert_at:])
    new_layer.weight.requires_grad_(old_layer.weight.requires_grad)
    # Bias is an unchanged Parameter, including any training-scope freeze.
    new_layer.bias = old_layer.bias
    new_layer.train(old_layer.training)
    if old_layer.weight.grad is not None:
        new_layer.weight.grad = torch.zeros_like(new_layer.weight)
        new_layer.weight.grad[:, :insert_at].copy_(old_layer.weight.grad[:, :insert_at])
        new_layer.weight.grad[:, insert_at + 4:].copy_(old_layer.weight.grad[:, insert_at:])
    states = {}
    for key, value in optimizer.state.get(old_layer.weight, {}).items():
        if (key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq") and isinstance(value, torch.Tensor)
                and value.shape == old_layer.weight.shape):
            padded = value.new_zeros(new_layer.weight.shape)
            padded[:, :insert_at].copy_(value[:, :insert_at])
            padded[:, insert_at + 4:].copy_(value[:, insert_at:])
            states[key] = padded
        elif key == "step" and ((isinstance(value, torch.Tensor) and value.numel() == 1)
                              or isinstance(value, Number)):
            states[key] = value
        else:
            raise ValueError(f"unsupported Adam first-layer state: {key}")
    return (name, sequential, old_layer, new_layer, states, old_input_dimension, insert_at)


def _semantic_schema_sync_plan(model, policy, *, old_schema, new_schema, old_dimension, optimizer):
    """Plan the residual-schema update required by an append-only observation.

    Semantic selection deliberately includes named appended current-control
    values.  Therefore a full-schema update needs four zero columns in its
    existing residual first layers as well as the native actor/value inputs.
    Turn selection is intentionally based only on the structured prefix, so
    its buffers and learned tensors stay byte-identical.
    """
    from .defense_semantic_policy import (
        DefenseSemanticMaskablePolicy,
        DefenseSemanticTurnMaskablePolicy,
        semantic_selection,
        turn_feature_selection,
    )
    if type(policy) not in (DefenseSemanticMaskablePolicy, DefenseSemanticTurnMaskablePolicy):
        return [], None
    if (getattr(policy, "defense_semantic_schema", None) != old_schema
            or model.policy_kwargs.get("defense_semantic_schema") != old_schema):
        raise ValueError("saved semantic policy schema must exactly match the old normalization")
    if type(policy) is DefenseSemanticTurnMaskablePolicy:
        if (getattr(policy, "defense_turn_schema", None) != old_schema
                or model.policy_kwargs.get("defense_turn_schema") != old_schema):
            raise ValueError("saved turn policy schema must exactly match the old normalization")
    old_selection = semantic_selection(old_schema, old_dimension)
    new_selection = semantic_selection(new_schema, old_dimension + 4)
    old_indices, new_indices = old_selection["indices"], new_selection["indices"]
    old_scales, new_scales = old_selection["scales"], new_selection["scales"]
    if (new_indices[:len(old_indices)] != old_indices or new_scales[:len(old_scales)] != old_scales
            or new_indices[len(old_indices):] != list(range(old_dimension, old_dimension + 4))
            or new_scales[len(old_scales):] != [1.] * 4):
        raise ValueError("semantic append must preserve old selection and add exactly the new four columns")
    extractor = policy.mlp_extractor
    if (not torch.equal(extractor.semantic_indices.detach().cpu(), torch.tensor(old_indices))
            or not torch.equal(extractor.semantic_scales.detach().cpu(), torch.tensor(old_scales,
                                                                                       dtype=extractor.semantic_scales.dtype))):
        raise ValueError("saved semantic selection buffers do not match its saved schema")
    old_input_dimension = len(old_indices) + len(old_selection["constants"])
    if extractor.semantic_policy[0].in_features != old_input_dimension or extractor.semantic_value[0].in_features != old_input_dimension:
        raise ValueError("semantic residual first layers do not match their saved schema")
    plans = [
        _padded_linear_plan("mlp_extractor.semantic_policy.0.weight", extractor.semantic_policy,
                            old_input_dimension=old_input_dimension, optimizer=optimizer,
                            insert_at=len(old_indices)),
        _padded_linear_plan("mlp_extractor.semantic_value.0.weight", extractor.semantic_value,
                            old_input_dimension=old_input_dimension, optimizer=optimizer,
                            insert_at=len(old_indices)),
    ]
    if type(policy) is DefenseSemanticTurnMaskablePolicy:
        if turn_feature_selection(old_schema, old_dimension) != turn_feature_selection(new_schema, old_dimension + 4):
            raise ValueError("turn selection must remain prefix-only across the Light-wait append")
    return plans, {
        "semantic_indices": torch.tensor(new_indices, dtype=extractor.semantic_indices.dtype,
                                           device=extractor.semantic_indices.device),
        "semantic_scales": torch.tensor(new_scales, dtype=extractor.semantic_scales.dtype,
                                          device=extractor.semantic_scales.device),
        "old_selection_width": len(old_indices),
        "new_selection_width": len(new_indices),
        "turn_schema_synced": type(policy) is DefenseSemanticTurnMaskablePolicy,
    }


def migrate_appended_observations(model, new_env, *, old_normalization, new_normalization):
    """Mutate a detached checkpoint copy and return its migration manifest.

    Preserves optimizer object, unchanged Parameter objects, weights, Adam step
    and existing moment columns, native training counters and all global RNG.
    Replaces the native actor/value first Linear weights and, for the saved
    semantic policy variants, their semantic residual first layers.  The four
    new columns and corresponding Adam moments are zero. Discards rollout/last
    observations. Native model.save/load subsequently reconstructs the larger
    Linear shapes from the new observation_space. The supplied VecEnv is
    attached without reset. Never use the old observation schema after this
    operation.
    """
    rng = capture_rng_state()
    try:
        return _migrate(model, new_env, old_normalization, new_normalization)
    finally:
        restore_rng_state(rng)


def _migrate(model, new_env, old_normalization, new_normalization):
    # Both explicitly supported policies retain native FlattenExtractor and
    # first Linear indexing. Architecture metadata survives the append-only
    # lifecycle migration; no LayerNorm parameters or moments are replaced.
    from .layernorm_policy import FirstLayerNormMaskablePolicy
    from .defense_semantic_policy import DefenseSemanticMaskablePolicy, DefenseSemanticTurnMaskablePolicy
    if (not isinstance(model, MaskablePPO) or
            type(model.policy) not in (MaskableActorCriticPolicy, FirstLayerNormMaskablePolicy,
                                       DefenseSemanticMaskablePolicy, DefenseSemanticTurnMaskablePolicy)):
        raise ValueError("only native, first-LayerNorm, or saved semantic/turn MlpPolicy is supported")
    if model.get_env() is not None:
        raise ValueError("load an independent checkpoint with env=None before explicit migration")
    if any(getattr(model, key, False) for key in
           ("_optimizer_tainted", "_observation_migration_failed", "_architecture_migration_failed", "_batch_ready")):
        raise ValueError("cannot migrate a tainted or partially migrated model")
    if not isinstance(new_env, VecEnv) or new_env.num_envs != model.n_envs:
        raise ValueError("a same-count VecEnv is required; migration never creates or resets environments")
    if hasattr(model, "_require_env"):
        model._require_env(new_env)
        if not new_env.waiting_for_begin or new_env.updating:
            raise ValueError("boundary environment must be closed and ready for a fresh episode")
    if model.get_vec_normalize_env() is not None or unwrap_vec_normalize(new_env) is not None:
        raise ValueError("only fixed normalization is supported")
    old_space, new_space = model.observation_space, new_env.observation_space
    if (not isinstance(old_space, gym.spaces.Box) or not isinstance(new_space, gym.spaces.Box)
            or len(old_space.shape) != 1 or len(new_space.shape) != 1
            or old_space.dtype != np.float32 or new_space.dtype != np.float32
            or new_space.shape[0] != old_space.shape[0] + 4):
        raise ValueError("only four appended float32 vector observations are supported")
    dimension = old_space.shape[0]
    if (not np.array_equal(old_space.low, new_space.low[:dimension])
            or not np.array_equal(old_space.high, new_space.high[:dimension])
            or not np.all(new_space.low[dimension:] <= 0) or not np.all(new_space.high[dimension:] >= 1)):
        raise ValueError("old observation bounds must remain identical and new bounds must contain [0,1]")
    for space in (model.action_space, new_env.action_space):
        if not isinstance(space, gym.spaces.MultiDiscrete) or not np.array_equal(space.nvec, [9, 3, 4]):
            raise ValueError("unchanged action dimensions [9,3,4] required")
    if model.action_space != new_env.action_space:
        raise ValueError("action space metadata changed")
    _normalization_contract(old_normalization, new_normalization, dimension)
    policy = model.policy
    extractors = set((policy.features_extractor, policy.pi_features_extractor, policy.vf_features_extractor))
    if any(type(extractor) is not FlattenExtractor or extractor.features_dim != dimension
           for extractor in extractors) or policy.features_dim != dimension:
        raise ValueError("only unmodified native FlattenExtractor is supported")
    optimizer = policy.optimizer
    if type(optimizer) is not torch.optim.Adam:
        raise ValueError("only native Adam state migration is supported")
    parameters = dict(policy.named_parameters())
    grouped = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    if len(grouped) != len(set(grouped)) or set(grouped) != set(parameters.values()):
        raise ValueError("optimizer parameter membership must match the policy exactly")
    if type(model.rollout_buffer) is not MaskableRolloutBuffer:
        raise ValueError("only native MaskableRolloutBuffer can be safely discarded/rebuilt")
    before_parameters = parameter_hashes(model)
    before_optimizer = optimizer_state_hashes(model)
    plan = []
    for branch in ("policy_net", "value_net"):
        sequential = getattr(policy.mlp_extractor, branch)
        plan.append(_padded_linear_plan(f"mlp_extractor.{branch}.0.weight", sequential,
                                        old_input_dimension=dimension, optimizer=optimizer))
    semantic_plan, semantic_sync = _semantic_schema_sync_plan(
        model, policy, old_schema=_canonical(old_normalization)["schema"],
        new_schema=_canonical(new_normalization)["schema"], old_dimension=dimension, optimizer=optimizer)
    plan += semantic_plan
    if plan[0][2].weight is plan[1][2].weight:
        raise ValueError("shared actor/value first-layer weights are unsupported")
    # Allocation/preflight happens before any model mutation. Native GAE/train
    # continue to use the native buffer; no samples are copied across schemas.
    new_buffer = MaskableRolloutBuffer(model.n_steps, new_space, model.action_space, model.device,
                                      gamma=model.gamma, gae_lambda=model.gae_lambda,
                                      n_envs=model.n_envs, **model.rollout_buffer_kwargs)
    counters = {key: getattr(model, key) for key in ("num_timesteps", "_n_updates", "_episode_num")}
    if hasattr(model, "boundary_policy_version"):
        counters["boundary_policy_version"] = model.boundary_policy_version
    discarded = {"buffer_size": model.rollout_buffer.buffer_size, "pos": model.rollout_buffer.pos,
                 "full": model.rollout_buffer.full, "last_observation_present": model._last_obs is not None}
    try:
        replacements = {old.weight: new.weight for _, _, old, new, _, _, _ in plan}
        for group in optimizer.param_groups:
            group["params"] = [replacements.get(parameter, parameter) for parameter in group["params"]]
        for _name, sequential, old_layer, new_layer, states, _old_input_dimension, _insert_at in plan:
            sequential[0] = new_layer
            had_state = old_layer.weight in optimizer.state
            optimizer.state.pop(old_layer.weight, None)
            if had_state:
                optimizer.state[new_layer.weight] = states
        model.observation_space = policy.observation_space = new_space
        policy.features_dim = dimension + 4
        for extractor in extractors:
            extractor._features_dim = dimension + 4
            extractor._observation_space = new_space
        if semantic_sync is not None:
            policy.mlp_extractor.semantic_indices = semantic_sync["semantic_indices"]
            policy.mlp_extractor.semantic_scales = semantic_sync["semantic_scales"]
            schema = deepcopy(_canonical(new_normalization)["schema"])
            policy.defense_semantic_schema = deepcopy(schema)
            model.policy_kwargs = {**model.policy_kwargs, "defense_semantic_schema": deepcopy(schema)}
            if semantic_sync["turn_schema_synced"]:
                policy.defense_turn_schema = deepcopy(schema)
                model.policy_kwargs = {**model.policy_kwargs, "defense_turn_schema": deepcopy(schema)}
        model.rollout_buffer = new_buffer
        model._last_obs = None
        model._last_original_obs = None
        model._last_episode_starts = np.ones(model.n_envs, dtype=bool)
        if hasattr(model, "_batch_ready"):
            model._batch_ready = False
        model.set_env(new_env, force_reset=True)
        after_parameters = parameter_hashes(model)
        after_optimizer = optimizer_state_hashes(model)
        padded_names = {name for name, *_ in plan}
        replaced_buffers = ({"mlp_extractor.semantic_indices", "mlp_extractor.semantic_scales"}
                            if semantic_sync is not None else set())
        if any(after_parameters[name] != sha for name, sha in before_parameters.items()
               if name not in padded_names | replaced_buffers):
            raise RuntimeError("an unchanged parameter changed during migration")
        if counters != {key: getattr(model, key) for key in counters}:
            raise RuntimeError("training counters changed during migration")
        manifest = {
            "schema": "pvpbot2_explicit_observation_migration_v1", "migration_id": uuid.uuid4().hex,
            "algorithm": f"{type(model).__module__}.{type(model).__name__}",
            "old_shape": list(old_space.shape), "new_shape": list(new_space.shape),
            "appended_names": list(_canonical(new_normalization)["schema"]["appended_names"]),
            "new_columns": "zero_weight_and_zero_adam_moments",
            "unchanged_prefix": True, "optimizer_object_preserved": True, "counters": counters,
            "rng": "all_global_rng_restored_after_migration", "resume_boundary": "fresh_episode_required",
            "discarded_rollout": discarded, "rollout_replay_allowed": False,
            "normalization_before_sha256": _json_hash(_canonical(old_normalization)),
            "normalization_after_sha256": _json_hash(_canonical(new_normalization)),
            "policy_parameters_before": before_parameters, "policy_parameters_after": after_parameters,
            "adam_state_before": before_optimizer, "adam_state_after": after_optimizer,
            "padded_parameters": [{"name": name, "old_shape": list(old.weight.shape),
                                   "new_shape": list(new.weight.shape),
                                   "old_weight_sha256": _tensor_hash(old.weight),
                                   "new_columns_start": insert_at,
                                   "new_columns_nonzero": int(torch.count_nonzero(new.weight[:, insert_at:insert_at + 4]).item())}
                                  for name, _, old, new, _, _old_input_dimension, insert_at in plan],
            "rebuilt_metadata": ["model/policy observation_space", "FlattenExtractor dimensions/space",
                                 "actor/value first Linear", "native MaskableRolloutBuffer", "last observation reset"],
            "training_performed": False,
        }
        if semantic_sync is not None:
            manifest["rebuilt_metadata"].append("semantic residual selection/schema and zero inserted inputs")
            manifest["semantic_schema_sync"] = {
                "semantic_schema_synced": True,
                "turn_schema_synced": semantic_sync["turn_schema_synced"],
                "old_selection_width": semantic_sync["old_selection_width"],
                "new_selection_width": semantic_sync["new_selection_width"],
                "selection_prefix_preserved": True,
                "new_selection_inputs_zero_weight_and_zero_adam_moments": True,
            }
        model.observation_migration_manifest = deepcopy(manifest)
        return manifest
    except BaseException:
        # Source checkpoint is immutable; unexpected commit failure makes only
        # this detached copy unusable. Do not try to train a half-mutated model.
        model._observation_migration_failed = True
        if hasattr(model, "_optimizer_tainted"):
            model._optimizer_tainted = True
        raise
