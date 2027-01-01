"""Persistent, narrow trainability scopes for saved policy candidates.

The scope is data on the PPO model so it survives SB3 save/load.  PyTorch's
``requires_grad`` flag is not a checkpoint contract, therefore callers must
apply the saved scope after each model reconstruction and before optimization.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from typing import Any

from torch import nn, optim


FRAME_TIMING_FEATURE_FREEZE = (
    "mlp_extractor.semantic_policy.0.weight",
    "mlp_extractor.semantic_policy.0.bias",
)

TACTIC_ONLY_CRITIC_SCOPE = 'fixed-movement-tactic-residual-independent-critic-v1'
SPRINT_TACTIC_CRITIC_SCOPE = 'fixed-direction-sprint-tactic-residual-independent-critic-v1'
_CRITIC_BRANCHES = ('value_net', 'semantic_value', 'turn_value', 'animation_value', 'full_tactic_value')


def _tactic_only_critic_plan(model: Any, *, train_sprint_residual: bool = False) -> tuple[dict, dict]:
    """Recognize the exact separated graph before changing trainability flags."""
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.torch_layers import FlattenExtractor
    from .full_tactic_policy import (
        ACTION_DIMS, FullTacticMaskablePolicy, FullTacticExtractor, AppendTacticHead,
        TacticOnlyResidual, TACTIC_ONLY_RESIDUAL_V1, SPRINT_ONLY_RESIDUAL_V1,
        HEAD_LAYOUT_V1, HEAD_LAYOUT_V2, validate_full_tactic_schema,
    )
    policy = getattr(model, 'policy', None)
    if (not isinstance(model, MaskablePPO) or type(policy) is not FullTacticMaskablePolicy
            or type(policy.mlp_extractor) is not FullTacticExtractor
            or getattr(policy,'tactic_only_residual_version',None) != TACTIC_ONLY_RESIDUAL_V1
            or type(getattr(policy, 'tactic_only_residual', None)) is not TacticOnlyResidual
            or tuple(model.action_space.nvec) != ACTION_DIMS
            or model.get_vec_normalize_env() is not None):
        raise ValueError('fixed movement scope requires the known full policy with tactic-only residual and fixed normalization')
    validate_full_tactic_schema(policy.full_tactic_schema)
    if model.observation_space.shape != tuple(policy.full_tactic_schema['flat_shape']):
        raise ValueError('fixed movement scope observation schema mismatch')
    modules = {'features_extractor','pi_features_extractor','vf_features_extractor',
               'mlp_extractor','action_net','value_net','tactic_only_residual'}
    sprint_version = getattr(policy,'sprint_only_residual_version',None)
    if train_sprint_residual and sprint_version != SPRINT_ONLY_RESIDUAL_V1:
        raise ValueError('Sprint training scope requires the explicitly migrated separate Sprint residual')
    if sprint_version is not None:
        if (sprint_version != SPRINT_ONLY_RESIDUAL_V1
                or type(getattr(policy,'sprint_only_residual',None)) is not TacticOnlyResidual):
            raise ValueError('unknown Sprint residual architecture')
        modules.add('sprint_only_residual')
    extractor = policy.mlp_extractor
    branches = set(_CRITIC_BRANCHES) | {'policy_net','semantic_policy','turn_policy',
                                       'animation_policy','full_tactic_policy','animation_embedding'}
    if (set(policy._modules) != modules or set(extractor._modules) != branches
            or any(type(x) is not FlattenExtractor for x in
                   (policy.features_extractor,policy.pi_features_extractor,policy.vf_features_extractor))
            or type(extractor.animation_embedding) is not nn.Embedding
            or type(policy.value_net) is not nn.Linear
            or type(policy.action_net) is not AppendTacticHead
            or policy.action_net.head_layout not in (HEAD_LAYOUT_V1,HEAD_LAYOUT_V2)
            or policy.full_tactic_head_layout != policy.action_net.head_layout):
        raise ValueError('unknown or changed actor/critic module graph')
    for name in branches - {'animation_embedding'}:
        branch = getattr(extractor,name)
        if (type(branch) is not nn.Sequential or not list(branch.parameters())
                or any(type(layer) not in (nn.Sequential,nn.Linear,nn.Tanh,nn.LayerNorm)
                       for layer in branch.modules())):
            raise ValueError('scope requires the known deterministic separate actor/critic branches')
    for name, output in (('tactic_only_residual',15),('sprint_only_residual',3)):
        branch = getattr(policy,name,None)
        if branch is not None and (tuple(type(m) for m in branch.net) != (nn.Linear,nn.Tanh,nn.Linear)
                or branch.net[-1].out_features != output
                or branch.actor_dimension != extractor.latent_dim_pi
                or branch.net[0].in_features != extractor.latent_dim_pi + len(policy.full_tactic_schema['appended_names'])):
            raise ValueError('scope residual architecture mismatch')
    parameters = dict(policy.named_parameters())
    if len(list(policy.named_parameters(remove_duplicate=False))) != len(parameters):
        raise ValueError('shared/aliased parameters are not allowed across scope branches')
    optimizer = policy.optimizer
    members = [p for group in optimizer.param_groups for p in group['params']]
    if (type(optimizer) is not optim.Adam or len(members) != len(parameters)
            or any(a is not b for a,b in zip(members,parameters.values()))):
        raise ValueError('scope requires the native Adam with unchanged parameter membership/order')
    critic_prefixes = tuple(f'mlp_extractor.{name}.' for name in _CRITIC_BRANCHES) + ('value_net.',)
    residual_prefixes = ('tactic_only_residual.',) + (('sprint_only_residual.',) if train_sprint_residual else ())
    trainable = sorted(name for name in parameters if name.startswith(residual_prefixes+critic_prefixes))
    frozen = sorted(set(parameters)-set(trainable))
    if not trainable or not frozen:
        raise ValueError('empty fixed movement scope')
    architecture = {'policy_class':f'{type(policy).__module__}.{type(policy).__name__}',
        'head_layout':policy.full_tactic_head_layout,
        'tactic_only_residual_version':policy.tactic_only_residual_version,
        'sprint_only_residual_version':sprint_version,
        'observation_schema_sha256':hashlib.sha256(json.dumps(policy.full_tactic_schema,
            sort_keys=True,separators=(',',':')).encode()).hexdigest(),
        'parameter_shapes':{name:list(value.shape) for name,value in parameters.items()}}
    return parameters, {'schema':SPRINT_TACTIC_CRITIC_SCOPE if train_sprint_residual else TACTIC_ONLY_CRITIC_SCOPE,'enabled':True,
        'trainable_parameter_names':trainable,'frozen_parameter_names':frozen,'architecture':architecture}


def _apply_tactic_only_critic_scope(model: Any, saved: dict) -> dict:
    if getattr(model,'frozen_policy_parameter_names',()):
        raise ValueError('fixed movement and legacy frame scopes cannot be combined')
    if not isinstance(saved,dict) or saved.get('schema') not in (TACTIC_ONLY_CRITIC_SCOPE,SPRINT_TACTIC_CRITIC_SCOPE):
        raise ValueError('unknown saved tactic-only/Sprint critic training scope')
    train_sprint = saved['schema'] == SPRINT_TACTIC_CRITIC_SCOPE
    parameters, expected = _tactic_only_critic_plan(model,train_sprint_residual=train_sprint)
    if (not isinstance(saved,dict) or set(saved) != set(expected) | {'reason'}
            or any(saved.get(key) != value for key,value in expected.items())
            or not isinstance(saved.get('reason'),str) or not saved['reason'].strip()):
        raise ValueError('unknown or incompatible saved tactic-only critic training scope')
    allowed = set(expected['trainable_parameter_names'])
    for name, parameter in parameters.items():
        parameter.requires_grad_(name in allowed)
        if name not in allowed:
            parameter.grad = None  # Adam must not consume stale pre-freeze gradients/moments.
    return {**deepcopy(saved),'trainable_parameter_count':sum(parameters[n].numel() for n in allowed),
        'movement_guarantee':('same observations/masks imply exact direction marginals; Sprint/tactics and actual trajectories may change'
            if train_sprint else 'same observations/masks imply exact direction/Sprint marginals; trajectories may change with tactics')}


def _require_detached_scope_transition(model: Any, reason: str) -> None:
    if not isinstance(reason,str) or not reason.strip():
        raise ValueError('a recorded reason is required for the training scope transition')
    if model.get_env() is not None:
        raise ValueError('training scope transition requires a detached checkpoint with env=None')
    if any(getattr(model,key,False) for key in ('_optimizer_tainted','_architecture_migration_failed',
            '_observation_migration_failed','_batch_ready')):
        raise ValueError('cannot change scope with a pending or tainted update')
    buffer = getattr(model,'rollout_buffer',None)
    if buffer is not None and (buffer.pos or buffer.full):
        raise ValueError('training scope transition requires an empty rollout buffer')


def configure_tactic_only_critic_scope(model: Any, *, reason: str, train_sprint_residual: bool = False) -> dict:
    """Detached opt-in: fixed movement paths, train tactic residual and critic.

    The explicit train_sprint_residual=True variant instead fixes direction and
    trains an already migrated separate Sprint branch; it has a distinct schema.
    Does not modify tensors, native Adam, RNG, counters, masks or probabilities.
    Apply after any offline BC; existing initializers intentionally own their
    temporary trainability flags and are not an entry point for this PPO scope.
    """
    _require_detached_scope_transition(model,reason)
    if type(train_sprint_residual) is not bool:
        raise ValueError('train_sprint_residual must be an explicit boolean')
    if (getattr(model,'tactic_only_critic_training_scope',None) is not None
            or getattr(model,'frozen_policy_parameter_names',())
            or any(not p.requires_grad for p in model.policy.parameters())):
        raise ValueError('explicitly release existing scopes before configuring fixed movement')
    _, saved = _tactic_only_critic_plan(model,train_sprint_residual=train_sprint_residual)
    saved['reason'] = reason
    model.tactic_only_critic_training_scope = saved
    return _apply_tactic_only_critic_scope(model,saved)


def release_tactic_only_critic_scope(model: Any, *, reason: str) -> dict:
    """Explicit detached return to joint PPO; retain all accumulated Adam ages."""
    _require_detached_scope_transition(model,reason)
    saved = getattr(model,'tactic_only_critic_training_scope',None)
    # Validation must precede any mutation, including restoring requires_grad.
    before = _apply_tactic_only_critic_scope(model,saved)
    for parameter in model.policy.parameters():
        parameter.requires_grad_(True)
        parameter.grad = None
    del model.tactic_only_critic_training_scope
    report = {'schema':saved['schema']+'-release','reason':reason,'previous_scope':before,
        'training_performed':False,'weights_Adam_rng_and_counters_changed':False,
        'all_parameters_trainable':True,'resume_requires_new_episode':True}
    model.tactic_only_critic_scope_release = report
    return report


def _result(model: Any, names: tuple[str, ...], *, enabled: bool) -> dict:
    parameters = tuple(model.policy.parameters())
    return {
        "enabled": enabled,
        "frozen_policy_parameter_names": list(names),
        "trainable_parameter_count": sum(parameter.numel() for parameter in parameters if parameter.requires_grad),
    }


def _validate_frame_timing_feature_scope(model: Any, names: tuple[str, ...]) -> dict:
    if names != FRAME_TIMING_FEATURE_FREEZE:
        raise ValueError("frozen_policy_parameter_names must exactly equal the approved frame-timing feature scope")
    policy = getattr(model, "policy", None)
    parameters = dict(getattr(policy, "named_parameters", lambda: ())())
    if set(names) - set(parameters):
        raise ValueError("saved frozen policy parameter is absent from this policy")
    extractor = getattr(policy, "mlp_extractor", None)
    branch = getattr(extractor, "semantic_policy", None)
    if not isinstance(branch, nn.Sequential) or len(branch) == 0 or type(branch[0]) is not nn.Linear:
        raise ValueError("saved frame-timing feature scope requires semantic_policy to begin with nn.Linear")
    layer = branch[0]
    if parameters[names[0]] is not layer.weight or parameters[names[1]] is not layer.bias:
        raise ValueError("saved frame-timing feature scope does not name semantic_policy first Linear parameters")
    return parameters


def apply_saved_training_scope(model: Any) -> dict:
    """Apply the exact saved scope without changing weights or Adam state.

    A model without a scope remains entirely untouched.  Unknown, partial, or
    reordered scopes fail before mutating any parameter, so an incompatible
    checkpoint cannot silently freeze a different policy path.
    """
    tactic_scope = getattr(model,'tactic_only_critic_training_scope',None)
    if tactic_scope is not None:
        return _apply_tactic_only_critic_scope(model,tactic_scope)
    raw_names = getattr(model, "frozen_policy_parameter_names", ())
    if not raw_names:
        return _result(model, (), enabled=False)
    # SB3's JSON-backed model metadata restores tuples as lists.  Accept that
    # lossless representation only after converting it to the exact approved
    # sequence; arbitrary iterables and any changed name fail closed.
    if not isinstance(raw_names, (tuple, list)):
        raise ValueError("frozen_policy_parameter_names must be the saved exact tuple/list")
    names = tuple(raw_names)
    parameters = _validate_frame_timing_feature_scope(model, names)
    model.frozen_policy_parameter_names = names
    for name in names:
        parameter = parameters[name]
        parameter.requires_grad_(False)
        parameter.grad = None
    return _result(model, names, enabled=True)


def configure_frame_timing_feature_freeze(model: Any) -> dict:
    """Attach and apply the approved scope to an imitation-initialized model.

    The initializer provenance is the opt-in boundary.  Other policies are a
    no-op even if they happen to expose similarly named layers.
    """
    if getattr(model,'tactic_only_critic_training_scope',None) is not None:
        raise ValueError('explicitly release the fixed movement scope before configuring the legacy frame scope')
    if not getattr(model, "frame_wait_imitation_initialization", None):
        return _result(model, (), enabled=False)
    model.frozen_policy_parameter_names = FRAME_TIMING_FEATURE_FREEZE
    return apply_saved_training_scope(model)


def release_frame_timing_feature_freeze(model: Any, *, reason: str) -> dict:
    """Explicit detached transition from timing-only protection to joint PVP.

    Change trainability metadata only. Learned tensors, native Adam state,
    counters and RNG are retained; this is not an optimization step.
    """
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError('a recorded reason is required to release a saved training scope')
    if model.get_env() is not None:
        raise ValueError('release requires a detached checkpoint with env=None')
    if any(getattr(model, key, False) for key in ('_optimizer_tainted', '_architecture_migration_failed',
            '_observation_migration_failed', '_batch_ready')):
        raise ValueError('cannot change training scope with a pending or tainted update')
    names = tuple(getattr(model, 'frozen_policy_parameter_names', ()))
    parameters = _validate_frame_timing_feature_scope(model, names)
    optimizer_members = {id(p) for group in model.policy.optimizer.param_groups for p in group['params']}
    if any(id(parameters[name]) not in optimizer_members for name in names):
        raise ValueError('released parameters must already belong to the native optimizer')
    before = _result(model, names, enabled=True)
    for name in names:
        parameters[name].requires_grad_(True)
        parameters[name].grad = None
    model.frozen_policy_parameter_names = ()
    report = dict(version='explicit-joint-PVP-scope-release-v1', reason=reason,
        released_parameter_names=list(names), before=before,
        after=apply_saved_training_scope(model), training_performed=False,
        learned_tensors_optimizer_rng_and_counters_changed=False)
    model.frame_timing_feature_scope_release = report
    return report
