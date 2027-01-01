"""Explicit fixed-period/history semantic migration of a detached checkpoint.

No device, environment reset, action, optimizer step or file operation occurs.
Feature slots and all learned tensors stay intact; old trajectories are dropped.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace
import hashlib
import json
import math

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer

from .animation_categories import (SCHEMA as CATEGORY_SCHEMA, AnimationVocabulary,
                                    make_animation_category_schema)
from .checkpoint import capture_rng_state, restore_rng_state
from .full_tactic_policy import (SCHEMA as FULL_SCHEMA, FullTacticMaskablePolicy,
                                make_full_tactic_schema, validate_full_tactic_schema)
from .model_migration import parameter_hashes, optimizer_state_hashes
from .observation_runtime import HistoryConfig
from .timed_history import ACTUAL_TIME_HISTORY_V1, sampling_manifest

VERSION = "fixed_control_period_actual_time_history_v1"


def _canonical(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def _rehash(value):
    value = {key: item for key, item in value.items() if key != 'sha256'}
    value['sha256'] = hashlib.sha256(json.dumps(value, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    return value


def _base(schema):
    while isinstance(schema.get('prefix_schema'), dict):
        schema = schema['prefix_schema']
    return schema


def make_cadence_normalization(old_normalization, *, control_period_s, max_gap_s=None):
    """Build only the accepted schema change; this is not a policy migration."""
    old = _canonical(old_normalization)
    validate_full_tactic_schema(old.get('schema'))
    if old.get('kind') != 'fixed_observable_scaling' or old.get('action_dimensions') != [9, 3, 15]:
        raise ValueError('fixed full-tactic normalization required')
    if (isinstance(control_period_s, bool) or not isinstance(control_period_s, (int, float))
            or not math.isfinite(control_period_s) or not 0 < control_period_s < .05):
        raise ValueError('cadence migration requires a finite shorter-than-50ms target period')
    max_gap_s = control_period_s*1.5 if max_gap_s is None else max_gap_s
    if (isinstance(max_gap_s, bool) or not isinstance(max_gap_s, (int, float))
            or not math.isfinite(max_gap_s) or not control_period_s <= max_gap_s <= control_period_s*1.5+1e-12):
        raise ValueError('fixed-period target gap must be between 1 and 1.5 control periods')

    def update(source):
        prefix = source.get('prefix_schema')
        if prefix is None:
            if source.get('schema') != 'pvpbot2_observation_v2_internal_clock':
                raise ValueError('unknown structured observation schema')
            config = HistoryConfig(**source['config'])
            if config.short_seconds != 1.5 or config.short_period_s != .05:
                raise ValueError('migration preserves the 31-slot / 1.5s structured history')
            config = replace(config, control_period_s=float(control_period_s), max_gap_s=float(max_gap_s),
                             short_sampling_version=ACTUAL_TIME_HISTORY_V1)
            return _rehash({**source, 'config': asdict(config), 'history_sampling': sampling_manifest(
                control_period_s=config.control_period_s, period_s=config.short_period_s,
                horizon_s=config.short_seconds)})
        new_prefix = update(prefix)
        if source.get('schema') == CATEGORY_SCHEMA:
            return make_animation_category_schema(new_prefix, AnimationVocabulary.from_manifest(source['vocabulary']))
        if source.get('schema') == FULL_SCHEMA:
            return make_full_tactic_schema(new_prefix, source['appended_names'], feature_bounds=source['feature_bounds'])
        from .movement_feedback import SCHEMA as MOTION_SCHEMA, replace_padding_normalization
        if source.get('schema') == MOTION_SCHEMA:
            # This existing replacement preserves the disabled-Wait layer's
            # fingerprint. Rebuild through that exact historical constructor,
            # rather than inventing a new hash contract for a cadence change.
            from .model_migration import make_light_wait_normalization
            def motion_layer(prefix_schema):
                normal = dict(kind='fixed_observable_scaling',action_dimensions=[9,3,4],schema=prefix_schema)
                return replace_padding_normalization(make_light_wait_normalization(
                    normal,old_dimension=7926))['schema']
            if _canonical(motion_layer(prefix)) != _canonical(source):
                raise ValueError('unexpected motion-feedback semantics; only the existing exact replacement is supported')
            return motion_layer(new_prefix)
        result = {**source, 'prefix_schema': new_prefix}
        return _rehash(result) if 'sha256' in source else result

    return _canonical({**old, 'schema': update(old['schema'])})


def prepare_cadence_checkpoint(model, old_normalization, new_normalization):
    """Mutate an independent env=None checkpoint; return the migration evidence.

    All schema changes must equal make_cadence_normalization exactly. Native
    gamma/lambda are converted by dt_new/dt_old, and the fresh native buffer
    receives the same values. The caller must attach an env and start a new life.
    """
    old, new = _canonical(old_normalization), _canonical(new_normalization)
    if not isinstance(model, MaskablePPO) or type(model.policy) is not FullTacticMaskablePolicy:
        raise ValueError('cadence migration requires the existing full-tactic MaskablePPO')
    if model.get_env() is not None:
        raise ValueError('load an independent checkpoint with env=None before cadence migration')
    if any(getattr(model, name, False) for name in ('_optimizer_tainted', '_architecture_migration_failed',
                                                   '_observation_migration_failed', '_exploration_migration_failed')):
        raise ValueError('incomplete prior optimizer/migration cannot be continued')
    validate_full_tactic_schema(old.get('schema'))
    validate_full_tactic_schema(new.get('schema'))
    old_dt, new_dt = old['schema']['target_period_s'], new['schema']['target_period_s']
    if old_dt == new_dt:
        raise ValueError('period already matches; repeated cadence migration is forbidden')
    expected = make_cadence_normalization(old, control_period_s=new_dt,
                                         max_gap_s=_base(new['schema'])['config']['max_gap_s'])
    # The stage label may describe a different frozen opponent; all encoding
    # semantics, including control period and source frame catalog, are exact.
    if {k:v for k,v in expected.items() if k != 'stage'} != {k:v for k,v in new.items() if k != 'stage'}:
        raise ValueError('cadence migration cannot change other observation/action normalization semantics')
    if (tuple(model.observation_space.shape) != tuple(old['schema']['flat_shape'])
            or old['schema']['flat_shape'] != new['schema']['flat_shape']
            or tuple(model.action_space.nvec) != (9, 3, 15)
            or type(model.policy.optimizer) is not torch.optim.Adam
            or type(model.rollout_buffer) is not MaskableRolloutBuffer):
        raise ValueError('unchanged dimensions, native Adam and native masked buffer required')
    policy = model.policy
    old_schemas = {'full_tactic_schema': old['schema'],
                   'animation_category_schema': old['schema']['prefix_schema'],
                   'defense_semantic_schema': old['schema']['prefix_schema']['prefix_schema'],
                   'defense_turn_schema': old['schema']['prefix_schema']['prefix_schema']}
    new_schemas = {'full_tactic_schema': new['schema'],
                   'animation_category_schema': new['schema']['prefix_schema'],
                   'defense_semantic_schema': new['schema']['prefix_schema']['prefix_schema'],
                   'defense_turn_schema': new['schema']['prefix_schema']['prefix_schema']}
    for name, schema in old_schemas.items():
        if _canonical(getattr(policy, name, None)) != schema or _canonical(model.policy_kwargs.get(name)) != schema:
            raise ValueError('policy constructor schema does not match saved normalization: '+name)
    from .defense_semantic_policy import semantic_selection, turn_feature_selection
    prefix_old, prefix_new = old_schemas['defense_semantic_schema'], new_schemas['defense_semantic_schema']
    for selector in (semantic_selection, turn_feature_selection):
        if selector(prefix_old, 7930) != selector(prefix_new, 7930):
            raise ValueError('cadence migration changed feature selection or scaling')
    from .sprint_attack_distribution import sprint_attack_observation_layout
    old_layout = sprint_attack_observation_layout(old_schemas['animation_category_schema'])
    new_layout = sprint_attack_observation_layout(new_schemas['animation_category_schema'])
    if {k:v for k,v in old_layout.items() if k != 'schema_sha256'} != {k:v for k,v in new_layout.items() if k != 'schema_sha256'}:
        raise ValueError('cadence migration changed joint-action support layout')
    gamma, trace = model.gamma, model.gae_lambda
    if not 0 < gamma <= 1 or not 0 < trace <= 1:
        raise ValueError('native gamma and gae_lambda must be in (0,1]')
    if model.rollout_buffer.gamma != gamma or model.rollout_buffer.gae_lambda != trace:
        raise ValueError('source model and rollout buffer disagree on native credit-assignment settings')
    new_gamma, new_trace = gamma**(new_dt/old_dt), trace**(new_dt/old_dt)
    rng = capture_rng_state()
    before, adam = parameter_hashes(model), optimizer_state_hashes(model)
    params = dict(policy.named_parameters())
    trainability = {name:p.requires_grad for name,p in params.items()}
    optimizer = policy.optimizer
    counters = {name:getattr(model, name) for name in ('num_timesteps', '_n_updates', 'boundary_policy_version')
                if hasattr(model, name)}
    saved = {name:getattr(model, name, None) for name in
             ('rollout_buffer', 'policy_kwargs', '_last_obs', '_last_original_obs', '_last_episode_starts', '_batch_ready')}
    policy_changes = []
    # FullTacticExtractor stores tensor selections, not schema copies. Discover
    # any explicit schema holders without rewriting historical audit manifests.
    for module_name, module in policy.named_modules():
        for attr, value in list(vars(module).items()):
            if attr in old_schemas:
                if _canonical(value) != old_schemas[attr]:
                    raise ValueError('unexpected extractor schema: '+module_name+'.'+attr)
                policy_changes.append((module, attr, value, deepcopy(new_schemas[attr])))
    for name in ('_full_tactic_sprint_layout', '_sprint_attack_observation_layout'):
        if hasattr(policy, name):
            if getattr(policy, name) != old_layout:
                raise ValueError('stale cached joint-action schema')
            policy_changes.append((policy, name, getattr(policy, name), deepcopy(new_layout)))
    try:
        new_buffer = MaskableRolloutBuffer(model.n_steps, model.observation_space, model.action_space,
            device=model.device, gamma=new_gamma, gae_lambda=new_trace, n_envs=model.n_envs)
        for module, attr, _prior, target in policy_changes:
            setattr(module, attr, target)
        model.policy_kwargs = {**model.policy_kwargs, **deepcopy(new_schemas)}
        model.gamma, model.gae_lambda = new_gamma, new_trace
        model.rollout_buffer = new_buffer
        model._last_obs = model._last_original_obs = None
        model._last_episode_starts = np.ones(model.n_envs, dtype=bool)
        model._batch_ready = False
        if (parameter_hashes(model) != before or optimizer_state_hashes(model) != adam
                or policy.optimizer is not optimizer
                or any(dict(policy.named_parameters())[name] is not param or param.requires_grad != trainability[name]
                       for name, param in params.items())
                or counters != {name:getattr(model, name) for name in counters}):
            raise RuntimeError('cadence-only migration changed learned state')
        for name in ('_tactic_only_tail', '_sprint_attack_context'):
            policy.__dict__.pop(name, None)
        report = dict(schema=VERSION, old_control_period_s=old_dt, control_period_s=new_dt,
            old_schema_sha256=old['schema']['sha256'], new_schema_sha256=new['schema']['sha256'],
            history_sampling=new['schema']['prefix_schema']['history_sampling'],
            old_gamma=gamma, gamma=new_gamma, old_gae_lambda=trace, gae_lambda=new_trace,
            conversion='old_value ** (new_control_period_s / old_control_period_s)',
            observation_shape=list(model.observation_space.shape), action_dimensions=[9,3,15],
            parameters_and_buffers_exact=True, parameter_identity_and_trainability_exact=True,
            Adam_object_states_groups_exact=True, RNG_preserved=True, counters=counters,
            updated_schema_holders=[attr for _,attr,_,_ in policy_changes],
            old_rollout_discarded=True, restart_requires_new_episode=True,
            learning_performed=False, live_sixty_hz_validated=False,
            next_batch_steps_and_max_tail_steps='caller_must_configure_in_actual_seconds')
        model.cadence_migration_manifest = deepcopy(report)
        return report
    except BaseException:
        for module, attr, prior, _target in policy_changes:
            setattr(module, attr, prior)
        for name, prior in saved.items():
            setattr(model, name, prior)
        model.gamma, model.gae_lambda = gamma, trace
        raise
    finally:
        restore_rng_state(rng)
