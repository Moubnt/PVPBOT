"""Explicit reuse of four disabled-Wait columns; preserve all other learning."""
from copy import deepcopy

import torch

from .animation_categories import (validate_animation_category_schema, make_animation_category_schema)
from .defense_semantic_policy import semantic_selection
from .movement_feedback import replace_padding_normalization, NAMES


def migrate_movement_feedback(model, *, normalization):
    if model.get_env() is not None or getattr(model, '_batch_ready', False) or getattr(model, '_optimizer_tainted', False):
        raise ValueError('migration requires detached clean checkpoint at a batch boundary')
    if model.observation_space.shape != (8433,):
        raise ValueError('requires existing categorical8433 policy')
    if (getattr(model, 'light_wait_action_contract', {}) or {}).get('mode', 'none') != 'none':
        raise ValueError('active Wait semantics cannot be reused')
    policy, ex = model.policy, model.policy.mlp_extractor
    old = normalization['schema']
    vocab = validate_animation_category_schema(old)
    if policy.animation_category_schema != old:
        raise ValueError('checkpoint normalization/policy schemas differ')
    prefix_norm = {**deepcopy(normalization), 'schema': deepcopy(old['prefix_schema'])}
    new_prefix = replace_padding_normalization(prefix_norm)['schema']
    new_schema = make_animation_category_schema(new_prefix, vocab)
    new_norm = {**deepcopy(normalization), 'schema': new_schema}
    indices = ex.semantic_indices.detach().cpu().tolist()
    columns = [7926, 7927, 7928, 7929]
    semantic_columns = [indices.index(i) for i in columns]
    selection = semantic_selection(new_prefix, 7930)
    if selection['indices'] != indices:
        raise ValueError('movement feedback must not reorder feature indices')
    plan = [(ex.policy_net[0].weight, columns), (ex.value_net[0].weight, columns),
            (ex.semantic_policy[0].weight, semantic_columns), (ex.semantic_value[0].weight, semantic_columns)]
    optimizer = policy.optimizer
    for parameter, cols in plan:
        if parameter.ndim != 2 or max(cols) >= parameter.shape[1]:
            raise ValueError('unexpected input layer')
        for key, value in optimizer.state.get(parameter, {}).items():
            if torch.is_tensor(value) and value.ndim and value.shape != parameter.shape:
                raise ValueError('unsupported optimizer tensor shape:'+key)
    # Old disabled-Wait inputs are always zero. New columns therefore begin
    # with zero influence, including retained Adam momentum from old curricula.
    with torch.no_grad():
        for parameter, cols in plan:
            parameter[:, cols] = 0.
            for value in optimizer.state.get(parameter, {}).values():
                if torch.is_tensor(value) and value.shape == parameter.shape:
                    value[:, cols] = 0.
    policy.animation_category_schema = deepcopy(new_schema)
    policy.defense_semantic_schema = deepcopy(new_prefix)
    policy.defense_turn_schema = deepcopy(new_prefix)
    model.policy_kwargs = {**model.policy_kwargs, 'animation_category_schema': deepcopy(new_schema),
        'defense_semantic_schema': deepcopy(new_prefix), 'defense_turn_schema': deepcopy(new_prefix)}
    model._last_obs = None
    model._last_original_obs = None
    model.rollout_buffer.reset()
    report = dict(version='disabled_wait_to_motion_feedback_v1', columns=columns,
        semantic_columns=semantic_columns, new_names=list(NAMES), dimension_unchanged=8433,
        only_four_input_columns_and_matching_moments_reset=True, new_columns_initial_influence=0.,
        no_SGD=True, no_rule_or_reward_change=True,
        old_schema_sha256=old['sha256'], new_schema_sha256=new_schema['sha256'])
    model.movement_feedback_migration = deepcopy(report)
    return new_norm, report
