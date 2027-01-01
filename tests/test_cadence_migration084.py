"""Cadence schema rejection and production constructor agreement, without IO."""
from copy import deepcopy

import pytest

from pvpbot2.cadence_migration import make_cadence_normalization
from pvpbot2.full_tactic_policy import make_full_tactic_schema, validate_full_tactic_schema
from pvpbot2.animation_categories import AnimationVocabulary, make_animation_category_schema
from pvpbot2.observation_runtime import HistoryConfig, ObservationRuntime
from pvpbot2.timed_history import ACTUAL_TIME_HISTORY_V1
from pvpbot2.model_migration import make_appended_normalization, make_defense_normalization, make_light_wait_normalization


class Frames:
    manifest = {'catalog': {'sha256': 'cadence_schema_fixture'}}
    def describe(self, *_):return {}


def normalization(config=None, *, motion=False):
    runtime=ObservationRuntime(Frames(),config)
    runtime.build([{},{}],now=0)
    result=dict(kind='fixed_observable_scaling',action_dimensions=[9,3,4],stage='D_pvp',schema=runtime.schema_manifest())
    result=make_appended_normalization(result)
    result=make_defense_normalization(result,old_dimension=7922)
    result=make_light_wait_normalization(result,old_dimension=7926)
    if motion:
        from pvpbot2.movement_feedback import replace_padding_normalization
        result=replace_padding_normalization(result)
    result['schema']=make_animation_category_schema(result['schema'],AnimationVocabulary((10000000,10020210),{}))
    result['schema']=make_full_tactic_schema(result['schema'],['self_w_held_100ms','self_guard_reset_attack_ready'])
    result['action_dimensions']=[9,3,15]
    return result


@pytest.mark.parametrize('motion',[False,True])
def test_migration_schema_equals_fresh_runtime_schema_without_changing_layout(motion):
    old=normalization(motion=motion)
    new=make_cadence_normalization(old,control_period_s=1/60)
    runtime=normalization(HistoryConfig(control_period_s=1/60,max_gap_s=.025,
                                      short_sampling_version=ACTUAL_TIME_HISTORY_V1),motion=motion)
    # JSON transport is deliberately canonical in checkpoint migrations.
    import json
    assert new==json.loads(json.dumps(runtime))
    assert old['schema']['target_period_s']==.05
    assert new['schema']['target_period_s']==1/60
    assert old['schema']['flat_shape']==new['schema']['flat_shape']
    validate_full_tactic_schema(new['schema'])


def test_migration_refuses_nonstandard_motion_feedback_even_with_valid_outer_hashes():
    source=normalization(motion=True)
    full=source['schema']
    category=full['prefix_schema']
    category['prefix_schema']['semantics']['stall_full_scale_s']=.2
    category=make_animation_category_schema(category['prefix_schema'],
        AnimationVocabulary.from_manifest(category['vocabulary']))
    source['schema']=make_full_tactic_schema(category,full['appended_names'],feature_bounds=full['feature_bounds'])
    with pytest.raises(ValueError,match='motion-feedback semantics'):
        make_cadence_normalization(source,control_period_s=1/60)


@pytest.mark.parametrize('period,gap',[(.05,None),(.1,None),(0,None),(True,None),
                                      (float('nan'),None),(1/60,.05),(1/60,.01)])
def test_migration_rejects_unbounded_or_ambiguous_time_settings(period,gap):
    with pytest.raises(ValueError):
        make_cadence_normalization(normalization(),control_period_s=period,max_gap_s=gap)


def test_migration_does_not_mutate_source_normalization_or_accept_different_actions():
    source=normalization()
    before=deepcopy(source)
    make_cadence_normalization(source,control_period_s=.025)
    assert source==before
    source['action_dimensions']=[9,3,4]
    with pytest.raises(ValueError,match='normalization'):
        make_cadence_normalization(source,control_period_s=1/60)
