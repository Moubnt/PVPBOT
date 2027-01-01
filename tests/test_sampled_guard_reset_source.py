from copy import deepcopy
from types import SimpleNamespace

import pytest

from pvpbot2.full_tactics import FullTactics, SAMPLED_GUARD_RESET_VERSION


def fixture_source():
    manager=FullTactics.__new__(FullTactics)
    manager.config={'sampled_guard_reset_version':SAMPLED_GUARD_RESET_VERSION}
    manager.guard_reset_origin=dict(actor_id=7,action_id='guard:independent',entered_guard=False,
        source_clock=dict(animation_id=27032000,sample_ended=100.69,elapsed_s=.69))
    own=dict(valid=True,local_id=7,animation_clock_observed=True,animation_clock_status='observed',
        animation_internal_id=27032000,animation_elapsed_seconds=.705,animation_duration_seconds=2.2,
        sample_ended=100.705,animation_speed=1.,animation_clock_companion=None)
    manager.row=dict(sequence=12,read_ended=100.706,slots=[own,{}],external_gap=False,
        input=dict(enabled=True,held=['w','space','guard'],pending={},
                   held_tactics={'guard':'guard:independent'}))
    return manager


def test_independent_light_source_preserves_original_guard_and_source_start():
    manager=fixture_source();before=deepcopy(manager.row)
    sample=SimpleNamespace(sampled_action=(1,0,2))
    proof=manager.sampled_guard_reset_source(sample)
    assert proof['source_started_at']==pytest.approx(100.)
    assert proof['guard_request_id']=='guard:independent'
    assert proof['sampled_at']==100.706 and proof['sequence']==12
    assert manager.row==before


@pytest.mark.parametrize('action',[(1,0,0),(1,0,10),(0,0,2),(2,0,2),(8,0,2),(1,2,2)])
def test_none_or_different_direction_never_becomes_hidden_reset_light(action):
    manager=fixture_source()
    assert manager.sampled_guard_reset_source(SimpleNamespace(sampled_action=action)) is None


@pytest.mark.parametrize('change',['no_space','no_guard','side_key','physical_pending','different_guard',
                                  'same_id_restart','other_module','stale','different_actor','gap','stopped'])
def test_discontinuity_or_unmeasured_keyboard_source_has_no_reset_exception(change):
    manager=fixture_source();r=manager.row;o=r['slots'][0]
    if change=='no_space':r['input']['held'].remove('space')
    elif change=='no_guard':r['input']['held'].remove('guard')
    elif change=='side_key':r['input']['held'].append('a')
    elif change=='physical_pending':r['input']['pending']['light']='earlier'
    elif change=='different_guard':r['input']['held_tactics']['guard']='not_the_guard_request'
    elif change=='same_id_restart':o['animation_elapsed_seconds']=.01
    elif change=='other_module':o['animation_internal_id']=27032300
    elif change=='stale':o['sample_ended']-=.03
    elif change=='different_actor':o['local_id']=8
    elif change=='gap':r['external_gap']=True
    elif change=='stopped':r['input']['enabled']=False
    assert manager.sampled_guard_reset_source() is None


def test_only_actual_short_guard_layer_preserves_attack_origin_through_RUN():
    manager=fixture_source();r=manager.row;o=r['slots'][0]
    r['read_ended']=o['sample_ended']=100.744
    o.update(animation_internal_id=10020210,animation_elapsed_seconds=.01,
             animation_clock_companion=dict(animation_id=10019000,elapsed_seconds=.01))
    assert manager.sampled_guard_reset_source() is not None
    o['animation_clock_companion']=None
    assert manager.sampled_guard_reset_source() is None


def test_old_configuration_has_no_new_execution_semantics():
    manager=fixture_source();manager.config={}
    assert manager.sampled_guard_reset_source() is None
