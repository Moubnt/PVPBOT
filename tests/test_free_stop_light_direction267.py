"""A saved free-body Light choice can stop without waiting300ms to turn."""
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import pytest
from tests import test_full_pvp_env as fixture


@pytest.fixture
def backend():
    case=fixture.FullPVPTests();case.frames=fixture.FrameData.load()
    rows=fixture.rows(enemy_death=None,count=5)
    rows[0]=fixture.own_action_row(rows[0],10020210,.3)
    rows[0]['input']['held']=['s','space']
    b=case.backend(rows,control_profile='mobile_defense_light',start_protocol='armed_commit_v2',
        movement_decision_seconds=.3,sprint_decision_seconds=1.4,sprint_cadence_mode='hold_dwell')
    b.local.runtime.state['held']=['s','space']
    b.cadence.consume((3,0,0),b.current.sampled_at-.033)
    b.free_stop_light_direction_version='source_matched_free_stop_light_v1'
    from pvpbot2.stop_light_execution import VERSION
    b._punish_light_source=dict(version=VERSION,actor_id=11,
        sequence=rows[0]['sequence'],sampled_at=b.current.sampled_at,body_animation_id=10020210)
    b._punish_light_opportunity=False
    yield b,case
    case.doCleanups()


def test_neutral_light_uses_saved_mask_and_keeps_original_cadence_deadline(backend):
    b,case=backend
    before=b.cadence.deadlines.copy()
    mask=b.action_masks()
    assert mask[14] and np.flatnonzero(mask[:9]).tolist()==[0,3]
    assert not b.cadence.available(0,b.current.sampled_at)
    with patch('pvpbot2.full_pvp_env.time.perf_counter',side_effect=lambda:b.local.row['read_ended']+.001):
        case.step(b,(0,0,2),mask=mask,logp=-1.25)
    request=b.local.runtime.submissions[0]
    assert (request.direction,request.sprint,request.tactic)==(0,0,2)
    assert request.stop_light_source['body_animation_id']==10020210
    assert request.sampled_log_prob==-1.25
    assert b.cadence.deadlines==before  # Neither extend None nor reset turn dwell.
    saved=b.ledger.transitions[0].action
    assert saved.sampled_action==(0,0,2) and saved.actual_mask[0] and saved.actual_mask[3]


@pytest.mark.parametrize('case',['legacy','stale','no_source','pending_light','maintenance'])
def test_stop_option_never_reopens_other_closed_permissions(backend,case):
    b,_=backend
    if case=='legacy':b.free_stop_light_direction_version=None
    elif case=='stale':b._punish_light_source['sampled_at']-=.033
    elif case=='no_source':b._punish_light_source=None
    elif case=='pending_light':b.local.runtime.state['pending']={'light':{}}
    elif case=='maintenance':b.local.runtime.state['enabled']=False;b.local.row['input']['enabled']=False
    mask=b.action_masks()
    if case=='maintenance':assert np.flatnonzero(mask).tolist()==[0,9,12]
    else:assert not mask[0] and mask[3]
    if case in ('pending_light','maintenance'):assert not mask[14]


@pytest.mark.parametrize('final_light', [False, True])
def test_full_tactic_final_permission_precedes_free_stop_choice(backend,final_light):
    """284 real failure: Jump pending closed Light after None was injected."""
    b,_=backend
    def full_mask(legacy):
        result=np.zeros(27,dtype=bool);result[:16]=legacy
        result[14]=final_light
        result[20]=True  # Held Skill remains releasable through direction gates.
        return result
    b.full_tactics=True
    b.full_tactic_manager=SimpleNamespace(mask=full_mask)
    before=b.cadence.deadlines.copy()
    mask=b.action_masks()
    assert bool(mask[0])==final_light
    assert bool(mask[14])==final_light
    assert mask[3] and mask[20] and len(mask)==27
    assert b.cadence.deadlines==before
    if not final_light:
        assert np.flatnonzero(mask[:9]).tolist()==[3]
        b.cadence.consume((3,0,0),b.current.sampled_at)
