"""Held unknown Guard never owns an independently legal Light/Roll choice."""
from copy import deepcopy
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest

from pvpbot2.full_tactics import FullTactics, GUARD_PENDING_INDEPENDENCE_VERSION
from pvpbot2.tactic_confirmation import TacticConfirmation
from tests.test_full_tactics_manager import manager, frames, row
from tests.test_sprint_attack_distribution import _schema


def pending_guard(m,*,enabled=True,current=None):
    m.guard_pending_independence_version=GUARD_PENDING_INDEPENDENCE_VERSION if enabled else None
    m.observe(row(),control_available=True)
    m.submit(SimpleNamespace(sampled_action=(0,0,10),action_id='old-guard'),10.)
    observed=current or row(at=10.05,held=('guard',))
    m.observe(observed,control_available=True)
    assert m.tracker.pending_tactic==10
    return observed


def records(m):
    return [e['record']for e in m.backend.events if e['event']=='full_tactic_confirmation']


@pytest.mark.parametrize('version',[None,GUARD_PENDING_INDEPENDENCE_VERSION,'unrecognized'])
def test_constructor_validates_explicit_version_without_schema_migration(manager,version):
    cfg=deepcopy(manager.config)
    if version is not None:cfg['guard_pending_independence_version']=version
    backend=SimpleNamespace(**vars(manager.backend))
    backend.schema=_schema();backend.observation_space=gym.spaces.Box(-1,1,(8433,),dtype=np.float32)
    if version=='unrecognized':
        with pytest.raises(ValueError,match='Guard pending independence'):FullTactics(backend,cfg)
    else:
        m=FullTactics(backend,cfg)
        assert m.guard_pending_independence_version==version
        assert m.backend.observation_space.shape==manager.backend.observation_space.shape
        assert m.public_configuration()['guard_pending_independence_version']==version


@pytest.mark.parametrize('roll,light',[(False,False),(False,True),(True,False),(True,True)])
def test_only_retains_passed_legacy_bits_without_opening_other_tactics(manager,roll,light):
    pending_guard(manager)
    legacy=np.ones(16,dtype=bool);legacy[13:15]=(roll,light)
    mask=manager.mask(legacy)
    assert mask[13:15].tolist()==[roll,light]
    assert mask[23] # actual Guard release
    assert not mask[15:23].any() and not mask[24:].any()
    assert manager.tracker.pending_tactic==10
    assert not any(e.get('status')=='physical_request_confirmed' for e in records(manager))


def test_default_unknown_guard_still_has_original_global_pending_mask(manager):
    pending_guard(manager,enabled=False)
    mask=manager.mask(np.ones(16,dtype=bool))
    assert not mask[13:23].any() and mask[23]


@pytest.mark.parametrize('defect',['not_held','queued_guard','other_queue','unknown_queue',
    'invalid_clock','stale_clock','gap','disabled','legacy_light','legacy_roll','resources','direction'])
def test_existing_mechanical_and_control_gates_remain_final(manager,defect):
    r=pending_guard(manager)
    if defect=='not_held':r['input']['held']=[]
    elif defect=='queued_guard':r['input']['pending']={'guard':'old-guard'}
    elif defect=='other_queue':r['input']['pending']={'space':'other'}
    elif defect=='unknown_queue':r['input']['pending']=None
    elif defect=='invalid_clock':r['slots'][0]['animation_clock_observed']=False
    elif defect=='stale_clock':r['slots'][0]['sample_ended']-=1
    elif defect=='gap':r['external_gap']=True
    elif defect=='disabled':manager.control_available=False
    elif defect=='legacy_light':manager.backend.tactic_confirmation.pending_tactic=2
    elif defect=='legacy_roll':manager.backend.tactic_confirmation.pending_tactic=1
    elif defect=='resources':
        from pvpbot2.full_tactics import EXHAUSTED_ROLL_GATE_VERSION
        manager.exhausted_roll_gate_version=EXHAUSTED_ROLL_GATE_VERSION
        manager.backend._light_exhaustion_proof=dict(blocked=True,reliable=True,stamina_raw=-1)
    elif defect=='direction':manager.sprint_proof['attackblocked']=True
    # Unknown physical telemetry is tested via the proof because the legacy
    #mask API itself expects the runtime's actual dictionary snapshot.
    if defect=='unknown_queue':
        assert not manager.guard_pending_independence_proof()['allowed'];return
    mask=manager.mask(np.ones(16,dtype=bool))
    assert not mask[14]
    if defect!='direction':assert not mask[13]


def test_guard_layer_branch_cannot_reopen_an_upstream_closed_light(manager):
    # Existing Guard instance at submit never confirms a new hold. Even the
    #usual Guard-layer fast reset branch must preserve this false legacy bit.
    manager.guard_pending_independence_version=GUARD_PENDING_INDEPENDENCE_VERSION
    manager.observe(row(10019000,held=('guard',)),control_available=True)
    manager.tracker.submit('old-guard',10,manager.effective_slot,10.)
    manager.observe(row(10019000,at=10.05,held=('guard',),phase=.15),control_available=True)
    assert manager.guard_active and manager.tracker.pending_tactic==10
    legacy=np.ones(16,dtype=bool);legacy[14]=False
    assert manager.guard_pending_independence_proof()['allowed']
    assert not manager.mask(legacy)[14]


def test_light_cancels_old_audit_but_only_later_keyup_confirms_physical_release(manager):
    pending_guard(manager)
    mask=manager.mask(np.ones(16,dtype=bool))
    manager.submit(SimpleNamespace(sampled_action=(0,0,2),action_id='independent-light',actual_mask=mask),10.06)
    assert manager.tracker.pending_tactic is None
    assert manager.row['input']['held']==['guard'] # no controller or forced release in manager
    clear=next(e for e in records(manager)if e.get('replacement_action_id')=='independent-light')
    assert clear['event']=='full_tactic_cleared' and clear['status']=='cleared'
    assert clear['reason']=='superseded_by_independently_sampled_light'
    assert clear['physical_guard_release_observed'] is False
    assert clear['does_not_claim_guard_animation']
    manager.observe(row(at=10.10,held=('guard',)),control_available=True)
    assert 'guard' in manager.release_confirmations
    pending=row(at=10.15);pending['input']['pending']={'guard':'old-guard'}
    manager.observe(pending,control_available=True)
    assert 'guard' in manager.release_confirmations
    manager.observe(row(at=10.20),control_available=True)
    assert not manager.release_confirmations
    event=records(manager)[-1]
    assert event['event']=='physical_release_confirmed' and event['observed_at']==10.20
    assert event['action_id']=='old-guard' and event['replacement_action_id']=='independent-light'
    assert event['physical_guard_release_observed'] and event['does_not_claim_guard_animation']
    assert not manager.preference_context()['confirmed_attacks']


def test_light_release_cannot_be_confirmed_from_pre_submit_observation(manager):
    pending_guard(manager)
    manager.submit(SimpleNamespace(sampled_action=(0,0,2),action_id='light',actual_mask=np.ones(27,dtype=bool)),10.06)
    manager.observe(row(at=10.055),control_available=True)
    assert 'guard' in manager.release_confirmations
    assert not any(e['event']=='physical_release_confirmed'for e in records(manager))


def test_stop_clears_supersession_without_claiming_success_or_observed_keyup(manager):
    pending_guard(manager)
    manager.submit(SimpleNamespace(sampled_action=(0,0,2),action_id='light',actual_mask=np.ones(27,dtype=bool)),10.06)
    manager.observe(row(at=10.1,held=('guard',)),control_available=False)
    assert not manager.release_confirmations
    event=records(manager)[-1]
    assert event['event']=='full_tactic_cleared'
    assert event['physical_guard_release_observed'] is False
    manager.reset()
    assert manager.tracker.pending_tactic is None and not manager.release_confirmations


def test_roll_parallel_unknown_guard_both_interrupt_on_observed_hurt(manager):
    pending_guard(manager)
    legacy=TacticConfirmation([27032000],[27110],[5000])
    manager.backend.tactic_confirmation=legacy
    sample=SimpleNamespace(sampled_action=(0,0,1),action_id='roll')
    # Exact caller order: async runtime enqueue, legacy.submit, manager.submit.
    legacy.submit('roll',1,manager.row['slots'][0],10.05,10.06)
    manager.submit(sample,10.06)
    assert manager.tracker.pending_tactic==10 and legacy.pending_tactic==1
    assert not manager.mask(np.ones(16,dtype=bool))[13:15].any()
    hurt=row(5000,at=10.1,held=('guard',),phase=0.)
    legacy_events=legacy.observe(hurt['slots'][0],10.1)
    manager.observe(hurt,control_available=True)
    assert legacy.pending_tactic is None and manager.tracker.pending_tactic is None
    assert legacy_events[-1]['status']=='interrupted_before_confirmation'
    assert records(manager)[-1]['status']=='interrupted'


def test_control_loss_clears_parallel_roll_and_unknown_guard_without_animation_claim(manager):
    pending_guard(manager)
    legacy=TacticConfirmation([27032000],[27110],[5000])
    manager.backend.tactic_confirmation=legacy
    legacy.submit('roll',1,manager.row['slots'][0],10.05,10.06)
    manager.submit(SimpleNamespace(sampled_action=(0,0,1),action_id='roll'),10.06)
    after=row(at=10.1,held=('guard',))
    legacy_events=legacy.observe(after['slots'][0],10.1,control_available=False)
    manager.observe(after,control_available=False)
    assert legacy.pending_tactic is None and manager.tracker.pending_tactic is None
    assert legacy_events[-1]['status']=='cleared' and records(manager)[-1]['status']=='cleared'
    assert not manager.mask(np.ones(16,dtype=bool))[13:].any()
