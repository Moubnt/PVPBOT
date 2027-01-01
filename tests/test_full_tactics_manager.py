from copy import deepcopy
import hashlib
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest

from pvpbot2.frame_data import FrameData
from pvpbot2.observation_runtime import ObservationRuntime
from pvpbot2.full_tactics import FullTactics
from tests.test_sprint_attack_distribution import _schema
from tests.test_full_tactic_contract import slot

@pytest.fixture(scope='module')
def frames():
    return FrameData.load()


@pytest.fixture
def manager(tmp_path, frames):
    evidence=tmp_path/'evidence';evidence.write_bytes(b'fixture')
    observer=ObservationRuntime(frames)
    events=[]
    backend=SimpleNamespace(root=tmp_path,frames=frames,observer=observer,schema=_schema(),
        observation_space=gym.spaces.Box(-1,1,(8433,),dtype=np.float32),_normalization={},
        light_wait=SimpleNamespace(enabled=False),episode_id='test',
        tactic_confirmation=SimpleNamespace(pending_tactic=None),_light_exhaustion_proof={},events=events,
        emit=lambda name,**payload:events.append(dict(event=name,**payload)))
    cfg=dict(schema='pvpbot2_full_tactics_v1',verified_animation_ids=[10000000,10019000,10019001,27032500,27032505],
        verified_attack_animation_ids=[27032500,27032505],guard_animation_ids=[10019000,10019001],charge_animation_ids=[27032500],
        free_action_source_ids=[10000000],charge_evade_windows={'27032500':[.2,.5]},
        confirmation_candidates={'4':dict(family=[27032500],charge_body=[27032500]),'5':dict(release_attack=[27032505]),
            '10':dict(family=[10019000,10019001]),'14':dict(family=[27032950])},
        evidence_sha256={'evidence':hashlib.sha256(b'fixture').hexdigest()})
    return FullTactics(backend,cfg)

def row(i=10000000,at=10.,held=(),phase=.1,companion=None):
    own=slot(i,phase,at=at);own['animation_clock_companion']=companion
    own['fire_spear_buff_observed']=False
    return dict(sequence=int(at*100),read_ended=at,mode='combat',external_gap=False,slots=[own,deepcopy(own)],
                input=dict(held=list(held),pending={},enabled=True))


@pytest.mark.parametrize('raw,reliable,blocked',[(-6,True,True),(-3,True,True),(0,True,True),
    (1,True,False),(135,True,False),(-3,False,False),(None,False,False)])
def test_exhausted_roll_scope_keeps_release_and_other_categories(manager,raw,reliable,blocked):
    from pvpbot2.full_tactics import EXHAUSTED_ROLL_GATE_VERSION
    manager.observe(row(held=('skill','space')),control_available=True)
    manager.backend._light_exhaustion_proof=dict(stamina_raw=raw,reliable=reliable,
        blocked=bool(reliable and raw is not None and raw<=0),sample_id='test:1000')
    before=manager.mask(np.ones(16,dtype=bool))
    manager.exhausted_roll_gate_version=EXHAUSTED_ROLL_GATE_VERSION
    after=manager.mask(np.ones(16,dtype=bool))
    assert after[13]==(before[13] and not blocked)
    np.testing.assert_array_equal(np.delete(before,13),np.delete(after,13))
    assert after[20]  # SkillRelease remains independent of this new-action gate.
    assert manager.roll_resource_gate()['blocked']==blocked


@pytest.mark.parametrize('value,reliable,blocked',[(-3,True,True),(0,True,False),
                                                   (1,True,False),(-1,False,False)])
def test_jump_only_blocks_negative_observed_resource(manager,value,reliable,blocked):
    from pvpbot2.full_tactics import EXHAUSTED_JUMP_GATE_VERSION
    manager.observe(row(),control_available=True)
    manager.backend._light_exhaustion_proof=dict(stamina_raw=value,reliable=reliable,blocked=False)
    legacy=np.ones(16,dtype=bool)
    before=manager.mask(legacy)
    assert before[24]
    manager.exhausted_jump_gate_version=EXHAUSTED_JUMP_GATE_VERSION
    after=manager.mask(legacy)
    assert bool(after[24])== (not blocked)
    assert np.array_equal(np.delete(before,24),np.delete(after,24))


def test_exhausted_roll_reopens_at_positive_stamina_without_reset(manager):
    from pvpbot2.full_tactics import EXHAUSTED_ROLL_GATE_VERSION
    manager.exhausted_roll_gate_version=EXHAUSTED_ROLL_GATE_VERSION
    manager.observe(row(),control_available=True)
    manager.backend._light_exhaustion_proof=dict(stamina_raw=-3,reliable=True,blocked=True)
    assert not manager.mask(np.ones(16,dtype=bool))[13]
    manager.backend._light_exhaustion_proof=dict(stamina_raw=1,reliable=True,blocked=False)
    assert manager.mask(np.ones(16,dtype=bool))[13]


@pytest.mark.parametrize('change', [None, 'version', 'fixture_binding', 'frame_binding'])
def test_public29108_scope_requires_exact_bound_evidence(manager, change):
    from pvpbot2 import public29108_clock_scope as contract
    cfg=deepcopy(manager.config)
    cfg['public29108_clock_hiatus_scope']=dict(version=contract.VERSION,
        evidence=contract.EVIDENCE,sha256=contract.EVIDENCE_SHA256,
        frame_manifest=contract.FRAME_MANIFEST,frame_manifest_sha256=contract.FRAME_MANIFEST_SHA256)
    cfg['evidence_sha256'].update({contract.EVIDENCE:contract.EVIDENCE_SHA256,
        contract.FRAME_MANIFEST:contract.FRAME_MANIFEST_SHA256})
    backend=SimpleNamespace(**vars(manager.backend))
    backend.schema=_schema()
    backend.observation_space=gym.spaces.Box(-1,1,(8433,),dtype=np.float32)
    if change=='version':cfg['public29108_clock_hiatus_scope']['version']='unreviewed'
    if change=='fixture_binding':cfg['evidence_sha256'].pop(contract.EVIDENCE)
    if change=='frame_binding':cfg['evidence_sha256'][contract.FRAME_MANIFEST]='0'*64
    if change is None:
        assert FullTactics(backend,cfg).config['public29108_clock_hiatus_scope']==cfg['public29108_clock_hiatus_scope']
    else:
        with pytest.raises(ValueError,match='public 29108 lifecycle scope evidence'):
            FullTactics(backend,cfg)

def test_append_and_idle_actions_and_releases(manager):
    r=row(held=('heavy',));manager.observe(r,control_available=True)
    obs=manager.append(np.zeros(8433,dtype=np.float32),r)
    assert obs.shape==manager.backend.observation_space.shape
    mask=manager.mask(np.ones(16,dtype=bool))
    assert mask[17] and not mask[16]  # release allowed; repeated hold not a new choice
    assert mask[22] and mask[24] and mask[25] # Guard/Jump/Crouch measured idle entries
    assert not mask[26]


@pytest.mark.parametrize('held', [(), ('heavy',), ('skill',), ('guard',)])
@pytest.mark.parametrize('roll_allowed', [False, True])
@pytest.mark.parametrize('scope', ['spacing_defense_only_v1', 'spacing_movement_only_v1', 'spacing_light_combat_v1'])
def test_spacing_defense_curriculum_only_intersects_and_preserves_release(manager, held, roll_allowed, scope):
    manager.observe(row(held=held), control_available=True)
    legacy = np.ones(16, dtype=bool)
    legacy[13] = roll_allowed
    before = manager.mask(legacy)
    manager.curriculum_tactic_scope = scope
    after = manager.mask(legacy)
    np.testing.assert_array_equal(before[:13], after[:13])
    assert after[13] == bool(before[13] and scope != 'spacing_movement_only_v1')
    assert not np.any(after & ~before)
    releases = {5:'heavy',8:'skill',11:'guard'}
    for tactic in range(2,15):
        permitted = (tactic == 2 and scope == 'spacing_light_combat_v1') or (tactic in releases and releases[tactic] in held)
        assert after[12+tactic] == bool(before[12+tactic] and permitted)
    manager.observe(row(), control_available=False)
    assert np.flatnonzero(manager.mask(legacy)).tolist() == [0,9,12]

def test_w_dwell_uses_continuous_actual_held_and_resets(manager):
    for at in (10.,10.05,10.10):manager.observe(row(10020210,at,('w','space')),control_available=True)
    assert manager.sprint_proof['w_held_100ms']
    manager.observe(row(10020210,10.15,('w','a','space')),control_available=True)
    assert not manager.sprint_proof['w_held_100ms']
    manager.observe(row(10020210,10.30,('w','space')),control_available=True)
    assert not manager.sprint_proof['w_held_100ms']

def test_pending_charge_release_and_evade_not_silently_relabelled(manager):
    r=row();manager.observe(r,control_available=True)
    sample=SimpleNamespace(sampled_action=(0,0,4),action_id='hold')
    manager.submit(sample,10.)
    r=row(27032500,10.05,('heavy',),phase=.25);manager.observe(r,control_available=True)
    mask=manager.mask(np.ones(16,dtype=bool))
    assert mask[17] and mask[26] and not mask[14]
    manager.submit(SimpleNamespace(sampled_action=(0,0,14),action_id='feint'),10.05)
    assert manager.tracker.pending_tactic==14

def test_effective_guard_layer_preserves_source_and_opens_fast_reset(manager):
    companion=dict(animation_id=10019000,elapsed_seconds=.02,duration_seconds=.7)
    r=row(10020110,held=('w','space','guard'),companion=companion)
    manager.observe(r,control_available=True)
    assert r['slots'][0]['animation_internal_id']==10020110
    assert manager.effective_slot['animation_internal_id']==10019000
    assert manager.guard_reset_ready and not manager.sprint_proof['attackblocked']
    assert manager.mask(np.ones(16,dtype=bool))[14]

def test_maintenance_unique_none_and_unknown_scope_rejected(manager):
    manager.observe(row(),control_available=False)
    assert np.flatnonzero(manager.mask(np.ones(16,dtype=bool))).tolist()==[0,9,12]
    assert manager.scope_reason(123456,'unverified')=='unverified'
    assert manager.scope_reason(27032505,'new_attack') is None


def test_charge_evade_cannot_take_over_unconfirmed_hold_even_inside_measured_phase(manager):
    manager.observe(row(27032500, held=('heavy',), phase=.20),control_available=True)
    manager.submit(SimpleNamespace(sampled_action=(0,0,4),action_id='unconfirmed-hold'),10.)
    # The existing same-ID body advances; it does not confirm this new request.
    manager.observe(row(27032500,10.05,('heavy',),phase=.25),control_available=True)
    assert manager.gates['actions']['charge_evade']['allowed']
    assert manager.tracker.snapshot()['transaction']['physical_request_confirmed'] is False
    mask=manager.mask(np.ones(16,dtype=bool))
    assert not mask[26]
    assert mask[17]  # release must still be available.


def test_unrelated_guard_release_does_not_steal_pending_charge_transaction(manager):
    manager.observe(row(held=('guard',)),control_available=True)
    manager.submit(SimpleNamespace(sampled_action=(0,0,4),action_id='hold'),10.)
    manager.observe(row(27032500,10.05,('heavy','guard'),phase=.25),control_available=True)
    assert manager.mask(np.ones(16,dtype=bool))[23]
    manager.submit(SimpleNamespace(sampled_action=(0,0,11),action_id='release-guard'),10.05)
    assert manager.tracker.pending_tactic==4
    assert 'guard' in manager.release_confirmations
    manager.observe(row(27032500,10.10,('heavy',),phase=.30),control_available=True)
    assert manager.tracker.pending_tactic==4
    assert not manager.release_confirmations
    records=[item['record'] for item in manager.backend.events if item['event']=='full_tactic_confirmation']
    assert any(item['action_id']=='release-guard' and item['event']=='physical_release_confirmed'
               and item['does_not_claim_attack_animation'] for item in records)
    assert not manager.preference_context()['confirmed_attacks']


def test_release_can_cancel_pending_repress_without_promising_an_attack(manager):
    manager.observe(row(),control_available=True)
    manager.submit(SimpleNamespace(sampled_action=(0,0,4),action_id='queued-hold'),10.)
    pending=row(at=10.05)
    pending['input']['pending']={'heavy':'queued-hold'}
    manager.observe(pending,control_available=True)
    assert manager.mask(np.ones(16,dtype=bool))[17]
    manager.submit(SimpleNamespace(sampled_action=(0,0,5),action_id='cancel-queued'),10.05)
    assert manager.tracker.pending_tactic is None
    manager.observe(row(at=10.10),control_available=True)
    assert not manager.release_confirmations
    assert not manager.preference_context()['confirmed_attacks']


@pytest.mark.parametrize('legacy_pending',[1,2])
def test_guard_layer_never_reopens_light_while_legacy_request_is_pending(manager,legacy_pending):
    companion=dict(animation_id=10019000,elapsed_seconds=.02,duration_seconds=.7)
    manager.backend.tactic_confirmation.pending_tactic=legacy_pending
    manager.backend._light_exhaustion_proof=None
    manager.observe(row(10020110,held=('w','space','guard'),companion=companion),control_available=True)
    assert manager.guard_reset_ready
    legacy=np.ones(16,dtype=bool);legacy[13:15]=False
    mask=manager.mask(legacy)
    assert not mask[14]
    assert mask[23]  # legacy pending never blocks releasing Guard.


def test_w_dwell_and_guard_exception_match_recorded_conditional_gate(manager):
    manager.observe(row(10020210,held=('w','space')),control_available=True)
    record=lambda tactic,direction=1:SimpleNamespace(sampled_action=(direction,0,tactic),action_id='test',
        from_sample_id=manager.sprint_proof['sample_id'],actual_mask=tuple(manager.mask(np.ones(16,dtype=bool))),
        log_probability=-.7)
    with pytest.raises(RuntimeError,match='forbidden running attack'):
        manager.record_sample(record(3))
    for at in (10.05,10.10):manager.observe(row(10020210,at,('w','space')),control_available=True)
    manager.record_sample(record(3))
    with pytest.raises(RuntimeError,match='forbidden running attack'):
        manager.record_sample(record(3,5))
    # Weapon art has no running attack variant and is not subject to this gate.
    manager.record_sample(record(6,5))
    companion=dict(animation_id=10019000,elapsed_seconds=.02,duration_seconds=.7)
    manager.observe(row(10020110,10.15,('w','a','space','guard'),companion=companion),control_available=True)
    assert not manager.sprint_proof['w_held_100ms'] and manager.guard_reset_ready
    manager.record_sample(record(2,5))


def test_preference_context_is_detached_and_clear_does_not_reemit_a_charge_attack(manager):
    manager.observe(row(),control_available=True)
    manager.submit(SimpleNamespace(sampled_action=(0,0,4),action_id='charge'),10.)
    manager.observe(row(27032500,10.05,('heavy',),phase=.10),control_available=True)
    # Exact table window, not a charge-pose confirmation, causes the event.
    start=manager.backend.frames.describe(27032500)['attack_windows'][0]['start_seconds']
    manager.observe(row(27032500,10.10,('heavy',),phase=start+.01),control_available=True)
    context=manager.preference_context()
    assert len(context['confirmed_attacks'])==1
    context['confirmed_attacks'][0]['action_id']='mutated-by-caller'
    assert manager.preference_context()['confirmed_attacks'][0]['action_id']=='charge'
    manager.clear_preference_confirmations()
    manager.observe(row(27032500,10.15,('heavy',),phase=start+.02),control_available=True)
    assert manager.preference_context()['confirmed_attacks']==()


def test_scoped_direct_attack_requires_explicit_attack_membership_and_evidence_hash(manager):
    manager.attack_ids.remove(27032505)
    assert manager.scope_reason(27032505,'unreviewed_attack')=='unreviewed_attack'
    assert manager.scope_reason(True,'bad_identity')=='bad_identity'
    manager.evidence_verified=False
    (manager.backend.root/'evidence').write_bytes(b'changed')
    with pytest.raises(ValueError,match='evidence changed'):
        manager.scope_reason(10019000,'unreviewed_guard')


def _light_family_backend(manager):
    from pvpbot2.tactic_confirmation import TacticConfirmation
    values=dict(vars(manager.backend))
    values.update(schema=deepcopy(manager.backend.schema['prefix_schema']),
        observation_space=gym.spaces.Box(-1,1,(8433,),dtype=np.float32),_normalization={},
        tactic_confirmation=TacticConfirmation(light_animation_ids={27032000,27032310},
            roll_animation_ids={27110},hurt_animation_ids={5000},timeout_s=.35))
    return SimpleNamespace(**values)


def test_configured_full_light_family_confirms_jump_stages_without_changing_schema(manager):
    targets=[27032000,27032010,27032020,27032030,27032040,27032050,
             27032200,27032300,27032310,27032400,27033030,27033060,
             27033070,27033071,27033072,27033081,27033082]
    cfg=deepcopy(manager.config)
    cfg['verified_animation_ids']=sorted(set(cfg['verified_animation_ids'])|set(targets))
    plain=_light_family_backend(manager)
    FullTactics(plain,cfg)
    configured=_light_family_backend(manager)
    cfg['light_confirmation_animation_ids']=targets
    full=FullTactics(configured,cfg)
    assert configured.schema==plain.schema
    assert configured.observation_space.shape==plain.observation_space.shape
    assert plain.tactic_confirmation.light_animation_ids=={27032000,27032310}
    assert full.light_confirmation_ids==set(targets)
    for target in targets:
        tracker=configured.tactic_confirmation
        tracker.reset('fixture_new_request')
        tracker.submit('light-'+str(target),2,slot(10000000,.1,at=10.),10.,10.)
        result=tracker.observe(slot(target,.01,at=10.05),10.05)
        assert len(result)==1 and result[0]['event']=='tactic_confirmed'
        assert result[0]['result_clock']['animation_id']==target
        assert tracker.pending_tactic is None


@pytest.mark.parametrize('bad_ids',[[True],[123456],[27110],[5000],['27033030']])
def test_full_light_family_rejects_unknown_unscoped_and_conflicting_ids(manager,bad_ids):
    cfg=deepcopy(manager.config)
    cfg['light_confirmation_animation_ids']=bad_ids
    backend=_light_family_backend(manager)
    before=backend.tactic_confirmation.light_animation_ids
    with pytest.raises(ValueError,match='Light|light_confirmation'):
        FullTactics(backend,cfg)
    assert backend.tactic_confirmation.light_animation_ids==before


def test_current_configuration_has_named_light_stages_plus_measured_short_jump_child(frames):
    import json
    from pathlib import Path
    cfg=json.loads((Path(__file__).resolve().parents[1]/'runs/analysis/full_tactics_001/configuration_001.json').read_text(encoding='utf-8'))
    identities=cfg['light_confirmation_animation_ids']
    assert {27032000,27032200,27032300,27032310,27033030,27033060,27033070,27033071}<=set(identities)
    assert 27033050 in identities  # Probe025 raw pair, previously unclassified.
    assert not {27033040,27032210,27033230}&set(identities)
    for identity in identities:
        assert frames.describe(identity)['animation_known']
        assert identity in cfg['verified_animation_ids']
    assert cfg['light_confirmation_scope']['recognition_only']
    assert not cfg['light_confirmation_scope']['observation_shape_changed']


def _short_jump_light_manager(manager):
    from pvpbot2.full_tactics import SHORT_JUMP_LIGHT_EVIDENCE
    cfg=deepcopy(manager.config)
    cfg['verified_animation_ids']+= [27033050]
    cfg['verified_attack_animation_ids']+= [27033050]
    cfg['light_confirmation_animation_ids']=[27033050]
    cfg['candidate_mapping']={'light':{'10202030':27033050}}
    p=manager.backend.root/SHORT_JUMP_LIGHT_EVIDENCE
    p.parent.mkdir(parents=True);p.write_bytes(b'observed_short_jump_fixture')
    cfg['evidence_sha256'][SHORT_JUMP_LIGHT_EVIDENCE]=hashlib.sha256(p.read_bytes()).hexdigest()
    full=FullTactics(_light_family_backend(manager),cfg)
    full.verify_evidence()
    return full


def test_measured_short_jump_light_uses_existing_slot_and_confirms_exact_child(manager):
    from pvpbot2.full_tactics import SHORT_JUMP_LIGHT_PHASE_S
    from pvpbot2.observation_runtime import ControlObservation
    full=_short_jump_light_manager(manager)
    source=slot(10202030,SHORT_JUMP_LIGHT_PHASE_S,at=10.)
    source.update(hp=2600,animation_speed=1.)
    control=ControlObservation(held_keys=frozenset(('w','space')),held_keys_observed=True,
        pending_observed=True,control_available=True)
    resolution=full.observed_light_candidate(source,now=10.,control=control)
    assert resolution.binding.animation_id==27033050 and resolution.binding.verified
    assert resolution.binding.source_animation_ids==(10202030,)
    assert resolution.diagnostics['changes_action_mask'] is False
    assert full.names==FullTactics(_light_family_backend(manager),
        {**full.config,'candidate_mapping':{}}).names
    tracker=full.backend.tactic_confirmation
    tracker.submit('actual_short_jump_light',2,source,10.,10.002,expected_animation_id=27033050)
    result=tracker.observe(slot(27033050,.0166672,at=10.05),10.05)
    assert result[0]['event']=='tactic_confirmed'
    assert result[0]['result_clock']['animation_id']==27033050
    assert tracker.pending_tactic is None


@pytest.mark.parametrize('change',['phase','different_jump','missing_clock','speed','stale',
    'no_space','extra_direction','pending','maintenance','disabled','held_unknown'])
def test_short_jump_light_unknown_context_does_not_get_verified_candidate(manager,change):
    from pvpbot2.full_tactics import SHORT_JUMP_LIGHT_PHASE_S
    from pvpbot2.observation_runtime import ControlObservation
    full=_short_jump_light_manager(manager)
    source=slot(10202030,SHORT_JUMP_LIGHT_PHASE_S,at=10.)
    source.update(hp=2600,animation_speed=1.)
    kwargs=dict(held_keys=frozenset(('w','space')),held_keys_observed=True,
                pending_observed=True,control_available=True)
    if change=='phase':source['animation_elapsed_seconds']=.30
    elif change=='different_jump':source['animation_internal_id']=10202010
    elif change=='missing_clock':source['animation_clock_observed']=False
    elif change=='speed':source['animation_speed']=.5
    elif change=='stale':source['sample_ended']=9.90
    elif change=='no_space':kwargs['held_keys']=frozenset(('w',))
    elif change=='extra_direction':kwargs['held_keys']=frozenset(('w','a','space'))
    elif change=='pending':kwargs['pending']=frozenset(('jump',))
    elif change=='maintenance':kwargs['maintenance_active']=True
    elif change=='disabled':kwargs['control_available']=False
    elif change=='held_unknown':kwargs['held_keys_observed']=False
    assert full.observed_light_candidate(source,now=10.,control=ControlObservation(**kwargs)) is None
