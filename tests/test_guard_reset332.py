from types import SimpleNamespace
import numpy as np
import pytest
from pvpbot2.guard_reset_option import GuardResetOption, INTENT_VERSION
from pvpbot2.guard_reset_execution import BLOCK_PHASES
from tests.test_full_tactics_manager import manager, frames, row


def prepare(m, ident=27032000):
    sent=[];released=[]
    m.guard_reset_option=GuardResetOption(m,version=INTENT_VERSION)
    m.backend.policy_version=1130
    m.backend.cadence=SimpleNamespace(direction=0)
    m.backend.local=SimpleNamespace(runtime=SimpleNamespace(
        submit=sent.append,interrupt_tactics=lambda *a,**kw:released.append((a,kw))))
    r=row(ident,at=100.,phase=.2)
    m.observe(r,control_available=True)
    return r,m.guard_reset_option,sent,released


@pytest.mark.parametrize('ident',list(BLOCK_PHASES))
def test_intent_does_not_send_Guard_before_real_gate(manager,ident):
    r,o,sent,released=prepare(manager,ident)
    manager.gates['actions']['guard_hold']['allowed']=False
    assert o.entry()['allowed'] and not o.entry()['physical_Guard_allowed']
    s=SimpleNamespace(action_id='g',sampled_action=(1,1,10),log_probability=-.7,actual_mask=np.ones(28,bool))
    manager.submit(s,100.)
    assert o.active and not sent and manager.tracker.pending_tactic is None
    mask=np.ones(28,bool);before=o.mask(mask)
    np.testing.assert_array_equal(before[:12],mask[:12])
    assert np.flatnonzero(before[12:]).tolist()==[0,1]
    r['read_ended']+=.05;r['slots'][0]['sample_ended']+=.05;r['slots'][0]['animation_elapsed_seconds']+=.05
    o.observe(r,True)
    assert not sent
    block=BLOCK_PHASES[ident];delta=block-1/60-.25
    r['read_ended']+=delta;r['slots'][0]['sample_ended']+=delta;r['slots'][0]['animation_elapsed_seconds']+=delta
    o.observe(r,True)
    assert not sent  # phase alone cannot authorize the physical key
    manager.gates['actions']['guard_hold']['allowed']=True
    o.observe(r,True)
    assert not sent  # observation construction must not wait for input dispatch
    due=o.mask(mask)
    assert np.flatnonzero(due[:9]).tolist()==[0]
    assert np.flatnonzero(due[9:12]).tolist()==[0]
    current=SimpleNamespace(action_id='maintenance',sampled_action=(0,0,0))
    assert o.dispatch_prefix(current,r['read_ended']+.001)
    assert len(sent)==1 and sent[0].tactic==10 and sent[0].request_id=='g'
    assert sent[0].sampled_log_prob==-.7  # original accepted intent, not current None
    assert o.active['guard_dispatched']
    o.observe(r,True)
    assert not o.dispatch_prefix(current,r['read_ended']+.002)
    assert len(sent)==1


def test_declined_attack_cannot_be_resampled_every_frame(manager):
    r,o,sent,_=prepare(manager)
    sample=SimpleNamespace(action_id='n',sampled_action=(0,0,0),actual_mask=np.ones(28,bool))
    assert o.entry()['allowed']
    o.selected(sample)
    r['read_ended']+=.033;r['slots'][0]['sample_ended']+=.033;r['slots'][0]['animation_elapsed_seconds']+=.033
    assert not o.entry()['allowed'] and not sent
    r['read_ended']+=1.;r['slots'][0]['sample_ended']+=1.;r['slots'][0]['animation_elapsed_seconds']=.2
    assert o.entry()['allowed']  # real same-ID new attack


def test_hurt_or_gap_cancels_pending_intent_without_Guard(manager):
    r,o,sent,released=prepare(manager)
    o.begin(SimpleNamespace(action_id='g',sampled_action=(1,1,10),log_probability=-.7))
    r['slots'][0]['animation_internal_id']=5001
    o.observe(r,True)
    assert o.active is None and not sent and released


def test_mask_explicitly_exposes_intent_before_Block_and_keeps_resource_boundary(manager):
    r,o,_,_=prepare(manager)
    manager.curriculum_tactic_scope='small_thrust_core_combat_v1'
    manager.heavy_tap_scope=object();manager.heavy_scope_proof={'heavy_tap_allowed':False}
    manager.gates['actions']['guard_hold']['allowed']=False
    assert manager.mask(np.ones(16,bool))[22]
    manager.backend._light_exhaustion_proof={'blocked':True}
    assert not manager.mask(np.ones(16,bool))[22]


@pytest.mark.parametrize('blocked', ['roll', 'gap', 'disabled', 'resource'])
def test_deferred_prefix_does_not_override_Roll_or_protection(manager,blocked):
    r,o,sent,_=prepare(manager)
    o.begin(SimpleNamespace(action_id='g',sampled_action=(0,0,10),log_probability=-.7))
    delta=BLOCK_PHASES[27032000]-1/60-.2
    r['read_ended']+=delta;r['slots'][0]['sample_ended']+=delta;r['slots'][0]['animation_elapsed_seconds']+=delta
    manager.gates['actions']['guard_hold']['allowed']=True
    assert o.prefix_due()
    if blocked=='gap':r['external_gap']=True
    if blocked=='disabled':r['input']['enabled']=False
    if blocked=='resource':manager.backend._light_exhaustion_proof={'blocked':True}
    sample=SimpleNamespace(action_id='current',sampled_action=(1,0,1 if blocked=='roll' else 0))
    assert not o.dispatch_prefix(sample,r['read_ended']+.001)
    assert not sent


def test_accepted_peer_intent_can_execute_between_new_policy_decisions(manager):
    r,o,sent,_=prepare(manager)
    o.begin(SimpleNamespace(action_id='g',sampled_action=(0,0,10),log_probability=-.7))
    assert not o.advance_accepted_prefix(r['read_ended'])
    delta=BLOCK_PHASES[27032000]-1/60-.2
    r['read_ended']+=delta;r['slots'][0]['sample_ended']+=delta;r['slots'][0]['animation_elapsed_seconds']+=delta
    manager.gates['actions']['guard_hold']['allowed']=True
    o.observe(r,True)
    assert not sent
    assert o.advance_accepted_prefix(r['read_ended']+.001)
    assert len(sent)==1 and sent[0].request_id=='g'


def test_prefix_keeps_closed_movement_clock_until_physical_W_is_dispatched(manager):
    from pvpbot2.defense_cadence import DefenseCadence
    r,o,sent,_=prepare(manager)
    cadence=manager.backend.cadence=DefenseCadence(.3,1.4)
    o.begin(SimpleNamespace(action_id='g',sampled_action=(0,0,10),log_probability=-.7))
    delta=BLOCK_PHASES[27032000]-1/60-.2
    r['read_ended']+=delta;r['slots'][0]['sample_ended']+=delta;r['slots'][0]['animation_elapsed_seconds']+=delta
    manager.gates['actions']['guard_hold']['allowed']=True
    cadence.consume((3,0,0),r['read_ended']-.01)
    mask=o.mask(cadence.mask(np.ones(28,bool),r['read_ended']))
    assert np.flatnonzero(mask[:9]).tolist()==[3]
    sample=SimpleNamespace(action_id='current',sampled_action=(3,0,0))
    cadence.consume(sample.sampled_action,r['read_ended'])
    assert o.dispatch_prefix(sample,r['read_ended']+.001)
    assert sent[0].direction==cadence.direction==1
    next_mask=o.mask(cadence.mask(np.ones(28,bool),r['read_ended']+.033))
    assert np.flatnonzero(next_mask[:9]).tolist()==[1]
    cadence.consume((1,0,0),r['read_ended']+.033)
