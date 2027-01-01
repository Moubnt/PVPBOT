"""Finite Guard receipts must settle only the owning reset, before normal gating."""
from copy import deepcopy
from types import SimpleNamespace as NS

import pytest

from pvpbot2.full_pvp_env import FullPVPBackend
from pvpbot2.full_tactic_contract import FullTacticTracker, TACTICS
from pvpbot2.full_tactics import FullTactics
from pvpbot2.guard_reset_execution import VERSION, OPTION_VERSION, observation
from pvpbot2.guard_reset_option import GuardResetOption, INTENT_VERSION


def slot(now, animation, elapsed):
    return dict(local_id=47, valid=True, hp=2100, sample_ended=now-.001,
                animation_clock_observed=True, animation_internal_id=animation,
                animation_elapsed_seconds=elapsed, animation_duration_seconds=2.,
                animation_speed=1., read_errors={})


def setup_reset(version=2227, status='guard_observed'):
    # Running heavy -> sampled reset -> sub-frame Guard -> Light. Values
    # mirror the order in human2226_normal_a2226 #3047..3050, without live files.
    b=FullPVPBackend.__new__(FullPVPBackend)
    b.policy_version=version
    b._learner_recovery=None
    b._tail_active=False
    events=[]
    b.emit=lambda ev,**kw:events.append((ev,kw))
    m=FullTactics.__new__(FullTactics)
    m.backend=b
    m.tracker=FullTacticTracker({10:dict(family=[10019000,10019001])},timeout_s=2.)
    m.tracker.submit('guard510',10,slot(10.,27032210,1.065),10.,submitted_at=10.015)
    origin=dict(actor_id=47,source_animation_id=27032210,source_started_at=8.934,
                guard_request_id='guard510')
    m.guard_reset_option=GuardResetOption(m,version=INTENT_VERSION)
    m.guard_reset_option.active=dict(origin,light_request_id='light539',
                                    guard_dispatched=True,guard_dispatched_at=10.015)
    upper=dict(animation_id=10019000,elapsed_seconds=0.,duration_seconds=.533)
    raw=dict(read_ended=10.079,sequence=3049,external_gap=False,
             slots=[dict(slot(10.079,10020210,0.),animation_clock_companion=upper),slot(10.079,0,0.)],
             input=dict(enabled=True,held=['guard','space','light','w'],
                        pending={'light':'light539'},held_tactics={'guard':'guard510'}))
    proof=observation(raw,10.079,True,finite_option=True)
    assert proof['kind']=='guard'
    receipt=dict(version=VERSION,status=status,guard_observed=True,guard_receipt=proof,
        request_id='light539',monotonic=10.080,
        source=dict(origin,version=OPTION_VERSION,sequence=3048,sampled_at=10.033))
    row=dict(sequence=3050,read_ended=10.100,slots=[slot(10.1,27032000,0.),slot(10.1,0,0.)],
             input=dict(enabled=True,held=['space','w'],pending={},held_tactics={}))
    b.local=NS(row=row,runtime=NS(observe_guard_reset_source=lambda *a,**k:None,
           drain_guard_reset_results=lambda **k:[receipt],snapshot=lambda:row['input']))
    return b,m,row,receipt,events


@pytest.mark.parametrize('status',['guard_observed','completed'])
def test_finite_guard_observed_between_policy_frames_confirms_only_once(status):
    b,m,row,r,events=setup_reset(status=status)
    original=deepcopy(row),deepcopy(r)
    b._observe_guard_reset_execution(row,m)
    b._observe_guard_reset_execution(row,m)
    assert m.tracker.pending_tactic is None
    assert (m.guard_reset_option.active is None)==(status=='completed')
    e,=[x['record'] for name,x in events if name=='full_tactic_confirmation']
    assert e['event']=='physical_request_confirmed' and e['action_id']=='guard510'
    assert e['observed_at']==10.079 and e['received_at']==row['read_ended']
    assert e['result_clock']['animation_id']==10019000
    assert e['does_not_claim_followup_light'] and not e['policy_observation_added']
    assert (row,r)==original


@pytest.mark.parametrize('version',[2223,2225,2226,2228,None])
def test_other_versions_retain_the_original_contract(version):
    b,m,row,_,_=setup_reset(version)
    b._observe_guard_reset_execution(row,m)
    assert m.tracker.pending_tactic==10


@pytest.mark.parametrize('defect',[
    'no_observed_guard','no_proof','no_owner','other_light','other_guard','other_actor',
    'other_dispatch','wrong_body','missing_layer','made_up_phase','unknown_source','missing_raw',
    'future_read','future_receipt','stale_source','before_source','stale_sequence','gap',
    'disabled','disabled_at_proof','recovery','interrupted','expired','pending_different_owner',
])
def test_missing_invalid_or_foreign_evidence_never_retires_guard(defect):
    b,m,row,r,events=setup_reset()
    proof=r['guard_receipt']
    raw=proof['observed_row']
    option=m.guard_reset_option
    if defect=='no_observed_guard':r['guard_observed']=False
    elif defect=='no_proof':r['guard_receipt']=None
    elif defect=='no_owner':option.active=None
    elif defect=='other_light':r['request_id']='another'
    elif defect=='other_guard':r['source']['guard_request_id']='another'
    elif defect=='other_actor':row['slots'][0]['local_id']+=1
    elif defect=='other_dispatch':option.active['guard_dispatched_at']-=.001
    elif defect=='wrong_body':proof['clock']['animation_id']=0
    elif defect=='missing_layer':raw['slots'][0]['animation_clock_companion']=None
    elif defect=='made_up_phase':proof['guard_clock']['elapsed_seconds']=.123
    elif defect=='unknown_source':r['source']['version']='unknown'
    elif defect=='missing_raw':del proof['observed_row']
    elif defect=='future_read':proof['sampled_at']=11.
    elif defect=='future_receipt':r['monotonic']=11.
    elif defect=='stale_source':r['source']['sampled_at']=10.
    elif defect=='before_source':r['source']['sampled_at']=10.081
    elif defect=='stale_sequence':r['source']['sequence']=3060
    elif defect=='gap':row['external_gap']=True
    elif defect=='disabled':row['input']['enabled']=False
    elif defect=='disabled_at_proof':raw['input']['enabled']=False
    elif defect=='recovery':b._learner_recovery=object()
    elif defect=='interrupted':option.active['guard_dispatched']=False
    elif defect=='expired':m.tracker._pending['deadline_at']=10.078
    elif defect=='pending_different_owner':raw['input']['held_tactics']['guard']='other'
    before=m.tracker.snapshot()
    b._observe_guard_reset_execution(row,m)
    assert m.tracker.snapshot()==before
    assert all(name!='full_tactic_confirmation' for name,_ in events)


@pytest.mark.parametrize('block',['open','enemy','timing','cancel','stamina','input','light','flask','active_pulse'])
def test_finite_reset_does_not_bypass_mechanical_eligibility(block):
    b,m,row,_,_=setup_reset(status='completed')
    b._observe_guard_reset_execution(row,m)
    assert m.tracker.pending_tactic is None
    b._poll_start_commit=b._remote_notice=lambda:None
    b.full_tactic_manager=m
    b.full_tactics=b.roll_attack_animation_gate=b.roll_timing_gate=True
    b._roll_gate_evidence={'allowed':block!='enemy'}
    b._roll_timing_proof={'allowed':block!='timing'}
    b._remote_bullet_proof=None
    b._roll_input_commitment=None
    b._action_window_proof={'roll':{'allowed':block!='cancel'}}
    b._light_exhaustion_proof=dict(stamina_raw=0 if block=='stamina' else 120,reliable=True)
    b.roll_primitive=NS(snapshot=lambda:{'deadline':float('inf') if block=='active_pulse' else None})
    b.tactic_confirmation=NS(pending_tactic=2 if block=='light' else None)
    if block=='input':row['input']['pending']['space']='other'
    m.control_available=True
    m.row=row
    m.guard_active=False
    m.guard_pending_independence_version=None
    m.gates={'actions':{t:{'allowed':False} for t in TACTICS}}
    m.sprint_proof={'attackblocked':False}
    m.exhausted_roll_gate_version='enabled'
    m.heavy_tap_scope=m.skill_buff_refresh_gate_version=m.curriculum_tactic_scope=None
    m.tactic_count=16
    m.resource_tactics=True
    m.fp_resource_gate=lambda:dict(skill_allowed=True,flask_allowed=False)
    m.effective_slot=row['slots'][0]
    m.config={}
    m.flask_pending={} if block=='flask' else None
    assert bool(b.action_masks()[13])==(block=='open')
