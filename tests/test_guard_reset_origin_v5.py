from copy import deepcopy
import itertools,json,pickle
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO

from pvpbot2.attack_facing_gate import GUARD_ORIGIN_RULE,INTRINSIC_LANDRUN_RULE
from pvpbot2.heavy_tap_scope import HEAVY_TAP_SCOPE
from pvpbot2.full_tactic_policy import (FullTacticMaskablePolicy,prepare_attack_facing_rule,
    prepare_heavy_tap_scope,migrate_full_tactic_policy,make_full_tactic_schema)
from pvpbot2.sprint_attack_distribution import SprintAttackDistribution
from pvpbot2.sprint_attack_gate import conditional_sprint_attack_blocked
from pvpbot2.model_migration import parameter_hashes,optimizer_state_hashes
from pvpbot2.checkpoint import capture_rng_state
from pvpbot2.frozen_inference import frozen_rollout_policy
from tests.test_full_tactics_manager import manager,frames
from test_guard_damage042_scope import create,CONFIG
from test_full_tactic_policy import source,ENABLED_HEAVY_SOURCE
from test_heavy_tap_scope_v2 import vector_for

ROOT=Path(__file__).resolve().parents[1]
FAILED=json.loads((ROOT/'runs/analysis/full_tactics_001/guard_reset052_chain_fix/selected_raw.json').read_text(encoding='utf-8'))
POSITIVE=json.loads((ROOT/'runs/analysis/full_tactics_001/guard_walk_reset042_audit/real042_rows.json').read_text(encoding='utf-8'))
REQUESTS=json.loads((ROOT/'runs/live/full_tactics_guard_d_space_probe_042/probe_result.json').read_text(encoding='utf-8'))['cases'][0]['requests']

@pytest.fixture(autouse=True)
def one_thread():torch.set_num_threads(1)

def make(base,rule=GUARD_ORIGIN_RULE):
    m=create(base,{**deepcopy(CONFIG),'attack_facing_rule':rule,'heavy_tap_scope':HEAVY_TAP_SCOPE})
    m.evidence_verified=True
    return m

def source_row(seq):return deepcopy(next(r for r in FAILED['samples']if r['sequence']==seq))

def positive_row(seq):
    r=deepcopy(next(r for r in POSITIVE if r['sequence']==seq));r['mode']='combat';return r

def positive_start(m):
    first=positive_row(241);m.observe(first,control_available=True)
    req=next(r for r in REQUESTS if r['source_sequence']==241)
    assert first['slots'][0]['animation_internal_id']==27032000
    assert first['slots'][0]['animation_elapsed_seconds']<22/30
    assert m.gates['actions']['guard_hold']['allowed']
    m.submit(SimpleNamespace(action_id=req['request_id'],sampled_action=req['action']),req['at'])
    assert m.guard_reset_origin and not m.guard_reset_origin['entered_guard']

def dist(m,row,mask):
    vector=vector_for(m,row);assert [len(vector)]==list(m.backend.schema["flat_shape"])
    owner=SimpleNamespace(full_tactic_schema=m.backend.schema,
        animation_category_schema=m.backend.schema['prefix_schema'],attack_facing_rule=m.attack_facing_rule)
    FullTacticMaskablePolicy._set_sprint_attack_context(owner,torch.tensor(vector[None]))
    dims=tuple(m.backend.schema["action_dimensions"])
    assert dims[:2]==(9,3) and sum(dims)==len(mask)
    d=SprintAttackDistribution(dims,attack_facing_rule=m.attack_facing_rule,heavy_tap_scope=HEAVY_TAP_SCOPE)
    d.proba_distribution(torch.zeros(1,sum(dims))).set_context(**owner._sprint_attack_context);d.apply_masking(mask[None])
    return d

def test_actual052_RUN_Guard_release_rehold_cannot_create_reset_certificate(manager):
    old=make(manager,INTRINSIC_LANDRUN_RULE);new=make(manager)
    actions={e['sprint_proof']['sample_id'].rsplit(':',1)[-1]:e for e in FAILED['events']
        if e.get('event')=='full_tactic_decision'and e['action'][2]in(9,10)}
    for row in FAILED['samples']:
        if row['sequence']>27650:break
        for m in (old,new):m.observe(deepcopy(row),control_available=True)
        event=actions.get(str(row['sequence']))
        if event:
            for m in (old,new):m.submit(SimpleNamespace(action_id=event['action_id'],sampled_action=event['action']),event['at'])
    row=source_row(27650)
    assert old.guard_reset_ready and not new.guard_reset_ready
    assert new.guard_reset_origin is None and new.sprint_proof['unverified_Guard_running_risk']
    assert new.guard_active and not new.sprint_proof['observedrunning']
    assert row['slots'][0]['animation_a']==10019002 and row['slots'][0]['animation_b']==10019001
    assert set(row['input']['held'])=={'space','guard'}
    event=next(e for e in FAILED['events']if e.get('action_id','').endswith(':a287')and e['event']=='full_tactic_decision')
    mask=new.mask(event['actual_mask'][:16]);d=dist(new,row,mask)
    assert not conditional_sprint_attack_blocked(old.sprint_proof,0,2)
    sample=SimpleNamespace(from_sample_id=new.sprint_proof['sample_id'],sampled_action=(0,2,2),
        action_id=event['action_id'],actual_mask=tuple(mask),log_probability=-1.)
    with pytest.raises(RuntimeError):new.record_sample(sample)
    for direction,sprint in itertools.product(range(9),range(3)):
        blocked=conditional_sprint_attack_blocked(new.sprint_proof,direction,sprint)
        # Original turn mask permits onlyNone here, but joint gate itself must
        # still have exactly the same safe directional support as runtime.
        assert d._blocked_for(torch.tensor([direction]),torch.tensor([sprint])).item()==blocked
        assert blocked==(direction not in(1,5,8))
    assert d.log_prob(torch.tensor([[0,2,2]])).exp().item()==0

def test_actual042_early_Block_request_and_first_observed_Guard_allow_fast_Light(manager):
    m=make(manager);positive_start(m)
    row=positive_row(242);m.observe(row,control_available=True)
    assert m.guard_reset_origin['entered_guard'] and m.guard_reset_ready
    assert m.guard_reset_origin['source_clock']['elapsed_s']<22/30
    mask=m.mask(np.ones(16,bool));assert mask[14]and mask[12]
    d=dist(m,row,mask)
    req=next(r for r in REQUESTS if r['source_sequence']==242)
    assert req['action']==[4,0,2]  # Actual D+Space mechanical chain, no new W prerequisite.
    sample=SimpleNamespace(action_id=req['request_id'],from_sample_id=m.sprint_proof['sample_id'],
        sampled_action=req['action'],actual_mask=tuple(mask),log_probability=-1.)
    m.record_sample(sample)
    assert d.log_prob(torch.tensor([req['action']])).exp().item()>0
    for direction,sprint in itertools.product(range(9),range(3)):
        assert not conditional_sprint_attack_blocked(m.sprint_proof,direction,sprint)
        assert not d._blocked_for(torch.tensor([direction]),torch.tensor([sprint])).item()
    assert positive_row(243)['slots'][0]['animation_internal_id']==27032000
    m.observe(positive_row(243),control_available=True)
    assert m.guard_reset_origin is None

@pytest.mark.parametrize('change',['RUN_under_Guard','nonGuard_walk','gap','actor_changed','unknown_clock','phase_restart'])
def test_verified_origin_invalidated_by_real_discontinuity_not_a_timer(manager,change):
    m=make(manager);positive_start(m);row=positive_row(242)
    if change=='RUN_under_Guard':row['slots'][0]['animation_internal_id']=10020210
    elif change=='nonGuard_walk':row['slots'][0]['animation_clock_companion']=None
    elif change=='gap':row['external_gap']=True
    elif change=='actor_changed':row['slots'][0]['local_id']+=9
    elif change=='unknown_clock':row['slots'][0]['animation_clock_observed']=False
    elif change=='phase_restart':
        row['slots'][0].update(animation_internal_id=27032000,animation_clock_companion=None,animation_elapsed_seconds=0.)
    m.observe(row,control_available=True)
    assert m.guard_reset_origin is None and not m.guard_reset_ready

def test_v4_scope_and_true_idle_remain_compatible(manager):
    row=positive_row(242)
    old=make(manager,INTRINSIC_LANDRUN_RULE);old.observe(row,control_available=True)
    assert old.guard_reset_ready  # Historicalv4 did not require a recorded origin.
    new=make(manager);idle=source_row(27650)
    idle['slots'][0].update(animation_internal_id=10000000,animation_a=10000000,animation_b=10000000)
    idle['input']['held']=['space'];new.observe(idle,control_available=True)
    assert not new.guard_active and not conditional_sprint_attack_blocked(new.sprint_proof,0,2)

def test_unproven_standing_Guard_without_Space_keeps_None_Light_unless_Hold(manager):
    m=make(manager);row=source_row(27650);row['input']['held']=['guard']
    m.observe(row,control_available=True);mask=m.mask(np.ones(16,bool));d=dist(m,row,mask)
    assert m.guard_active and not m.guard_reset_ready and not m.sprint_proof['intrinsic_running_risk']
    for direction,sprint in itertools.product(range(9),range(3)):
        expected=sprint==1 and direction not in(1,5,8)
        assert conditional_sprint_attack_blocked(m.sprint_proof,direction,sprint)==expected
        assert d._blocked_for(torch.tensor([direction]),torch.tensor([sprint])).item()==expected
    for sprint in (0,2):
        assert d.log_prob(torch.tensor([[0,sprint,2]])).exp().item()>0

def test_explicit_v4_v5_migration_preserves_heavy_scope_parameters_and_CPU(source,tmp_path):
    schema=make_full_tactic_schema(source.policy.animation_category_schema,
        ['self_w_held_100ms','self_guard_active','self_guard_reset_attack_ready'])
    migrate_full_tactic_policy(source,observation_schema=schema,source_action_semantics=ENABLED_HEAVY_SOURCE)
    prepare_attack_facing_rule(source,INTRINSIC_LANDRUN_RULE,migrate=True)
    prepare_heavy_tap_scope(source,HEAVY_TAP_SCOPE,migrate=True)
    hashes=parameter_hashes(source),optimizer_state_hashes(source);rng=capture_rng_state()
    with pytest.raises(ValueError,match='explicit'):prepare_attack_facing_rule(source,GUARD_ORIGIN_RULE)
    migration=prepare_attack_facing_rule(source,GUARD_ORIGIN_RULE,migrate=True)
    assert migration['from_rule']==INTRINSIC_LANDRUN_RULE and migration['to_rule']==GUARD_ORIGIN_RULE
    assert source.policy.heavy_tap_scope==HEAVY_TAP_SCOPE and source.action_space.nvec.tolist()==[9,3,15]
    assert hashes==(parameter_hashes(source),optimizer_state_hashes(source))
    after=capture_rng_state();assert after['python']==rng['python']
    assert pickle.dumps(after['numpy'])==pickle.dumps(rng['numpy'])and torch.equal(after['torch_cpu'],rng['torch_cpu'])
    obs=torch.zeros(1,source.observation_space.shape[0]);obs[0,8434]=1 # Guard active, originreadyfalse.
    mask=np.ones((1,27),bool);mask[:,[15,16,17]]=False
    source.policy.get_distribution(obs,action_masks=mask)
    index=source.policy._full_tactic_sprint_layout['indices']
    obs[0,index['held_space']]=1.;obs[0,index['held_keys_observed']]=1.
    expected=source.policy.evaluate_actions(obs,torch.tensor([[1,0,2]]),action_masks=mask)
    source.save(tmp_path/'synthetic_v5');loaded=MaskablePPO.load(tmp_path/'synthetic_v5',env=None,device='cpu')
    frozen,_=frozen_rollout_policy(loaded,device='cpu')
    for policy in (loaded.policy,frozen):
        assert policy.attack_facing_rule==GUARD_ORIGIN_RULE and policy.heavy_tap_scope==HEAVY_TAP_SCOPE
        d=policy.get_distribution(obs,action_masks=mask)
        assert d.log_prob(torch.tensor([[0,2,2]])).exp().item()==0
        assert d.log_prob(torch.tensor([[1,0,2]])).exp().item()>0
        for a,b in zip(expected,policy.evaluate_actions(obs,torch.tensor([[1,0,2]]),action_masks=mask)):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
