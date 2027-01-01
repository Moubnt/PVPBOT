from copy import deepcopy
import itertools
import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO

from pvpbot2.attack_facing_gate import DEFAULT_RULE,FORWARD_DIRECTION_RULE,normalize_rule
from pvpbot2.sprint_attack_gate import capture_full_tactic_sprint_attack_gate,conditional_sprint_attack_blocked
from pvpbot2.sprint_attack_distribution import SprintAttackDistribution,sprint_attack_observation_layout
from pvpbot2.full_tactic_policy import prepare_attack_facing_rule,migrate_full_tactic_policy
from pvpbot2.model_migration import parameter_hashes,optimizer_state_hashes
from pvpbot2.checkpoint import capture_rng_state
from pvpbot2.frozen_inference import frozen_rollout_policy
from test_attack_facing_rule import row
from test_sprint_attack_distribution import _observation
from test_full_tactic_policy import source,extended_schema,ENABLED_HEAVY_SOURCE
from tests.test_full_tactics_manager import manager,frames

@pytest.fixture(autouse=True)
def one_thread():torch.set_num_threads(1)

def proof(identity=10020210,angle=90,keys=('a','space'),guard=False,move=False,rule=FORWARD_DIRECTION_RULE):
    p=capture_full_tactic_sprint_attack_gate(row(angle,identity),now=10.01,held_keys=keys,
        w_held_duration_s=0,guard_reset_attack_ready=guard,facing_rule=rule)
    p['move_cancel_ready']=move
    return p

def dist(p):
    f=p['facing'];g=p.get('guard_reset_attack_ready',False)
    return SprintAttackDistribution((9,3,15),attack_facing_rule=f['rule']).proba_distribution(torch.zeros(1,27)).set_context(
        running=[p['observedrunning']],locomotion=[p['observedlocomotion']and not g],sprint_held=[p['observedsprintheld']],
        standing_neutral=[p['observedstandingneutral']],move_cancel_ready=[p.get('move_cancel_ready',False)and not g],
        jumping=[p['observedjump']],running_aligned=[f['running_aligned']],jumping_aligned=[f['jumping_aligned']])

@pytest.mark.parametrize('identity,angle,keys,guard,move',[
    (10020210,160,('a','space'),False,False),(10020110,90,('a','space'),False,False),
    (10020110,90,('a',),False,False),(10320111,160,('s','space'),False,False),
    (27111,90,('s','space'),False,True),(27111,90,('s','space'),False,False),
    (10020113,90,('d','guard','space'),True,True),(10000000,90,('space',),False,False),
    (10202030,20,('s','space'),False,True),(10202030,20.01,('w','space'),False,False),
    (27033250,0,('s','space'),False,True),(5001,90,('s','space'),False,False)])
def test_all_pairs_match_environment_and_jumping_never_gets_running_direction_gate(identity,angle,keys,guard,move):
    p=proof(identity,angle,keys,guard,move);d=dist(p)
    for direction,sprint in itertools.product(range(9),range(3)):
        blocked=conditional_sprint_attack_blocked(p,direction,sprint)
        assert d._blocked_for(torch.tensor([direction]),torch.tensor([sprint])).item()==blocked
        for tactic in (2,3,4):assert (d.log_prob(torch.tensor([[direction,sprint,tactic]])).exp().item()==0)==blocked
        for tactic in (0,1,5,6,7,8,9,10,11,12,13,14):assert d.log_prob(torch.tensor([[direction,sprint,tactic]])).exp().item()>0
        if p['observedjump']:assert blocked==(angle>20)

def test_same_step_A_to_WA_allowed_without_actualRUN_W_dwell_or_angle():
    p=proof(10020110,160,('a','space'))
    assert not p['observedrunning']and not p['w_held_100ms']and not p['attackblocked']
    for direction in (1,5,8):assert not conditional_sprint_attack_blocked(p,direction,0)
    for direction in (0,2,3,4,6,7):assert conditional_sprint_attack_blocked(p,direction,0)
    # Unknown geometry is irrelevant to running direction; Jump remains strict.
    p['facing'].update(valid=False,jumping_aligned=False,running_aligned=False)
    assert not conditional_sprint_attack_blocked(p,5,0)

@pytest.mark.parametrize('index',[0,1])
def test_actual048_S_SD_rejected_but_same_source_WA_not_globally_masked(manager,index):
    from test_guard_damage042_scope import create,CONFIG
    path=Path(__file__).resolve().parents[1]/'runs/analysis/full_tactics_001/running_light048_crooked_audit/selected_raw.json'
    data=json.loads(path.read_text(encoding='utf-8'));c=data['confirmations'][index]
    r=deepcopy(next(r for r in data['learner/samples.jsonl']if abs(r['read_ended']-c['source_at'])<1e-8))
    m=create(manager,{**deepcopy(CONFIG),'attack_facing_rule':FORWARD_DIRECTION_RULE,'heavy_tap_scope':None});m.evidence_verified=True
    m.observe(r,control_available=True)
    direction=(3,7)[index]
    assert conditional_sprint_attack_blocked(m.sprint_proof,direction,0)
    assert not conditional_sprint_attack_blocked(m.sprint_proof,5,0)
    assert not m.sprint_proof['attackblocked'] # all-direction mask must not veto A/S -> WA
    mask=m.mask(np.ones(16,bool));assert mask[14]
    sample=SimpleNamespace(action_id=c['action_id'],from_sample_id=m.sprint_proof['sample_id'],
        sampled_action=(direction,0,2),actual_mask=tuple(mask),log_probability=-1.)
    with pytest.raises(RuntimeError):m.record_sample(sample)
    sample.sampled_action=(5,0,2);m.record_sample(sample)
    assert m.backend.events[-1]['conditional_tactic_mask'][2]

def test_v1_heading_and_legacy_W100_remain_distinct():
    v1=proof(10020210,90,('w','space'),rule=DEFAULT_RULE)
    assert conditional_sprint_attack_blocked(v1,5,0)
    assert not conditional_sprint_attack_blocked(proof(),5,0)
    old=capture_full_tactic_sprint_attack_gate(row(0),now=10.01,held_keys=('w','space'),w_held_duration_s=.2)
    assert not conditional_sprint_attack_blocked(old,1,0)
    assert conditional_sprint_attack_blocked(old,5,0)

@pytest.mark.parametrize('jump,aligned,neutral',[(False,False,False),(False,False,True),(True,True,False),(True,False,False)])
def test_exact_joint_entropy_mode_and_gradients(jump,aligned,neutral):
    logits=torch.linspace(-1,1,27)[None].requires_grad_()
    d=SprintAttackDistribution((9,3,15),attack_facing_rule=FORWARD_DIRECTION_RULE).proba_distribution(logits).set_context(
        running=[False],locomotion=[True],sprint_held=[False],standing_neutral=[neutral],
        move_cancel_ready=[True],jumping=[jump],jumping_aligned=[aligned])
    joint=torch.stack([d.log_prob(torch.tensor([a])).exp()for a in itertools.product(range(9),range(3),range(15))],1)
    torch.testing.assert_close(joint.sum(1),torch.ones(1))
    h=-(joint*joint.clamp_min(1e-30).log()).sum(1)
    torch.testing.assert_close(d.entropy(),h)
    torch.testing.assert_close(torch.autograd.grad(d.entropy().sum(),logits,retain_graph=True)[0],torch.autograd.grad(h.sum(),logits)[0],atol=1e-6,rtol=1e-5)
    mode=d.mode();assert (mode[:,0]*45+mode[:,1]*15+mode[:,2]).item()==joint.argmax(1).item()

def test_v1_to_v2_explicit_migration_save_CPU_restore_no_parameter_change(source,tmp_path):
    migrate_full_tactic_policy(source,observation_schema=extended_schema(source),source_action_semantics=ENABLED_HEAVY_SOURCE)
    prepare_attack_facing_rule(source,DEFAULT_RULE,migrate=True)
    with pytest.raises(ValueError,match='explicit'):prepare_attack_facing_rule(source,FORWARD_DIRECTION_RULE)
    params,adam=parameter_hashes(source),optimizer_state_hashes(source);rng=capture_rng_state()
    source.rollout_buffer.pos=4;source.rollout_buffer.full=True
    manifest=prepare_attack_facing_rule(source,FORWARD_DIRECTION_RULE,migrate=True)
    after=capture_rng_state()
    assert manifest['from_rule']==DEFAULT_RULE and manifest['to_rule']==FORWARD_DIRECTION_RULE
    assert params==parameter_hashes(source)and adam==optimizer_state_hashes(source)
    assert rng['python']==after['python']and pickle.dumps(rng['numpy'])==pickle.dumps(after['numpy'])and torch.equal(rng['torch_cpu'],after['torch_cpu'])
    assert source.rollout_buffer.pos==0 and not source.rollout_buffer.full
    layout=sprint_attack_observation_layout(source.policy.animation_category_schema)
    obs=torch.cat((_observation(layout,token=4,sprint=True,running=False),torch.zeros(1,4)),1)
    obs[:,layout['indices']['held_a']]=1 # no facing info and no W dwell; same-step WA permitted
    action=torch.tensor([[5,0,3]]);mask=np.ones((1,27),bool)
    expected=source.policy.evaluate_actions(obs,action,action_masks=mask)
    assert expected[1].exp().item()>0
    source.save(tmp_path/'synthetic_v2');loaded=MaskablePPO.load(tmp_path/'synthetic_v2',device='cpu',env=None)
    frozen,_=frozen_rollout_policy(loaded,device='cpu')
    for p in (loaded.policy,frozen):
        assert p.attack_facing_rule==FORWARD_DIRECTION_RULE
        actual=p.evaluate_actions(obs,action,action_masks=mask)
        for a,b in zip(actual,expected):torch.testing.assert_close(a,b,rtol=0,atol=0)
    assert parameter_hashes(loaded)==params and optimizer_state_hashes(loaded)==adam
    assert prepare_attack_facing_rule(loaded,FORWARD_DIRECTION_RULE)is None
