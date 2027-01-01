from copy import deepcopy
import itertools,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO
from pvpbot2.attack_facing_gate import INTRINSIC_LANDRUN_RULE,LANDING_DIRECTION_RULE,INTRINSIC_LANDRUN_IDS,LANDING_SPRINT_ENTRY_IDS
from pvpbot2.sprint_attack_gate import capture_full_tactic_sprint_attack_gate,conditional_sprint_attack_blocked
from pvpbot2.sprint_attack_distribution import SprintAttackDistribution
from pvpbot2.full_tactic_policy import FullTacticMaskablePolicy,prepare_attack_facing_rule,migrate_full_tactic_policy
from pvpbot2.animation_categories import AnimationCategoryEncoder,validate_animation_category_schema
from pvpbot2.observation_runtime import ControlObservation
from pvpbot2.model_migration import parameter_hashes,optimizer_state_hashes
from pvpbot2.frozen_inference import frozen_rollout_policy
from test_running_direction_jump_facing_v2 import proof
from tests.test_full_tactics_manager import manager,frames
from test_full_tactic_policy import source,extended_schema,ENABLED_HEAVY_SOURCE

ROOT=Path(__file__).resolve().parents[1]
DATA=json.loads((ROOT/'runs/analysis/full_tactics_001/intrinsic_landrun050_fix/actual_source.json').read_text(encoding='utf-8'))
@pytest.fixture(autouse=True)
def one_thread():torch.set_num_threads(1)

def test_real050_noSpace_Release_8818_PPO_and_runtime_all27_pairs(manager):
    from test_guard_damage042_scope import create,CONFIG
    e=next(e for e in DATA['events']if e['event']=='full_tactic_decision');at=e['sprint_proof']['validity']['now']
    raw=deepcopy(next(r for r in DATA['samples']if r['read_ended']==at))
    press=next(e for e in DATA['input_events']if e.get('event')=='key_event'and e.get('key')=='heavy'and e.get('operation')=='press')
    assert press['held_after']==['heavy','s'] and e['action']==[3,2,3] and raw['input']['held']==['s']
    m=create(manager,{**deepcopy(CONFIG),'attack_facing_rule':INTRINSIC_LANDRUN_RULE,'heavy_tap_scope':None});m.evidence_verified=True
    m.observe(raw,control_available=True);p=m.sprint_proof
    assert p['intrinsic_running_risk']and not p['observedrunning']and not p['observedsprintheld']and not p['move_cancel_ready']
    mask=m.mask(np.ones(16,bool));assert mask[15]
    sample=SimpleNamespace(action_id=e['action_id'],from_sample_id=p['sample_id'],sampled_action=(3,2,3),actual_mask=tuple(mask),log_probability=-1.)
    with pytest.raises(RuntimeError):m.record_sample(sample)
    sample.sampled_action=(5,2,3);m.record_sample(sample)
    category=m.backend.schema['prefix_schema'];keys=frozenset(raw['input']['held'])
    base=m.backend.observer.build(raw['slots'],now=at,control=ControlObservation(held_keys=keys,held_keys_observed=True,pending_observed=True,control_available=True)).policy_vector()
    tail=AnimationCategoryEncoder(validate_animation_category_schema(category)).encode(raw['slots'],now=at,self_running_attack_direction_guard=p['observedrunning'])
    vector=m.append(np.concatenate((np.asarray(base,np.float32),np.zeros(12,np.float32),tail)),raw);assert len(vector)==8818
    owner=SimpleNamespace(full_tactic_schema=m.backend.schema,animation_category_schema=category,attack_facing_rule=INTRINSIC_LANDRUN_RULE)
    FullTacticMaskablePolicy._set_sprint_attack_context(owner,torch.tensor(vector[None]))
    assert owner._sprint_attack_context['intrinsic_running_risk'].item()
    d=SprintAttackDistribution((9,3,15),attack_facing_rule=INTRINSIC_LANDRUN_RULE).proba_distribution(torch.zeros(1,27)).set_context(**owner._sprint_attack_context)
    for direction,sprint in itertools.product(range(9),range(3)):
        expected=direction not in (1,5,8)
        assert conditional_sprint_attack_blocked(p,direction,sprint)==expected
        assert d._blocked_for(torch.tensor([direction]),torch.tensor([sprint])).item()==expected
        for tactic in (2,3,4):assert (d.log_prob(torch.tensor([[direction,sprint,tactic]])).exp().item()==0)==expected
        for tactic in (5,8,11,6,7):assert d.log_prob(torch.tensor([[direction,sprint,tactic]])).exp().item()>0

@pytest.mark.parametrize('identity',sorted(INTRINSIC_LANDRUN_IDS))
@pytest.mark.parametrize('keys',[(),('s',),('s','space')])
def test_three_inherent_landrun_sources_ignore_Space_release_and_have_no_dwell(identity,keys):
    p=proof(identity,160,keys,rule=INTRINSIC_LANDRUN_RULE)
    assert p['intrinsic_running_risk']
    for direction,sprint in itertools.product(range(9),range(3)):
        assert conditional_sprint_attack_blocked(p,direction,sprint)==(direction not in (1,5,8))

@pytest.mark.parametrize('identity',sorted(LANDING_SPRINT_ENTRY_IDS-INTRINSIC_LANDRUN_IDS))
def test_other_landing_walk_fall_noSpace_remains_v3(identity):
    old=proof(identity,90,('s',),rule=LANDING_DIRECTION_RULE);new=proof(identity,90,('s',),rule=INTRINSIC_LANDRUN_RULE)
    assert not new['intrinsic_running_risk']
    for direction,sprint in itertools.product(range(9),range(3)):
        assert conditional_sprint_attack_blocked(old,direction,sprint)==conditional_sprint_attack_blocked(new,direction,sprint)

def test_previous_four049_cases_still_block_under_v4():
    from test_landing_direction_gate_v3 import DATA as D
    for e in (e for e in D['events']if e['event']=='full_tactic_decision'):
        at=e['sprint_proof']['validity']['now'];r=next(r for r in D['samples']if r['read_ended']==at)
        p=capture_full_tactic_sprint_attack_gate(r,now=at,held_keys=r['input']['held'],w_held_duration_s=0,facing_rule=INTRINSIC_LANDRUN_RULE)
        assert conditional_sprint_attack_blocked(p,*e['action'][:2])
        assert not conditional_sprint_attack_blocked(p,5,2)

def test_oldv3_noSpace_support_unchanged_and_true_jump_still20():
    old=proof(10202126,90,('s',),rule=LANDING_DIRECTION_RULE)
    assert not conditional_sprint_attack_blocked(old,3,2)
    for angle,blocked in ((19,False),(21,True)):
        p=proof(10202030,angle,('s',),rule=INTRINSIC_LANDRUN_RULE)
        assert conditional_sprint_attack_blocked(p,3,2)==blocked

def test_intrinsic_context_entropy_gradient_and_jump_priority_exact():
    logits=torch.linspace(-1,1,81).reshape(3,27).requires_grad_()
    d=SprintAttackDistribution((9,3,15),attack_facing_rule=INTRINSIC_LANDRUN_RULE).proba_distribution(logits).set_context(
        running=[False]*3,locomotion=[True]*3,sprint_held=[False]*3,intrinsic_running_risk=[True,True,False],
        jumping=[False,True,False],jumping_aligned=[False,True,False])
    probs=torch.stack([d.log_prob(torch.tensor([a]*3)).exp()for a in itertools.product(range(9),range(3),range(15))],1)
    torch.testing.assert_close(probs.sum(1),torch.ones(3));h=-(probs*probs.clamp_min(1e-30).log()).sum(1)
    torch.testing.assert_close(d.entropy(),h)
    torch.testing.assert_close(torch.autograd.grad(d.entropy().sum(),logits,retain_graph=True)[0],torch.autograd.grad(h.sum(),logits)[0],atol=1e-6,rtol=1e-5)

def test_explicit_v3_v4_synthetic_save_CPU_clone_parameters_unchanged(source,tmp_path):
    migrate_full_tactic_policy(source,observation_schema=extended_schema(source),source_action_semantics=ENABLED_HEAVY_SOURCE)
    prepare_attack_facing_rule(source,LANDING_DIRECTION_RULE,migrate=True)
    with pytest.raises(ValueError,match='explicit'):prepare_attack_facing_rule(source,INTRINSIC_LANDRUN_RULE)
    params,adam=parameter_hashes(source),optimizer_state_hashes(source)
    t=prepare_attack_facing_rule(source,INTRINSIC_LANDRUN_RULE,migrate=True)
    assert t['from_rule']==LANDING_DIRECTION_RULE and t['to_rule']==INTRINSIC_LANDRUN_RULE
    assert parameter_hashes(source)==params and optimizer_state_hashes(source)==adam
    obs=torch.zeros((1,source.observation_space.shape[0]));act=torch.tensor([[5,2,3]]);mask=np.ones((1,27),bool)
    expected=source.policy.evaluate_actions(obs,act,action_masks=mask)
    source.save(tmp_path/'synthetic_v4');loaded=MaskablePPO.load(tmp_path/'synthetic_v4',env=None,device='cpu')
    frozen,_=frozen_rollout_policy(loaded,device='cpu')
    for p in (loaded.policy,frozen):
        assert p.attack_facing_rule==INTRINSIC_LANDRUN_RULE
        for a,b in zip(expected,p.evaluate_actions(obs,act,action_masks=mask)):torch.testing.assert_close(a,b,rtol=0,atol=0)
