from copy import deepcopy
import itertools
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO
from pvpbot2.attack_facing_gate import (LANDING_DIRECTION_RULE,FORWARD_DIRECTION_RULE,DEFAULT_RULE,
    LANDING_SPRINT_ENTRY_IDS,AIRBORNE_SOURCE_IDS_V3,WEAPON_ATTACK_LANDING_IDS)
from pvpbot2.sprint_attack_gate import capture_full_tactic_sprint_attack_gate,conditional_sprint_attack_blocked,move_cancel_observation
from pvpbot2.sprint_attack_distribution import SprintAttackDistribution
from pvpbot2.full_tactic_policy import FullTacticMaskablePolicy,prepare_attack_facing_rule,migrate_full_tactic_policy
from pvpbot2.animation_categories import AnimationCategoryEncoder,validate_animation_category_schema
from pvpbot2.observation_runtime import ControlObservation
from pvpbot2.model_migration import parameter_hashes,optimizer_state_hashes
from pvpbot2.frozen_inference import frozen_rollout_policy
from test_running_direction_jump_facing_v2 import proof,dist
from test_attack_facing_rule import row
from tests.test_full_tactics_manager import manager,frames
from test_full_tactic_policy import source,extended_schema,ENABLED_HEAVY_SOURCE

ROOT=Path(__file__).resolve().parents[1]
DATA=json.loads((ROOT/'runs/analysis/full_tactics_001/jump_landing_direction049_fix/actual_sources.json').read_text(encoding='utf-8'))
DECISIONS=[e for e in DATA['events']if e['event']=='full_tactic_decision']

@pytest.fixture(autouse=True)
def one_thread():torch.set_num_threads(1)

@pytest.mark.parametrize('index',range(4))
def test_four_real049_press_sources_rejected_and_same_step_WA_kept(manager,index):
    from test_guard_damage042_scope import create,CONFIG
    e=DECISIONS[index];at=e['sprint_proof']['validity']['now']
    raw=deepcopy(next(r for r in DATA['samples']if r['read_ended']==at))
    assert not e['conditional_attack_blocked']
    m=create(manager,{**deepcopy(CONFIG),'attack_facing_rule':LANDING_DIRECTION_RULE,'heavy_tap_scope':None});m.evidence_verified=True
    m.observe(raw,control_available=True)
    p=m.sprint_proof;assert p['observed_landing_sprint_entry']and not p['observedjump']and not p['move_cancel_ready']
    assert conditional_sprint_attack_blocked(p,*e['action'][:2])
    assert not conditional_sprint_attack_blocked(p,5,1)
    assert m._candidate('heavy')[0]==0 # removed false jump33230 claim
    assert m.mask(np.ones(16,bool))[15] # source SA/S/A cannot block every future direction
    sample=SimpleNamespace(action_id=e['action_id'],from_sample_id=p['sample_id'],sampled_action=e['action'],actual_mask=tuple(m.mask(np.ones(16,bool))),log_probability=-1.)
    with pytest.raises(RuntimeError):m.record_sample(sample)
    sample.sampled_action=(5,0,3);m.record_sample(sample)
    category=m.backend.schema['prefix_schema'];keys=frozenset(raw['input']['held'])
    base=m.backend.observer.build(raw['slots'],now=at,control=ControlObservation(held_keys=keys,
        held_keys_observed=True,pending_observed=True,control_available=True)).policy_vector()
    tail=AnimationCategoryEncoder(validate_animation_category_schema(category)).encode(raw['slots'],now=at,
        self_running_attack_direction_guard=p['observedrunning'])
    prefix=np.concatenate((np.asarray(base,np.float32),np.zeros(12,np.float32),tail));obs=m.append(prefix,raw)
    assert len(obs)==8818
    owner=SimpleNamespace(full_tactic_schema=m.backend.schema,animation_category_schema=category,attack_facing_rule=LANDING_DIRECTION_RULE)
    FullTacticMaskablePolicy._set_sprint_attack_context(owner,torch.tensor(obs[None]))
    d=SprintAttackDistribution((9,3,15),attack_facing_rule=LANDING_DIRECTION_RULE).proba_distribution(torch.zeros(1,27)).set_context(**owner._sprint_attack_context)
    for direction,sprint in itertools.product(range(9),range(3)):
        assert d._blocked_for(torch.tensor([direction]),torch.tensor([sprint])).item()==conditional_sprint_attack_blocked(p,direction,sprint)

@pytest.mark.parametrize('identity',sorted(LANDING_SPRINT_ENTRY_IDS))
def test_finite_landing_group_same_step_Hold_and_forward_without_angle(identity):
    p=proof(identity,160,('a',),rule=LANDING_DIRECTION_RULE)
    assert p['observed_landing_sprint_entry']and not p['observedjump']
    for direction,sprint in itertools.product(range(9),range(3)):
        assert conditional_sprint_attack_blocked(p,direction,sprint)==(sprint==1 and direction not in (1,5,8))

@pytest.mark.parametrize('identity',sorted(AIRBORNE_SOURCE_IDS_V3))
def test_true_airborne_still20_without_direction_gate(identity):
    good=proof(identity,19,('s','space'),rule=LANDING_DIRECTION_RULE)
    bad=proof(identity,21,('w','space'),rule=LANDING_DIRECTION_RULE)
    assert good['observedjump']
    assert not conditional_sprint_attack_blocked(good,3,0)
    assert conditional_sprint_attack_blocked(bad,1,0)

@pytest.mark.parametrize('identity',sorted(WEAPON_ATTACK_LANDING_IDS))
def test_attack_landing_not_airborne_and_existing_Move_controls_followup(frames,identity):
    r=row(90,identity)
    r['slots'][0]['animation_elapsed_seconds']=.8
    p=capture_full_tactic_sprint_attack_gate(r,now=10.01,held_keys=('s','space'),w_held_duration_s=0,
      move_cancel_context=move_cancel_observation(frames.describe(identity),.8),facing_rule=LANDING_DIRECTION_RULE)
    assert not p['observedjump']
    assert conditional_sprint_attack_blocked(p,3,0)==p['move_cancel_ready']
    assert not conditional_sprint_attack_blocked(p,5,0)

@pytest.mark.parametrize('oldrule',[DEFAULT_RULE,FORWARD_DIRECTION_RULE])
def test_old_v1_v2_classification_remains_original(oldrule):
    assert not proof(10202126,10,('s','space'),rule=oldrule)['observedlocomotion']
    assert proof(27033270,10,('s','space'),rule=oldrule)['observedjump']

def test_all_current_known_jump_family_partitioned_without_prefix_guess(frames):
    cfg=json.loads((ROOT/'runs/analysis/full_tactics_001/configuration_001.json').read_text(encoding='utf-8'))
    family=set(cfg['confirmation_candidates']['12']['family'])
    assert family<=AIRBORNE_SOURCE_IDS_V3|LANDING_SPRINT_ENTRY_IDS
    assert not AIRBORNE_SOURCE_IDS_V3&LANDING_SPRINT_ENTRY_IDS
    assert not proof(10202199,90,('s','space'),rule=LANDING_DIRECTION_RULE)['observed_landing_sprint_entry']
    for i in LANDING_SPRINT_ENTRY_IDS:
        assert frames.describe(i)['animation_known']
        assert str(i)not in cfg['candidate_mapping']['heavy']
    for i in (10202125,10202126,10202127):
        desc=frames.describe(i);c={x['kind']:x['regular']['start_seconds']for x in desc['cancels']if x.get('regular')}
        assert c['RightAttack']==0<c['Move']

def test_explicit_v2_v3_synthetic_save_CPU_clone_preserves_parameters(source,tmp_path):
    migrate_full_tactic_policy(source,observation_schema=extended_schema(source),source_action_semantics=ENABLED_HEAVY_SOURCE)
    prepare_attack_facing_rule(source,FORWARD_DIRECTION_RULE,migrate=True)
    with pytest.raises(ValueError,match='explicit'):prepare_attack_facing_rule(source,LANDING_DIRECTION_RULE)
    parameters,adam=parameter_hashes(source),optimizer_state_hashes(source)
    transition=prepare_attack_facing_rule(source,LANDING_DIRECTION_RULE,migrate=True)
    assert transition['from_rule']==FORWARD_DIRECTION_RULE and transition['to_rule']==LANDING_DIRECTION_RULE
    assert parameter_hashes(source)==parameters and optimizer_state_hashes(source)==adam
    obs=torch.zeros((1,source.observation_space.shape[0]));action=torch.tensor([[5,0,3]]);mask=np.ones((1,27),bool)
    expected=source.policy.evaluate_actions(obs,action,action_masks=mask)
    source.save(tmp_path/'synthetic_v3');loaded=MaskablePPO.load(tmp_path/'synthetic_v3',env=None,device='cpu')
    frozen,_=frozen_rollout_policy(loaded,device='cpu')
    for p in (loaded.policy,frozen):
        assert p.attack_facing_rule==LANDING_DIRECTION_RULE
        for a,b in zip(expected,p.evaluate_actions(obs,action,action_masks=mask)):torch.testing.assert_close(a,b,rtol=0,atol=0)
