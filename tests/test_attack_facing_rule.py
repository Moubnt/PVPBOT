from copy import deepcopy
import itertools
import math
import pickle

import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO

from pvpbot2.attack_facing_gate import DEFAULT_RULE, VERSION, capture_facing, cosine_threshold, f32
from pvpbot2.sprint_attack_gate import capture_full_tactic_sprint_attack_gate, conditional_sprint_attack_blocked
from pvpbot2.sprint_attack_distribution import SprintAttackDistribution, sprint_attack_observation_layout, sprint_attack_context_from_observation
from pvpbot2.full_tactic_policy import prepare_attack_facing_rule, migrate_full_tactic_policy
from pvpbot2.model_migration import parameter_hashes, optimizer_state_hashes
from pvpbot2.checkpoint import capture_rng_state
from pvpbot2.frozen_inference import frozen_rollout_policy
from test_sprint_attack_gate import row as source_row
from test_sprint_attack_distribution import _schema, _observation
from test_full_tactic_policy import source, extended_schema, ENABLED_HEAVY_SOURCE

@pytest.fixture(autouse=True)
def one_thread():
    torch.set_num_threads(1)

def row(angle=0, identity=10020210):
    result=source_row(identity)
    result['slots'][0].update(local_id=1,hp=100,max_hp=100,position_x=0.,position_y=0.,position_z=0.,
        facing_x=math.sin(math.radians(angle)),facing_z=math.cos(math.radians(angle)))
    result['slots'].append(dict(valid=True,sample_ended=10.,local_id=2,hp=100,max_hp=100,
        position_x=0.,position_y=0.,position_z=3.,facing_x=0.,facing_z=-1.))
    return result

def proof(angle=0,identity=10020210,keys=('w','space'),**kw):
    return capture_full_tactic_sprint_attack_gate(row(angle,identity),now=10.01,held_keys=keys,
        w_held_duration_s=0.,facing_rule=DEFAULT_RULE,**kw)

@pytest.mark.parametrize('angle,run,jump',[(0,True,True),(20,True,True),(-20,True,True),
    (20.001,True,False),(45,True,False),(-45,True,False),(45.001,False,False),(90,False,False)])
def test_float32_cosine_boundary_and_direction_symmetry(angle,run,jump):
    value=capture_facing(row(angle),now=10.01,rule=DEFAULT_RULE)
    assert value['valid'] and value['running_aligned']==run and value['jumping_aligned']==jump
    assert value['cosine_float32']==f32(math.cos(math.radians(angle)))

@pytest.mark.parametrize('change',[lambda r:r['slots'][1].update(valid=False),
    lambda r:r['slots'][1].update(sample_ended=9.9),lambda r:r['slots'][1].update(sample_ended=10.02),
    lambda r:r['slots'][1].update(local_id=1),lambda r:r['slots'][1].update(local_id=None),
    lambda r:r['slots'][1].update(hp=None),lambda r:r['slots'][0].update(facing_x=float('nan')),
    lambda r:r['slots'][1].update(position_z=float('inf')),lambda r:r['slots'][0].update(facing_x=0.,facing_z=0.),
    lambda r:r['slots'][1].update(position_z=0.),lambda r:r.update(external_gap=True)])
def test_invalid_geometry_fails_closed(change):
    value=row();change(value)
    captured=capture_facing(value,now=10.01,rule=DEFAULT_RULE)
    assert not captured['valid'] and not captured['running_aligned'] and not captured['jumping_aligned']

def test_identity_change_fails_and_real_heading_overrides_W_age():
    assert not capture_facing(row(),now=10.01,rule=DEFAULT_RULE,expected_identities=(1,3))['valid']
    bad=proof(68.97)
    bad['w_held_100ms']=True
    assert conditional_sprint_attack_blocked(bad,1,0)
    for d in (0,1,2,3,4,5,6,7,8):
        assert not conditional_sprint_attack_blocked(proof(19.95),d,1)

@pytest.mark.parametrize('identity,keys,guard,move',[
    (10020210,('w','space'),False,False), # actual Run
    (10202030,('w','space'),False,False), # actual ShortJump
    (27033250,('w','space'),False,True),  # Jump + Move risk: strict20
    (10026020,('space',),False,False),   # measured running-attack transition
    (10320111,('s','space'),False,False),# crouch sprint entry
    (10020110,('w',),False,False),      # same-step Hold only
    (27111,('s','space'),False,True),   # late Roll
    (27111,('s','space'),False,False),  # early rolling Light remains unrestricted
    (5001,('space',),False,False),      # early Hurt attack remains unrestricted
    (5001,('space',),False,True),
    (10020113,('d','guard','space'),True,True), # measured GuardReady exception
    (10000000,('space',),False,False),  # true neutral None+Space
])
@pytest.mark.parametrize('angle',[0,25,60])
def test_environment_and_distribution_all_27_pairs_equal(identity,keys,guard,move,angle):
    p=proof(angle,identity,keys,guard_reset_attack_ready=guard,
        move_cancel_context=dict(known=True,phase_known=True,open=move,time_over_3=0.))
    # Explicitly retain readiness for the case: the helper uses numeric known flags.
    p['move_cancel_ready']=move
    d=SprintAttackDistribution((9,3,15),attack_facing_rule=DEFAULT_RULE).proba_distribution(torch.zeros(1,27))
    d.set_context(running=[p['observedrunning']],locomotion=[p['observedlocomotion'] and not guard],
        sprint_held=[p['observedsprintheld']],standing_neutral=[p['observedstandingneutral']],
        move_cancel_ready=[move and not guard],jumping=[p['observedjump']],
        running_aligned=[p['facing']['running_aligned']],jumping_aligned=[p['facing']['jumping_aligned']])
    for direction,sprint in itertools.product(range(9),range(3)):
        blocked=conditional_sprint_attack_blocked(p,direction,sprint)
        assert bool(d._blocked_for(torch.tensor([direction]),torch.tensor([sprint]))[0])==blocked
        for tactic in (2,3,4):
            assert (d.log_prob(torch.tensor([[direction,sprint,tactic]])).exp().item()==0)==blocked
        for tactic in (0,1,5,6,7,8,9,10,11,12,13,14):
            assert d.log_prob(torch.tensor([[direction,sprint,tactic]])).exp().item()>0

def test_joint_probability_entropy_gradients_and_mode_exact():
    torch.manual_seed(92)
    logits=torch.randn(7,27,requires_grad=True)
    d=SprintAttackDistribution((9,3,15),attack_facing_rule=DEFAULT_RULE).proba_distribution(logits).set_context(
        running=[1,0,0,0,0,1,0],locomotion=[1,1,1,1,0,1,1],sprint_held=[1,0,1,1,0,1,0],
        standing_neutral=[0,0,1,0,0,0,1],move_cancel_ready=[0,0,0,0,1,1,0],
        jumping=[0,0,0,1,1,1,0],running_aligned=[1,0,0,1,1,0,0],jumping_aligned=[1,1,1,0,1,0,1])
    masks=torch.ones(7,27,dtype=torch.bool);masks[0,5]=False;masks[1,10]=False
    d.apply_masking(masks)
    joint=torch.stack([d.log_prob(torch.tensor([a]*7)).exp() for a in itertools.product(range(9),range(3),range(15))],1)
    torch.testing.assert_close(joint.sum(1),torch.ones(7))
    entropy=-(joint*joint.clamp_min(1e-30).log()).sum(1)
    torch.testing.assert_close(d.entropy(),entropy)
    torch.testing.assert_close(torch.autograd.grad(d.entropy().sum(),logits,retain_graph=True)[0],
                               torch.autograd.grad(entropy.sum(),logits)[0],atol=1e-6,rtol=1e-5)
    mode=d.mode();assert torch.equal(mode[:,0]*45+mode[:,1]*15+mode[:,2],joint.argmax(1))

def test_observation_tensor_facing_boundary_and_invalid_fields():
    layout=sprint_attack_observation_layout(_schema())
    layout['jump_tokens']=[5] # Synthetic exact token: source Jump, no ordinal semantics.
    obs=_observation(layout,token=5,running=True)
    idx=layout['indices']
    for name in ('enemy_valid','position_valid','facing_valid'):obs[:,idx[name]]=1.
    obs[:,idx['distance_over_20']]=.15
    for kind in ('running','jumping'):
        threshold=cosine_threshold(DEFAULT_RULE,kind)
        obs[:,idx['self_toward_enemy']]=threshold
        ctx=sprint_attack_context_from_observation(obs,layout,facing_rule=DEFAULT_RULE)
        assert ctx[kind+'_aligned'].item()
        obs[:,idx['self_toward_enemy']]=float(np.nextafter(np.float32(threshold),np.float32(-1)))
        assert not sprint_attack_context_from_observation(obs,layout,facing_rule=DEFAULT_RULE)[kind+'_aligned'].item()
    obs[:,idx['self_toward_enemy']]=1.
    for name,value in [('enemy_valid',0),('facing_valid',0),('position_valid',0),('enemy_age_over_1',.076),('distance_over_20',0)]:
        changed=obs.clone();changed[:,idx[name]]=value
        assert not sprint_attack_context_from_observation(changed,layout,facing_rule=DEFAULT_RULE)['running_aligned'].item()

def test_explicit_migration_preserves_parameters_adam_rng_and_synthetic_save_restore(source,tmp_path):
    migrate_full_tactic_policy(source,observation_schema=extended_schema(source),source_action_semantics=ENABLED_HEAVY_SOURCE)
    assert getattr(source.policy,'attack_facing_rule',None) is None
    assert prepare_attack_facing_rule(source,None) is None
    with pytest.raises(ValueError,match='explicit'):prepare_attack_facing_rule(source,DEFAULT_RULE)
    params,adam=parameter_hashes(source),optimizer_state_hashes(source)
    source.rollout_buffer.pos=3;source.rollout_buffer.full=True;source._last_obs=np.zeros((1,8437))
    rng=capture_rng_state()
    source.policy._full_tactic_sprint_layout={'old_cached_layout':True}
    migration=prepare_attack_facing_rule(source,DEFAULT_RULE,migrate=True)
    after=capture_rng_state()
    assert params==parameter_hashes(source) and adam==optimizer_state_hashes(source)
    assert rng['python']==after['python'] and pickle.dumps(rng['numpy'])==pickle.dumps(after['numpy'])
    assert torch.equal(rng['torch_cpu'],after['torch_cpu'])
    assert source.rollout_buffer.pos==0 and not source.rollout_buffer.full and source._last_obs is None
    assert migration['old_samples_reinterpreted'] is False
    assert prepare_attack_facing_rule(source,DEFAULT_RULE) is None
    with pytest.raises(ValueError):prepare_attack_facing_rule(source,None)
    with pytest.raises(ValueError):prepare_attack_facing_rule(source,None,migrate=True)
    prefix=sprint_attack_observation_layout(source.policy.animation_category_schema)
    obs=torch.cat((_observation(prefix,token=5,running=True),torch.zeros(1,4)),1)
    for name in ('enemy_valid','position_valid','facing_valid'):obs[:,prefix['indices'][name]]=1.
    obs[:,prefix['indices']['distance_over_20']]=.15
    obs[:,prefix['indices']['self_toward_enemy']]=1.
    masks=np.ones((1,27),bool);act=torch.tensor([[5,1,3]]) # WA allowed, no W timer
    expected=source.policy.evaluate_actions(obs,act,action_masks=masks)
    assert source.policy.action_dist.log_prob(act).exp().item()>0
    source.save(tmp_path/'synthetic_facing')
    loaded=MaskablePPO.load(tmp_path/'synthetic_facing',device='cpu',env=None)
    assert loaded.policy.attack_facing_rule==DEFAULT_RULE
    assert parameter_hashes(loaded)==params and optimizer_state_hashes(loaded)==adam
    cpu,_=frozen_rollout_policy(loaded,device='cpu')
    for p in (loaded.policy,cpu):
        actual=p.evaluate_actions(obs,act,action_masks=masks)
        for a,b in zip(expected,actual):torch.testing.assert_close(a,b,rtol=0,atol=0)


from tests.test_full_tactics_manager import manager, frames

@pytest.mark.parametrize('identity,angle,keys',[(10020210,45,('w','a','space')),
    (10202030,20,('w','d','space')),(10202030,20.1,('w','space')),
    (10320111,60,('s','space')),(27111,60,('s','space'))])
def test_real_8818_observer_manager_policy_context_match(manager,identity,angle,keys):
    from test_guard_damage042_scope import create, CONFIG
    from pvpbot2.observation_runtime import ControlObservation
    from pvpbot2.animation_categories import AnimationCategoryEncoder,validate_animation_category_schema
    from pvpbot2.full_tactic_policy import FullTacticMaskablePolicy
    from types import SimpleNamespace
    config={**deepcopy(CONFIG),'attack_facing_rule':deepcopy(DEFAULT_RULE)}
    m=create(manager,config);m.evidence_verified=True
    r=row(angle,identity);r['sequence']=1000;r['input']=dict(held=list(keys),pending={},enabled=True)
    # Complete actual known clock for both actors; no inferred enemy animation.
    r['slots'][1].update(animation_internal_id=10000000,animation_clock_observed=True,
        animation_elapsed_seconds=.2,animation_duration_seconds=3.,read_errors={})
    m.observe(r,control_available=True)
    base=m.backend.observer.build(r['slots'],now=10.,control=ControlObservation(
        held_keys=frozenset(keys),held_keys_observed=True,pending_observed=True,control_available=True)).policy_vector()
    category=m.backend.schema['prefix_schema']
    cat=AnimationCategoryEncoder(validate_animation_category_schema(category))
    tail=cat.encode(r['slots'],now=10.,self_running_attack_direction_guard=m.sprint_proof['observedrunning'])
    prefix=np.concatenate((np.asarray(base,np.float32),np.zeros(12,np.float32),tail))
    assert len(prefix)==8433
    obs=m.append(prefix,r);assert len(obs)==8818
    owner=SimpleNamespace(full_tactic_schema=m.backend.schema,animation_category_schema=category,
                          attack_facing_rule=DEFAULT_RULE)
    FullTacticMaskablePolicy._set_sprint_attack_context(owner,torch.tensor(obs[None]))
    dist=SprintAttackDistribution((9,3,15),attack_facing_rule=DEFAULT_RULE).proba_distribution(torch.zeros(1,27))
    dist.set_context(**owner._sprint_attack_context)
    assert dist.running_aligned.item()==m.sprint_proof['facing']['running_aligned']
    assert dist.jumping_aligned.item()==m.sprint_proof['facing']['jumping_aligned']
    for direction,sprint in itertools.product(range(9),range(3)):
        assert dist._blocked_for(torch.tensor([direction]),torch.tensor([sprint])).item()==conditional_sprint_attack_blocked(m.sprint_proof,direction,sprint)
    # Identity change is represented by existing facing_valid=0 in the saved sample.
    r2=deepcopy(r);r2['sequence']+=1;r2['read_ended']=10.05
    for slot in r2['slots']:slot['sample_ended']=10.05
    r2['slots'][1]['local_id']=3
    m.observe(r2,control_available=True)
    altered=m.append(prefix,r2)
    assert not m.sprint_proof['facing']['valid']
    assert altered[m._facing_observation_index]==0


def test_cli_facing_migration_is_explicit_and_fails_before_device_start():
    from scripts.train_live import parser,validate_full_tactics_scope,main
    from test_full_tactics_cli import valid_arguments
    from unittest.mock import patch
    assert parser().parse_args([]).migrate_attack_facing_rule is False
    args=parser().parse_args(valid_arguments()+['--migrate-attack-facing-rule'])
    validate_full_tactics_scope(args)
    with patch('scripts.train_live.require_cuda') as cuda:
        with pytest.raises(ValueError,match='requires --full-tactics-config'):
            main(['--migrate-attack-facing-rule'])
    cuda.assert_not_called()

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable for pure probability check')
def test_cuda_and_cpu_geometry_threshold_support_exact():
    layout=sprint_attack_observation_layout(_schema());layout['jump_tokens']=[5]
    obs=_observation(layout,token=5,running=True).repeat(6,1)
    ix=layout['indices']
    for n in ('enemy_valid','position_valid','facing_valid'):obs[:,ix[n]]=1.
    obs[:,ix['distance_over_20']]=.15
    values=[]
    for k in ('running','jumping'):
        t=np.float32(cosine_threshold(DEFAULT_RULE,k))
        values.extend([float(np.nextafter(t,np.float32(-1))),float(t),float(np.nextafter(t,np.float32(1)))])
    obs[:,ix['self_toward_enemy']]=torch.tensor(values)
    cpu=sprint_attack_context_from_observation(obs,layout,facing_rule=DEFAULT_RULE)
    gpu=sprint_attack_context_from_observation(obs.cuda(),layout,facing_rule=DEFAULT_RULE)
    assert all(torch.equal(cpu[k],gpu[k].cpu()) for k in cpu)
    logits=torch.arange(162,dtype=torch.float32).reshape(6,27)/100
    dcpu=SprintAttackDistribution((9,3,15),attack_facing_rule=DEFAULT_RULE).proba_distribution(logits).set_context(**cpu)
    dgpu=SprintAttackDistribution((9,3,15),attack_facing_rule=DEFAULT_RULE).proba_distribution(logits.cuda()).set_context(**gpu)
    for direction,sprint in itertools.product(range(9),range(3)):
        ds=torch.tensor([direction]*6);ss=torch.tensor([sprint]*6)
        assert torch.equal(dcpu._blocked_for(ds,ss),dgpu._blocked_for(ds.cuda(),ss.cuda()).cpu())
    actions=torch.tensor([[5,1,3]]*6)
    torch.testing.assert_close(dcpu.log_prob(actions),dgpu.log_prob(actions.cuda()).cpu())


@pytest.mark.parametrize('index,blocked',[(0,False),(1,True)])
def test_actual040_sources_new_gate_rejects_skew_but_retains_straight(index,blocked):
    import json
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/'runs/analysis/full_tactics_001/attack_facing_rule_001/actual040_sources.json'
    case=json.loads(path.read_text(encoding='utf-8'))['selected'][index]
    r=case['source_row'];old=case['old_decision']
    captured=capture_full_tactic_sprint_attack_gate(r,now=r['read_ended'],held_keys=r['input']['held'],
        w_held_duration_s=old['sprint_proof']['w_held_duration_s'],facing_rule=DEFAULT_RULE)
    assert old['sprint_proof']['observedrunning'] and old['sprint_proof']['w_held_100ms']
    assert not old['sprint_proof']['attackblocked']
    assert captured['attackblocked']==blocked
    assert captured['facing']['angle_degrees']==case['new_facing']['angle_degrees']
    for direction in range(9):
        assert conditional_sprint_attack_blocked(captured,direction,0)==blocked
