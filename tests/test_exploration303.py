"""Preferences must remain on-policy, masked and reproducible after saving."""
import json
from copy import deepcopy
from pathlib import Path
import numpy as np
import pytest
import torch
from pvpbot2.guard_reset_exploration import RunningHeavyHitPrior, HIT_VERSION, boost_guard_reset_logits
from pvpbot2.punish_light_exploration import PunishLightDistribution, digest
from tests.test_punish_first_active272 import setup, inputs
from tests.test_guard_reset_exploration289 import source, prepare, single_cpu_thread

def test_keep_preference_exact_joint_replay_entropy_and_mask(setup):
    cfg=deepcopy(setup[1]);cfg.update(light_boost=8.,neutral_boost=3.,keep_boost=2.5,
        post_hit_movement=dict(seconds=1.2,direction_bonus=1.5,sprint_hold_bonus=.75));cfg['sha256']=digest(cfg)
    p,x=inputs((setup[0],cfg),10000000,.09)
    logits=torch.randn(3,27,requires_grad=True)
    masks=np.zeros((3,27),bool);masks[:,[0,1,9,10,11,12,13,14]]=True
    masks[1,0]=False;masks[2,9]=False
    d=PunishLightDistribution((9,3,15),punish_config=cfg)
    yes=torch.ones(3,dtype=torch.bool)
    context=p.context(x);context['post_hit_movement']=yes
    d.proba_distribution(logits).set_context(running=yes,locomotion=yes,sprint_held=yes,**context)
    d.apply_masking(masks)
    actions=torch.tensor([[a,b,c] for a in range(9) for b in range(3) for c in range(15)])
    lp=torch.stack([d.log_prob(a.repeat(3,1)) for a in actions])
    probs=lp.exp();torch.testing.assert_close(probs.sum(0),torch.ones(3))
    exact=-(probs*torch.where(probs>0,lp,0)).sum(0)
    torch.testing.assert_close(d.entropy(),exact,atol=2e-6,rtol=2e-6)
    assert d.distributions[0].probs[1,0]==0 and d.distributions[1].probs[2,0]==0
    torch.testing.assert_close(d.distributions[1].probs[1],torch.softmax(logits[1,9:12],-1))
    sampled=d.sample();loss=-d.log_prob(sampled).mean();loss.backward()
    assert torch.isfinite(logits.grad).all()

def hit_observations(schema):
    p=RunningHeavyHitPrior(schema);x=torch.zeros((6,p.dimension))
    b=x[:,:p.rows*p.width].reshape(6,p.rows,p.width)
    cat=x[:,p.cat_start:p.cat_start+p.rows*p.cat_width].reshape(6,p.rows,p.cat_width)
    age=torch.arange(p.rows-1,-1,-1)*.05
    for n in ('sample_present','self_valid','enemy_valid','self_frame_phase_known','self_animation_speed_known','enemy_hp_valid','control_available'):
        b[:,:,p.indices[n]]=1
    b[:,:,p.indices['age_fraction']]=age/p.seconds
    b[:,:,p.indices['self_frame_phase_s_over_3']]=(1.05-age)/3
    b[:,:,p.indices['self_animation_speed_over_3']]=1/3
    b[:,:,p.indices['enemy_max_hp_over_5000']]=.5
    b[:,:,p.indices['enemy_hp_fraction']]=1
    b[:,-10:,p.indices['enemy_hp_fraction']]=.9 # hit at .60s
    for n in ('sample_present','self_animation_internal_id_valid'):cat[:,:,p.cat_indices[n]]=1
    cat[:,:,p.cat_indices['self_animation_internal_id_token']]=p.token
    b[1,:,p.indices['enemy_hp_fraction']]=1 # whiff
    b[2,:-1,p.indices['self_frame_phase_s_over_3']]+=.2 # previous instance
    b[3,-10,p.indices['enemy_hp_valid']]=0 # unreliable drop
    cat[4,-1,p.cat_indices['self_animation_internal_id_token']]=0 # hurt interruption
    b[5,-10:,p.indices['enemy_hp_fraction']]=1.1 # healing
    return p,x

def test_hit_signal_cpu_gpu_and_fail_closed(setup):
    p,x=hit_observations(setup[0]);expected=torch.tensor([True,False,False,False,False,False])
    assert torch.equal(p.context(x),expected)
    for i in range(len(x)):assert torch.equal(p.context(x[i:i+1]),expected[i:i+1])
    if torch.cuda.is_available():assert torch.equal(p.context(x.cuda()).cpu(),expected)
    logits=torch.zeros(6,27,requires_grad=True)
    cfg=dict(version=HIT_VERSION,entry_bonus=1.5,running_heavy_hit_bonus=6.)
    result=boost_guard_reset_logits(logits,cfg,expected)
    torch.testing.assert_close(result[:,22],torch.tensor([7.5,1.5,1.5,1.5,1.5,1.5]))
    result.sum().backward();assert torch.equal(logits.grad,torch.ones_like(logits))

def test_policy_saved_context_replays_and_preserves_old_weights(source,tmp_path):
    from pvpbot2.guard_reset_exploration import prepare_guard_reset_exploration
    from pvpbot2.model_migration import parameter_hashes,optimizer_state_hashes
    from sb3_contrib import MaskablePPO
    prepare(source);p,x=hit_observations(source.policy.full_tactic_schema)
    params,adam=parameter_hashes(source),optimizer_state_hashes(source)
    prepare_guard_reset_exploration(source,dict(version=HIT_VERSION,entry_bonus=1.5,running_heavy_hit_bonus=6.),migrate=True)
    mask=np.zeros((6,27),bool);mask[:,[0,9,12,13,22]]=True;mask[1,22]=False
    a,v,lp=source.policy(x,action_masks=mask)
    ev,elp,h=source.policy.evaluate_actions(x,a,action_masks=mask)
    torch.testing.assert_close(v,ev);torch.testing.assert_close(lp,elp)
    source.save(tmp_path/'new');loaded=MaskablePPO.load(tmp_path/'new',device='cpu')
    ev,elp,eh=loaded.policy.evaluate_actions(x,a,action_masks=mask)
    torch.testing.assert_close(v,ev);torch.testing.assert_close(lp,elp);torch.testing.assert_close(h,eh)
    assert parameter_hashes(loaded)==params and optimizer_state_hashes(loaded)==adam

def test_movement_requires_past_hit_no_heal_or_missing_frame(setup):
    from pvpbot2.post_hit_exploration import PostHitMovementPrior
    p,x=hit_observations(setup[0])
    movement=PostHitMovementPrior(setup[0],dict(seconds=1.2))
    b=x[:,:p.rows*p.width].reshape(6,p.rows,p.width)
    b[:,-11,p.indices['self_frame_attack0_active']]=1
    result=movement.context(x)
    assert result.tolist()==[True,False,True,False,True,False]
    for i in range(len(x)):assert torch.equal(result[i:i+1],movement.context(x[i:i+1]))
    if torch.cuda.is_available():assert torch.equal(result,movement.context(x.cuda()).cpu())
    b[:,-11,p.indices['sample_present']]=0
    assert not movement.context(x).any()
