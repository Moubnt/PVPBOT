"""Separate Sprint Adam clock and bounded Sprint+tactic BC; synthetic only."""
from copy import deepcopy
import json
import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO
from pvpbot2.checkpoint import capture_rng_state,save_checkpoint,load_checkpoint
from pvpbot2.full_tactic_policy import migrate_sprint_only_residual,SPRINT_ONLY_RESIDUAL_V1
from pvpbot2.frozen_inference import frozen_rollout_policy
from pvpbot2.model_migration import parameter_hashes,optimizer_state_hashes
from test_full_tactic_policy import source
from test_full_tactic_head_clock import clock_source,observed_cases
from test_tactic_only_residual import bc_fixture,initializer


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)


def emitted(policy,obs,masks):
    with torch.no_grad():
        dist=policy.get_distribution(obs,action_masks=masks)
        logits=policy.action_logits_from_latent(policy.mlp_extractor.forward_actor(policy.extract_features(obs)))
        joint=torch.stack([dist.distributions[0].probs[:,d,None]*dist.distributions[1].probs[:,s,None]*
            dist._tactic_for(torch.full((len(obs),),d),torch.full((len(obs),),s)).probs
            for d in range(9) for s in range(3)],dim=1)
        return logits.clone(),joint.clone(),policy.predict_values(obs).clone()


def prepared(clock_source,tmp_path):
    model,path,data,anchor,obs,masks=bc_fixture(clock_source,tmp_path)
    # Existing tactic residual has two real synthetic Adam updates and nonzero
    # output; these are not PPO/game samples or the actual version202 dataset.
    for _ in range(2):
        loss=sum((p-.01).square().mean() for p in model.policy.tactic_only_residual.parameters())
        loss.backward();model.policy.optimizer.step();model.policy.optimizer.zero_grad(set_to_none=True)
    return model,data,anchor,obs,masks


def test_zero_Sprint_extension_preserves_aged_tactics_all_outputs_rng_and_resume(clock_source,tmp_path):
    model,data,anchor,obs,masks=prepared(clock_source,tmp_path)
    obs,masks=observed_cases(model)
    before=emitted(model.policy,obs,masks)
    params,adam=parameter_hashes(model),optimizer_state_hashes(model)
    rng=initializer.rng_fingerprint(capture_rng_state())
    report=migrate_sprint_only_residual(model)
    assert report['schema']==SPRINT_ONLY_RESIDUAL_V1
    assert initializer.rng_fingerprint(capture_rng_state())==rng
    assert all(parameter_hashes(model)[k]==v for k,v in params.items())
    assert optimizer_state_hashes(model)['state']==adam['state']
    assert all(p not in model.policy.optimizer.state for p in model.policy.sprint_only_residual.parameters())
    assert all(int(model.policy.optimizer.state[p]['step'])==2 for p in model.policy.tactic_only_residual.parameters())
    for actual,expected in zip(emitted(model.policy,obs,masks),before):torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    model.save(tmp_path/'sprint')
    restored=MaskablePPO.load(tmp_path/'sprint',env=None,device='cpu')
    assert parameter_hashes(restored)==parameter_hashes(model)
    assert optimizer_state_hashes(restored)==optimizer_state_hashes(model)
    for policy in (restored.policy,frozen_rollout_policy(restored,device='cpu')[0]):
        for actual,expected in zip(emitted(policy,obs,masks),before):torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    with pytest.raises(ValueError):migrate_sprint_only_residual(model)


def test_Sprint_BC_learns_hold_preserves_direction_heads_values_and_keeps_independent_Adam(clock_source,tmp_path):
    model,data,anchor,obs,masks=prepared(clock_source,tmp_path)
    migrate_sprint_only_residual(model)
    model.boundary_policy_version=203
    schema=model.policy.full_tactic_schema
    sourcepath=save_checkpoint(model,tmp_path/'source203',manifest={'policy_version':203},
        fixed_normalization={'kind':'fixed_observable_scaling','stage':'D_pvp','action_dimensions':[9,3,15],'schema':schema})
    sourcefiles=initializer.files(sourcepath)
    params,adam=parameter_hashes(model),optimizer_state_hashes(model)
    with np.load(data/'dataset.npz') as archive:labels=archive['actions']
    labels[:,0]=1;labels[:,1]=1  # W+Hold+Guard is a synthetic actual label.
    np.savez(data/'dataset.npz',obs=obs,actions=labels,masks=masks)
    manifest=json.loads((data/'manifest.json').read_text());manifest['dataset_sha256']=initializer.sha(data/'dataset.npz')
    (data/'manifest.json').write_text(json.dumps(manifest))
    result=initializer.initialize(sourcepath,data,tmp_path/'fitted',epochs=12,batch_size=8,learning_rate=.02,
        device='cpu',train_sprint_tactic_residuals=True,anchor_dataset=anchor,anchor_coefficient=.2)
    restored,metadata,_=load_checkpoint(tmp_path/'fitted',env=None,device='cpu',generators={'scenario':np.random.default_rng(0)})
    scope=('tactic_only_residual.','sprint_only_residual.')
    assert all(parameter_hashes(restored)[k]==v for k,v in params.items() if not k.startswith(scope))
    assert all(optimizer_state_hashes(restored)['state'].get(k)==v for k,v in adam['state'].items() if not k.startswith(scope))
    assert all(int(restored.policy.optimizer.state[p]['step'])==14 for p in restored.policy.tactic_only_residual.parameters())
    assert all(int(restored.policy.optimizer.state[p]['step'])==12 for p in restored.policy.sprint_only_residual.parameters())
    assert initializer.files(sourcepath)==sourcefiles
    report=metadata['manifest']['full_tactic_demonstration_initialization']
    assert report['final_fit']['mean_negative_sprint_log_probability']<report['initial_fit']['mean_negative_sprint_log_probability']
    assert report['residual_Adam_scope']['source_steps']['sprint_only_residual.net.0.weight']==0
    assert report['residual_Adam_scope']['source_steps']['tactic_only_residual.net.0.weight']==2
    assert report['direction_logits_and_probabilities_exact'] and not report['direction_sprint_logits_and_probabilities_exact']
    assert all(p.requires_grad for p in restored.policy.parameters())
    assert restored.num_timesteps==model.num_timesteps and restored._n_updates==model._n_updates
    other_obs,other_masks=observed_cases(model)
    original=emitted(model.policy,other_obs,other_masks)
    trained=emitted(restored.policy,other_obs,other_masks)
    torch.testing.assert_close(original[0][:,:9],trained[0][:,:9],rtol=0,atol=0)
    torch.testing.assert_close(original[2],trained[2],rtol=0,atol=0)
    assert not torch.equal(original[0][:,9:12],trained[0][:,9:12])
    with torch.no_grad():
        a,v,logp=restored.policy(other_obs,action_masks=other_masks)
        check=restored.policy.evaluate_actions(other_obs,a,action_masks=other_masks)
        torch.testing.assert_close(logp,check[1],rtol=0,atol=0)
        torch.testing.assert_close(v,check[0],rtol=0,atol=0)
    frozen,_=frozen_rollout_policy(restored,device='cpu')
    for actual,expected in zip(emitted(frozen,other_obs,other_masks),trained):torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    with pytest.raises(ValueError,match='exclusive'):
        initializer.initialize(sourcepath,data,tmp_path/'invalid',device='cpu',train_sprint_tactic_residuals=True,train_tactic_only_residual=True)


def test_Sprint_requires_existing_tactic_extension(clock_source):
    model,_=clock_source
    before,adam=parameter_hashes(model),optimizer_state_hashes(model)
    with pytest.raises(ValueError):migrate_sprint_only_residual(model)
    assert parameter_hashes(model)==before and optimizer_state_hashes(model)==adam
