"""Offline synthetic tests: no live actions or real demonstration fitting."""
from copy import deepcopy
import json
import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO

from pvpbot2.checkpoint import capture_rng_state, save_checkpoint, load_checkpoint
from pvpbot2.full_tactic_policy import migrate_full_tactic_head_clock, migrate_tactic_only_residual
from pvpbot2.model_migration import parameter_hashes, optimizer_state_hashes
from pvpbot2.frozen_inference import frozen_rollout_policy
from test_full_tactic_policy import source
from test_full_tactic_head_clock import clock_source, observed_cases, snapshot
from test_full_tactic_demo_initialization import initializer


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)


def test_zero_extension_preserves_joint_gates_values_adam_rng_and_cpu_roundtrip(clock_source,tmp_path):
    model, contract = clock_source
    migrate_full_tactic_head_clock(model,clock_contract=contract)
    obs,masks = observed_cases(model)
    before = snapshot(model,obs,masks)
    parameters,adam = parameter_hashes(model),optimizer_state_hashes(model)
    rng = initializer.rng_fingerprint(capture_rng_state())
    report = migrate_tactic_only_residual(model)
    assert report['no_training_performed']
    assert initializer.rng_fingerprint(capture_rng_state()) == rng
    assert all(parameter_hashes(model)[k]==v for k,v in parameters.items())
    assert optimizer_state_hashes(model)['state']==adam['state']
    for actual,expected in zip(snapshot(model,obs,masks),before):
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    model.save(tmp_path/'extended')
    restored=MaskablePPO.load(tmp_path/'extended',env=None,device='cpu')
    assert parameter_hashes(restored)==parameter_hashes(model)
    assert optimizer_state_hashes(restored)==optimizer_state_hashes(model)
    for actual,expected in zip(snapshot(restored,obs,masks),before):
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    frozen,_=frozen_rollout_policy(restored,device='cpu')
    with torch.no_grad():
        for policy in (restored.policy,frozen):
            action=torch.tensor([[0,0,0]]*len(obs))
            torch.testing.assert_close(policy.get_distribution(obs,action_masks=masks).log_prob(action),
                model.policy.get_distribution(obs,action_masks=masks).log_prob(action),rtol=0,atol=0)
    with pytest.raises(ValueError):migrate_tactic_only_residual(model)


def test_nonzero_branch_retains_actual_gates_and_sampling_evaluation_agreement(clock_source):
    model,_=clock_source
    migrate_tactic_only_residual(model)
    with torch.no_grad():model.policy.tactic_only_residual.net[-1].bias[3]=20
    obs,masks=observed_cases(model)
    with torch.no_grad():
        action,value,logp=model.policy(obs,action_masks=masks)
        evaluated=model.policy.evaluate_actions(obs,action,action_masks=masks)
        torch.testing.assert_close(logp,evaluated[1],rtol=0,atol=0)
        torch.testing.assert_close(value,evaluated[0],rtol=0,atol=0)
        dist=model.policy.get_distribution(obs,action_masks=masks)
        # Actual running + no W100 cannot attack, however large its logit.
        assert dist._tactic_for(torch.zeros(len(obs),dtype=torch.long),torch.ones(len(obs),dtype=torch.long)).probs[2,3]==0
        assert dist._tactic_for(torch.ones(len(obs),dtype=torch.long),torch.ones(len(obs),dtype=torch.long)).probs[3,3]>0
        torch.testing.assert_close(evaluated[2],dist.entropy(),rtol=0,atol=0)


def test_conditional_training_logp_keeps_rare_legal_action_gradient(clock_source):
    model,_=clock_source
    migrate_tactic_only_residual(model)
    with torch.no_grad():model.policy.tactic_only_residual.net[-1].bias[10]=-40
    obs=torch.zeros(1,model.observation_space.shape[0]);actions=torch.tensor([[0,0,10]])
    dist=model.policy.get_distribution(obs,action_masks=np.ones((1,27),bool))
    exact=initializer._conditional_tactic_log_prob(dist,actions)
    assert exact.item() < -30
    torch.testing.assert_close(exact,dist.log_prob(actions)-dist.distributions[0].log_prob(actions[:,0])
                               -dist.distributions[1].log_prob(actions[:,1]),rtol=0,atol=5e-6)
    (-exact.mean()).backward()
    assert model.policy.tactic_only_residual.net[-1].bias.grad[10].item() < -.99


def bc_fixture(clock_source,tmp_path):
    model,contract=clock_source
    migrate_full_tactic_head_clock(model,clock_contract=contract)
    migrate_tactic_only_residual(model)
    model.boundary_policy_version=201
    schema=model.policy.full_tactic_schema
    obs=np.zeros((8,schema['flat_shape'][0]),np.float32)
    obs[:,-1]=np.linspace(0,1,8)
    actions=np.tile([0,0,10],(8,1)).astype(np.int64)
    masks=np.ones((8,27),bool)
    dataset=tmp_path/'data';dataset.mkdir()
    np.savez(dataset/'dataset.npz',obs=obs,actions=actions,masks=masks)
    (dataset/'manifest.json').write_text(json.dumps({'schema':schema,'source_evidence':'synthetic',
        'demonstration_not_ppo':True,'trusted_labels':True,'dataset_sha256':initializer.sha(dataset/'dataset.npz')}))
    anchor=tmp_path/'anchor';anchor.mkdir()
    np.savez(anchor/'anchor.npz',obs=obs,masks=masks)
    (anchor/'manifest.json').write_text(json.dumps({'schema':schema,'source_evidence':'synthetic',
        'anchor_not_ppo':True,'fixed_real_observations':True,'dataset_sha256':initializer.sha(anchor/'anchor.npz')}))
    norm={'kind':'fixed_observable_scaling','stage':'D_pvp','action_dimensions':[9,3,15],'schema':schema}
    path=save_checkpoint(model,tmp_path/'source',manifest={'policy_version':201},fixed_normalization=norm)
    return model,path,dataset,anchor/'anchor.npz',obs,masks


def test_BC_changes_only_new_tactics_preserves_movement_values_adam_source_and_counters(clock_source,tmp_path):
    model,path,data,anchor,obs,masks=bc_fixture(clock_source,tmp_path)
    before,adam=parameter_hashes(model),optimizer_state_hashes(model)
    original_files=initializer.files(path)
    result=initializer.initialize(path,data,tmp_path/'fit',epochs=12,batch_size=8,learning_rate=.02,
        device='cpu',train_tactic_only_residual=True,anchor_dataset=anchor,anchor_coefficient=.5)
    restored,metadata,_=load_checkpoint(tmp_path/'fit',env=None,device='cpu',generators={'scenario':np.random.default_rng(0)})
    assert initializer.files(path)==original_files
    assert all(parameter_hashes(restored)[k]==v for k,v in before.items() if not k.startswith('tactic_only_residual.'))
    assert all(optimizer_state_hashes(restored)['state'].get(k)==v for k,v in adam['state'].items())
    assert restored.num_timesteps==model.num_timesteps and restored._n_updates==model._n_updates
    report=metadata['manifest']['full_tactic_demonstration_initialization']
    assert report['direction_sprint_logits_and_probabilities_exact']
    assert 'joint_training_accuracy' not in report['final_fit']
    key='mean_negative_conditional_tactic_log_probability'
    assert report['final_fit'][key]<report['initial_fit'][key]
    assert report['tactic_anchor']['final_mean_KL']>0
    assert all(p.requires_grad for p in restored.policy.parameters())
    assert result['verification']['parameter_and_Adam_roundtrip_exact']
    with torch.no_grad():
        t=torch.from_numpy(obs)
        torch.testing.assert_close(model.policy.predict_values(t),restored.policy.predict_values(t),rtol=0,atol=0)
        for a,b in zip(model.policy.get_distribution(t,action_masks=masks).distributions[:2],
                       restored.policy.get_distribution(t,action_masks=masks).distributions[:2]):
            torch.testing.assert_close(a.logits,b.logits,rtol=0,atol=0)
    frozen,_=frozen_rollout_policy(restored,device='cpu')
    with torch.no_grad():
        a=torch.zeros((len(obs),3),dtype=torch.long)
        torch.testing.assert_close(frozen.evaluate_actions(t,a,action_masks=masks)[1],
                                  restored.policy.evaluate_actions(t,a,action_masks=masks)[1],rtol=0,atol=0)


def test_tactic_anchor_rehearsal_effective_and_targets_frozen(clock_source,tmp_path):
    model,path,data,anchor,obs,masks=bc_fixture(clock_source,tmp_path)
    results=[]
    for coefficient in (0.,10.):
        result=initializer.initialize(path,data,tmp_path/f'fit{coefficient}',epochs=24,batch_size=8,
            learning_rate=.02,device='cpu',train_tactic_only_residual=True,anchor_dataset=anchor,anchor_coefficient=coefficient)
        manifest=json.loads((tmp_path/f'fit{coefficient}'/'manifest.json').read_text())
        results.append(manifest['manifest']['full_tactic_demonstration_initialization']['tactic_anchor']['final_mean_KL'])
    assert results[1]<results[0]*.5
    with pytest.raises(ValueError,match='exclusive'):
        initializer.initialize(path,data,tmp_path/'invalid',train_tactic_only_residual=True,train_legacy_action_head=True,device='cpu')


def test_heldout_measurement_never_changes_fitting_and_schema_mismatch_rejected(clock_source,tmp_path):
    model,path,data,anchor,obs,masks=bc_fixture(clock_source,tmp_path)
    heldout=tmp_path/'heldout';heldout.mkdir()
    values=obs.copy();values[:,-1]=.25
    np.savez(heldout/'dataset.npz',obs=values,actions=np.tile([0,0,3],(len(obs),1)).astype(np.int64),masks=masks)
    manifest=json.loads((data/'manifest.json').read_text())
    manifest['dataset_sha256']=initializer.sha(heldout/'dataset.npz')
    manifest['source_evidence']='independent_synthetic_heldout_fixture'
    (heldout/'manifest.json').write_text(json.dumps(manifest))
    models=[]
    for index,evaluation in enumerate((None,heldout)):
        out=tmp_path/f'fit_{index}'
        initializer.initialize(path,data,out,epochs=3,batch_size=8,learning_rate=.02,device='cpu',
            train_tactic_only_residual=True,heldout_dataset=evaluation)
        restored,meta,_=load_checkpoint(out,env=None,device='cpu',generators={'scenario':np.random.default_rng(0)})
        models.append(parameter_hashes(restored))
    assert models[0]==models[1]
    report=meta['manifest']['full_tactic_demonstration_initialization']['heldout_demonstrations']
    assert report['used_in_optimizer'] is False
    assert report['initial_fit'] and report['final_fit']
    with pytest.raises(ValueError,match='Heldout archive must differ'):
        initializer.initialize(path,data,tmp_path/'duplicate',epochs=1,device='cpu',
            train_tactic_only_residual=True,heldout_dataset=data)
    manifest=json.loads((anchor.parent/'manifest.json').read_text())
    manifest['schema']['flat_shape']=[1]
    (anchor.parent/'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='exact schema'):
        initializer.read_anchors(anchor,model.policy.full_tactic_schema)
