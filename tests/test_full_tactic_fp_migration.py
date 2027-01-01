from copy import deepcopy
import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO
from pvpbot2.full_tactics import fp_observation_features
from pvpbot2.full_tactic_policy import (FP_FEATURES, migrate_full_tactic_policy,
    migrate_full_tactic_fp_observations, migrate_full_tactic_head_clock,
    migrate_tactic_only_residual, migrate_sprint_only_residual)
from pvpbot2.model_migration import parameter_hashes, optimizer_state_hashes
from pvpbot2.checkpoint import capture_rng_state
from pvpbot2.frozen_inference import frozen_rollout_policy
from test_full_tactic_policy import source, extended_schema, ENABLED_HEAVY_SOURCE


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)


def row():
    return {'read_ended':10.,'slots':[dict(valid=True,fp=2,max_fp=78,read_ended=9.999,read_errors={}),
                                     dict(valid=True,fp=78,max_fp=78,read_ended=10.,read_errors={})]}


def test_observed_empty_differs_from_unknown_and_peer_independent():
    sample=row();sample['slots'][0]['fp']=0
    assert fp_observation_features(sample)==dict(zip(FP_FEATURES,(0.,1.,1.,1.)))
    sample['slots'][0]['read_errors']={'fp':'failed'}
    assert fp_observation_features(sample)==dict(zip(FP_FEATURES,(0.,0.,1.,1.)))


@pytest.mark.parametrize('field,value',[('fp',None),('fp',True),('fp',float('nan')),('fp',79),
    ('fp',-1),('max_fp',0),('max_fp',None),('read_ended',9.8),('valid',False),('read_errors',None)])
def test_invalid_resource_fails_known_flag(field,value):
    sample=row();sample['slots'][0][field]=value
    values=fp_observation_features(sample)
    assert values['self_fp_valid']==values['self_fp_fraction']==0.
    assert values['enemy_fp_valid']==1.


def snapshot(policy,obs,mask):
    with torch.no_grad():
        dist=policy.get_distribution(obs,action_masks=mask)
        latent=policy.mlp_extractor.forward_actor(policy.extract_features(obs))
        probabilities=[]
        for d in range(9):
            for s in range(3):
                probabilities.append(dist.distributions[0].probs[:,d,None]*dist.distributions[1].probs[:,s,None]
                    *dist._tactic_for(torch.full((len(obs),),d),torch.full((len(obs),),s)).probs)
        act=torch.tensor([[0,0,0],[1,1,2],[3,2,3]])
        return (policy.action_logits_from_latent(latent),torch.stack(probabilities,1),
                policy.predict_values(obs),policy.evaluate_actions(obs,act,action_masks=mask)[1])


@pytest.mark.parametrize('head_v2',[False,True])
def test_fp_suffix_preserves_old_weights_moments_outputs_rng_and_roundtrip(source,tmp_path,head_v2):
    for parameter in (source.policy.action_net.weight,source.policy.action_net.bias):
        source.policy.optimizer.state[parameter]['step'].fill_(10)
    migrated=migrate_full_tactic_policy(source,observation_schema=extended_schema(source),
        source_action_semantics={**ENABLED_HEAVY_SOURCE,'slot3_semantic':'disabled','slot3_enabled':False})
    sum(p.square().sum()for p in source.policy.parameters()).backward()
    source.policy.optimizer.step();source.policy.optimizer.zero_grad(set_to_none=True)
    if head_v2:
        migrate_full_tactic_head_clock(source,clock_contract=dict(schema='full_tactic_head_birth_clock_v1',
            birth_legacy_step=10,new_action_age=1,birth_migration_id=migrated['migration_id'],evidence='fixture'))
    migrate_tactic_only_residual(source);migrate_sprint_only_residual(source)
    sum(p.square().sum()for p in source.policy.parameters()).backward()
    source.policy.optimizer.step();source.policy.optimizer.zero_grad(set_to_none=True)
    old_schema=deepcopy(source.policy.full_tactic_schema)
    norm=dict(kind='fixed_observable_scaling',action_dimensions=[9,3,15],schema=old_schema)
    obs=torch.zeros((3,source.observation_space.shape[0]));obs[:,8434:]=.2
    masks=np.ones((3,27),bool)
    before=snapshot(source.policy,obs,masks)
    params=dict(source.policy.named_parameters());states={n:deepcopy(source.policy.optimizer.state.get(p,{}))for n,p in params.items()}
    hashes=parameter_hashes(source);adam=optimizer_state_hashes(source);rng=capture_rng_state()
    old_counter=source.num_timesteps,source._n_updates
    newnorm,report=migrate_full_tactic_fp_observations(source,normalization=norm)
    assert newnorm['schema']['appended_names'][:-4]==old_schema['appended_names']
    assert newnorm['schema']['appended_names'][-4:]==list(FP_FEATURES)
    assert torch.equal(capture_rng_state()['torch_cpu'],rng['torch_cpu'])
    assert (source.num_timesteps,source._n_updates)==old_counter
    padded={p['name'] for p in report['padded_parameters']}
    assert len(padded)==4
    for name,current in source.policy.named_parameters():
        if name not in padded:
            assert current is params[name]
            assert parameter_hashes(source)[name]==hashes[name]
            assert optimizer_state_hashes(source)['state'].get(name)==adam['state'].get(name)
        else:
            assert torch.equal(current[:,:-4],params[name]) and torch.count_nonzero(current[:,-4:])==0
            for k,v in states[name].items():
                value=source.policy.optimizer.state[current][k]
                assert torch.equal(value if k=='step' else value[:,:-4],v)
                if k!='step':assert torch.count_nonzero(value[:,-4:])==0
    fp=torch.tensor([[0.,1.,1.,1.],[.025,1.,.5,1.],[0.,0.,0.,0.]])
    extended=torch.cat((obs,fp),1)
    for old,new in zip(before,snapshot(source.policy,extended,masks)):
        torch.testing.assert_close(old,new,rtol=0,atol=2e-6)
    source.save(tmp_path/'expanded')
    loaded=MaskablePPO.load(tmp_path/'expanded',env=None,device='cpu')
    assert parameter_hashes(loaded)==parameter_hashes(source)
    assert optimizer_state_hashes(loaded)==optimizer_state_hashes(source)
    frozen,_=frozen_rollout_policy(loaded,device='cpu')
    for old,new in zip(before,snapshot(frozen,extended,masks)):
        torch.testing.assert_close(old,new,rtol=0,atol=2e-6)
    with pytest.raises(ValueError,match='twice'):
        migrate_full_tactic_fp_observations(source,normalization=newnorm)
    with pytest.raises(ValueError):loaded.policy.get_distribution(obs,action_masks=masks)


def test_full_schema_mismatch_rejected_without_mutation(source):
    migrate_full_tactic_policy(source,observation_schema=extended_schema(source),source_action_semantics=ENABLED_HEAVY_SOURCE)
    hashes=parameter_hashes(source)
    norm=dict(kind='fixed_observable_scaling',action_dimensions=[9,3,4],schema=source.policy.full_tactic_schema)
    with pytest.raises(ValueError):migrate_full_tactic_fp_observations(source,normalization=norm)
    assert parameter_hashes(source)==hashes
