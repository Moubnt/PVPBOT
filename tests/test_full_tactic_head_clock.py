"""Explicit standard Adam head split; synthetic offline states, no game PPO."""
from copy import deepcopy
import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO

from pvpbot2.checkpoint import capture_rng_state
from pvpbot2.full_tactic_policy import (HEAD_LAYOUT_V1,HEAD_LAYOUT_V2,migrate_full_tactic_policy,
                                      migrate_full_tactic_head_clock)
from pvpbot2.model_migration import parameter_hashes,optimizer_state_hashes
from test_full_tactic_policy import source,extended_schema,ENABLED_HEAVY_SOURCE


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)


@pytest.fixture
def clock_source(source):
    head=source.policy.action_net
    for p in (head.weight,head.bias):source.policy.optimizer.state[p]['step'].fill_(100)
    migration=migrate_full_tactic_policy(source,observation_schema=extended_schema(source),
        source_action_semantics={**ENABLED_HEAVY_SOURCE,'slot3_semantic':'disabled','slot3_enabled':False})
    for _ in range(2):
        # Initialize same-age standard Adam states using simple analytic loss.
        sum(p.square().mean() for p in source.policy.parameters()).backward()
        source.policy.optimizer.step();source.policy.optimizer.zero_grad(set_to_none=True)
    contract={'schema':'full_tactic_head_birth_clock_v1','birth_legacy_step':100,'new_action_age':2,
        'birth_migration_id':migration['migration_id'],'evidence':'synthetic same birth fixture'}
    return source,contract


def observed_cases(model):
    from test_sprint_attack_distribution import _observation
    from pvpbot2.sprint_attack_distribution import sprint_attack_observation_layout
    layout=sprint_attack_observation_layout(model.policy.animation_category_schema)
    rows=[]
    for token,sprint,running,ready in ((0,False,False,False),(4,True,False,False),
        (5,True,True,False),(5,True,True,True),(4,False,False,True)):
        prefix=_observation(layout,token=token,sprint=sprint,running=running)
        rows.append(torch.cat((prefix,torch.tensor([[float(ready),0,0,0]])),dim=1))
    obs=torch.cat(rows)
    mask=np.ones((len(obs),27),bool);mask[0,[13,17,20,23,26]]=False
    return obs,mask


def snapshot(model,obs,mask):
    policy=model.policy
    with torch.no_grad():
        raw=policy.action_net(policy.mlp_extractor.forward_actor(policy.extract_features(obs)))
        dist=policy.get_distribution(obs,action_masks=mask)
        probability=[]
        for d in range(9):
            for s in range(3):
                probability.append(dist.distributions[0].probs[:,d,None]*dist.distributions[1].probs[:,s,None]*
                    dist._tactic_for(torch.full((len(obs),),d),torch.full((len(obs),),s)).probs)
        return raw,torch.stack(probability,1),policy.predict_values(obs)


def test_split_preserves_all_weights_moments_outputs_rng_and_checkpoint(clock_source,tmp_path):
    model,contract=clock_source
    obs,mask=observed_cases(model)
    prior=snapshot(model,obs,mask)
    old=dict(model.policy.named_parameters());oldstate=deepcopy(model.policy.optimizer.state_dict())
    before={name:p.detach().clone() for name,p in old.items()}
    states={name:deepcopy(model.policy.optimizer.state.get(p,{})) for name,p in old.items()}
    counts=model.num_timesteps,model._n_updates
    rng=capture_rng_state();optimizer=model.policy.optimizer
    report=migrate_full_tactic_head_clock(model,clock_contract=contract)
    assert report['legacy_15_Adam_step']==102 and report['new_12_Adam_step']==2
    assert model.policy.optimizer is optimizer
    assert torch.equal(capture_rng_state()['torch_cpu'],rng['torch_cpu'])
    assert (model.num_timesteps,model._n_updates)==counts
    for actual,expected in zip(snapshot(model,obs,mask),prior):torch.testing.assert_close(actual,expected,rtol=0,atol=2e-6)
    current=dict(model.policy.named_parameters())
    for name,p in current.items():
        if not name.startswith('action_net.'):
            assert p is old[name]
            torch.testing.assert_close(p,before[name],rtol=0,atol=0)
            for key,value in states[name].items():torch.testing.assert_close(optimizer.state[p][key],value,rtol=0,atol=0)
    for part in ('weight','bias'):
        main,extra=current['action_net.'+part],current['action_net.'+part+'_extra']
        torch.testing.assert_close(torch.cat((main,extra)),torch.cat((before['action_net.'+part],before['action_net.'+part+'_extra'])),rtol=0,atol=0)
        for key in ('exp_avg','exp_avg_sq'):
            torch.testing.assert_close(torch.cat((optimizer.state[main][key],optimizer.state[extra][key])),
                torch.cat((states['action_net.'+part][key],states['action_net.'+part+'_extra'][key])),rtol=0,atol=0)
    model.save(tmp_path/'clock_v2')
    restored=MaskablePPO.load(tmp_path/'clock_v2',device='cpu',env=None)
    assert restored.policy.full_tactic_head_layout==HEAD_LAYOUT_V2
    assert parameter_hashes(restored)==parameter_hashes(model)
    assert optimizer_state_hashes(restored)==optimizer_state_hashes(model)
    for actual,expected in zip(snapshot(restored,obs,mask),prior):torch.testing.assert_close(actual,expected,rtol=0,atol=2e-6)
    from pvpbot2.frozen_inference import frozen_rollout_policy
    frozen,_=frozen_rollout_policy(restored,device='cpu')
    with torch.no_grad():
        torch.testing.assert_close(frozen.predict_values(obs),restored.policy.predict_values(obs),rtol=0,atol=0)
        actions=torch.tensor([[0,0,0]]*len(obs))
        a=frozen.evaluate_actions(obs,actions,action_masks=mask)
        b=restored.policy.evaluate_actions(obs,actions,action_masks=mask)
        for actual,expected in zip(a,b):torch.testing.assert_close(actual,expected,rtol=0,atol=0)


@pytest.mark.parametrize('fault',('unknown','missing_evidence','wrong_birth','different_extra_age','fractional_step','not_reset_birth','repeated'))
def test_unknown_or_nonsynchronous_birth_fails_without_mutation(clock_source,fault):
    model,contract=clock_source
    if fault=='unknown':contract={}
    elif fault=='missing_evidence':contract.pop('evidence')
    elif fault=='wrong_birth':contract['birth_legacy_step']=99
    elif fault=='different_extra_age':model.policy.optimizer.state[model.policy.action_net.bias_extra]['step']+=1
    elif fault=='fractional_step':model.policy.optimizer.state[model.policy.action_net.weight_extra]['step']+=.5
    elif fault=='not_reset_birth':model.full_tactic_migration_manifest['legacy_slot3_reinitialized_as_new_Heavy']=False
    elif fault=='repeated':migrate_full_tactic_head_clock(model,clock_contract=contract)
    before,adam=parameter_hashes(model),optimizer_state_hashes(model)
    with pytest.raises(ValueError):migrate_full_tactic_head_clock(model,clock_contract=contract)
    assert parameter_hashes(model)==before and optimizer_state_hashes(model)==adam


def test_old_full_checkpoint_default_layout_unchanged(clock_source,tmp_path):
    model,_=clock_source
    assert 'full_tactic_head_layout' not in model.policy_kwargs
    model.save(tmp_path/'old_full')
    old=MaskablePPO.load(tmp_path/'old_full',device='cpu',env=None)
    assert old.policy.full_tactic_head_layout==HEAD_LAYOUT_V1
    assert old.policy.action_net.weight.shape[0]==16 and old.policy.action_net.weight_extra.shape[0]==11
    assert parameter_hashes(old)==parameter_hashes(model)
    assert optimizer_state_hashes(old)==optimizer_state_hashes(model)


def test_new_Heavy_has_gradient_and_exact_standard_Adam_clock_step(clock_source):
    model,contract=clock_source;migrate_full_tactic_head_clock(model,clock_contract=contract)
    obs,mask=observed_cases(model)
    policy=model.policy;head=policy.action_net
    loss=-policy.evaluate_actions(obs[:1],torch.tensor([[0,0,3]]),action_masks=mask[:1])[1].mean()
    gradient=torch.autograd.grad(loss,head.weight_extra)[0]
    assert gradient[0].abs().sum()>0  # HeavyTap is first row of new12.
    group={k:v for k,v in policy.optimizer.param_groups[0].items() if k!='params'}
    reference=torch.nn.Parameter(head.weight_extra.detach().clone())
    reference_optimizer=torch.optim.Adam([reference],**{k:v for k,v in group.items() if k in
        ('lr','betas','eps','weight_decay','amsgrad','maximize','foreach','capturable','differentiable','fused')})
    reference_optimizer.state[reference]=deepcopy(policy.optimizer.state[head.weight_extra])
    policy.optimizer.zero_grad(set_to_none=True)
    head.weight_extra.grad=gradient.clone();reference.grad=gradient.clone()
    policy.optimizer.step();reference_optimizer.step()
    torch.testing.assert_close(head.weight_extra,reference,rtol=0,atol=0)
    assert int(policy.optimizer.state[head.weight_extra]['step'])==3
    assert int(policy.optimizer.state[head.weight]['step'])==102  # no gradient means no old-step change.
    for key,value in reference_optimizer.state[reference].items():
        torch.testing.assert_close(policy.optimizer.state[head.weight_extra][key],value,rtol=0,atol=0)
