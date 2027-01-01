"""Explicit Roll extension: state preservation, native paths, and checkpoint roundtrip."""
from copy import deepcopy
import pickle
import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO
from pvpbot2.checkpoint import capture_rng_state
from pvpbot2.full_tactic_policy import (migrate_defense_roll_readout,
    SEMANTIC_ACTOR_FIRST_LR_VERSION, _split_semantic_actor_first_optimizer_groups)
from pvpbot2.frozen_inference import frozen_rollout_policy
from pvpbot2.model_migration import parameter_hashes,optimizer_state_hashes
from test_full_tactic_head_input_scale import model,cases,outputs
from test_semantic_actor_first_learning_rate import rank1_model,compensated_model,scaled_model


@pytest.mark.parametrize('semantic_groups',[False,True])
def test_zero_extension_preserves_old_state_and_native_CPU_roundtrip(model,tmp_path,semantic_groups):
    if semantic_groups:
        model.policy.semantic_actor_first_optimizer_version=SEMANTIC_ACTOR_FIRST_LR_VERSION
        model.policy_kwargs['semantic_actor_first_optimizer_version']=SEMANTIC_ACTOR_FIRST_LR_VERSION
        _split_semantic_actor_first_optimizer_groups(model.policy)
    obs,masks,actions=cases(model)
    expected=outputs(model.policy,obs,masks,actions)
    before,adam=parameter_hashes(model),optimizer_state_hashes(model)
    refs=dict(model.policy.named_parameters());native=model.policy.optimizer
    rng=capture_rng_state()
    report=migrate_defense_roll_readout(model)
    assert report['new_parameter_count']==545 and report['no_training_performed']
    assert model.policy.optimizer is native
    assert all(parameter_hashes(model)[k]==v for k,v in before.items())
    assert optimizer_state_hashes(model)['state']==adam['state']
    assert all(dict(model.policy.named_parameters())[k] is v for k,v in refs.items())
    for group,old in zip(optimizer_state_hashes(model)['groups'],adam['groups']):
        assert {k:v for k,v in group.items() if k!='params'}=={k:v for k,v in old.items() if k!='params'}
        assert group['params'][:len(old['params'])]==old['params']
    after_rng=capture_rng_state()
    assert rng['python']==after_rng['python']
    assert pickle.dumps(rng['numpy'])==pickle.dumps(after_rng['numpy'])
    assert torch.equal(rng['torch_cpu'],after_rng['torch_cpu'])
    for x,y in zip(outputs(model.policy,obs,masks,actions),expected):
        assert x.dtype==y.dtype
        torch.testing.assert_close(x,y,rtol=0,atol=0)
    model.save(tmp_path/'direct_roll')
    restored=MaskablePPO.load(tmp_path/'direct_roll',device='cpu',env=None)
    assert parameter_hashes(restored)==parameter_hashes(model)
    assert optimizer_state_hashes(restored)==optimizer_state_hashes(model)
    frozen,_=frozen_rollout_policy(restored,device='cpu')
    for policy in (restored.policy,frozen):
        for x,y in zip(outputs(policy,obs,masks,actions),expected):
            torch.testing.assert_close(x,y,rtol=0,atol=0)
    with pytest.raises(ValueError):migrate_defense_roll_readout(model)


def test_nonzero_branch_changes_only_Roll_logit_and_respects_saved_masks(model):
    obs,masks,actions=cases(model)
    before=outputs(model.policy,obs,masks,actions)
    migrate_defense_roll_readout(model)
    with torch.no_grad():model.policy.defense_roll_readout.net[-1].bias.fill_(2.)
    after=outputs(model.policy,obs,masks,actions)
    expected=before[0].clone();expected[:,13]+=2.
    torch.testing.assert_close(after[0],expected,rtol=0,atol=0)
    torch.testing.assert_close(after[1],before[1],rtol=0,atol=0)
    with torch.no_grad():
        sampled,value,lp=model.policy(obs,action_masks=masks)
        v2,lp2,ent=model.policy.evaluate_actions(obs,sampled,action_masks=masks)
        torch.testing.assert_close(value,v2,rtol=0,atol=0)
        torch.testing.assert_close(lp,lp2,rtol=0,atol=0)
        dist=model.policy.get_distribution(obs,action_masks=masks)
        assert dist.distributions[2].probs[0,1]==0 and dist.distributions[2].probs[2,1]==0
        torch.testing.assert_close(ent,dist.entropy(),rtol=0,atol=0)
    # Native evaluate_actions carries gradient to new parameters; masked Roll
    # remains unavailable. No custom update or imitation target is introduced.
    chosen=torch.zeros_like(actions);chosen[1,2]=1;chosen[3,2]=1
    _,lp,_=model.policy.evaluate_actions(obs,chosen,action_masks=masks)
    (-lp.mean()).backward()
    grad=model.policy.defense_roll_readout.net[-1].bias.grad
    assert torch.isfinite(grad).all() and grad.abs().max()>0


def test_nonempty_rollout_is_rejected_without_mutation(model):
    before=parameter_hashes(model)
    model.rollout_buffer.pos=1
    with pytest.raises(ValueError):migrate_defense_roll_readout(model)
    assert parameter_hashes(model)==before
    assert model.policy.defense_roll_readout_version is None


def test_rank1_internal_FP64_weights_do_not_promote_output_distribution(rank1_model):
    model=rank1_model
    obs,masks,actions=cases(model)
    before=outputs(model.policy,obs,masks,actions)
    assert model.policy.action_net.weight.dtype==torch.float64
    assert before[0].dtype==torch.float32
    migrate_defense_roll_readout(model)
    assert model.policy.defense_roll_readout.net[0].weight.dtype==torch.float32
    for x,y in zip(outputs(model.policy,obs,masks,actions),before):
        assert x.dtype==y.dtype
        torch.testing.assert_close(x,y,rtol=0,atol=0)
