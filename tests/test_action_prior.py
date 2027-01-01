"""CPU synthetic checks for explicit prior initialization, never live training."""
import math
import pickle

import gymnasium as gym
import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO

from pvpbot2.action_prior import ROLL_LOGIT_INDEX, VARIANT, migrate_roll_prior
from pvpbot2.checkpoint import capture_rng_state, load_checkpoint, save_checkpoint
from pvpbot2.layernorm_policy import FirstLayerNormMaskablePolicy, migrate_first_layernorm
from pvpbot2.model_migration import optimizer_state_hashes, parameter_hashes


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    def forbidden(*args,**kwargs):raise AssertionError('No CUDA access in CPU toy tests')
    monkeypatch.setattr(torch.cuda,'init',forbidden)
    monkeypatch.setattr(torch.cuda,'get_rng_state_all',forbidden)
    torch.set_num_threads(1)


class ToyEnv(gym.Env):
    observation_space=gym.spaces.Box(-1,1,(8,),np.float32)
    action_space=gym.spaces.MultiDiscrete([9,3,4])
    def __init__(self):self.tick=0
    def observation(self):
        return np.asarray([(-1)**self.tick,.2,.3,-.4,self.tick/4,.6,-.7,.8],np.float32)
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed);self.tick=0
        return self.observation(),{}
    def action_masks(self):
        mask=np.zeros(16,dtype=bool);mask[[0,9,12,13]]=True
        return mask
    def step(self,action):
        reward=1.0 if int(action[2])==self.tick%2 else -1.0
        self.tick+=1
        return self.observation(),reward,self.tick==4,False,{}


def detached(tmp_path,variant='native'):
    model=MaskablePPO('MlpPolicy',ToyEnv(),device='cpu',seed=731,
        n_steps=16,batch_size=16,n_epochs=1,policy_kwargs={'net_arch':[16,16]})
    model.learn(16)  # Actual Adam state, only from a tiny synthetic task.
    model.boundary_policy_version=15
    model.save(tmp_path/'native.zip')
    model=MaskablePPO.load(tmp_path/'native.zip',env=None,device='cpu')
    if variant=='layernorm':
        migrate_first_layernorm(model)
        model.set_env(ToyEnv());model.learn(16,reset_num_timesteps=False)
        model.save(tmp_path/'layernorm.zip')
        model=MaskablePPO.load(tmp_path/'layernorm.zip',env=None,device='cpu')
    assert model.get_env() is None and model.policy.optimizer.state
    return model


def rng_signature():
    state=capture_rng_state();assert state['torch_cuda'] is None
    state['torch_cpu']=state['torch_cpu'].numpy().tobytes()
    return pickle.dumps(state)


def evaluate(model,*,p0=False):
    observation=torch.linspace(-1,1,32).reshape(4,8)
    masks=np.ones((4,16),dtype=bool)
    masks[:,12:]=False;masks[:,12]=True;masks[:,14 if p0 else 13]=True
    with torch.inference_mode():
        values=model.policy.predict_values(observation).clone()
        parts=model.policy.get_distribution(observation,action_masks=masks).distributions
        probabilities=[part.probs.clone() for part in parts]
    return values,probabilities


def evidence():
    return {'verified_by_caller':True,'source':'synthetic-toy-fixture-not-game-calibration'}


def apply(model,target=.3):
    reference=float(evaluate(model)[1][2][0,1])
    return migrate_roll_prior(model,reference_probability=reference,target_probability=target,
                              calibration_evidence=evidence())


@pytest.mark.parametrize('variant',['native','layernorm'])
def test_only_bias13_changes_odds_preserving_objects_adam_rng_and_p0(tmp_path,variant):
    model=detached(tmp_path,variant)
    parameters=dict(model.policy.named_parameters())
    hashes=parameter_hashes(model);states=optimizer_state_hashes(model)
    optimizer=model.policy.optimizer;bias=model.policy.action_net.bias.detach().clone()
    counts=(model.num_timesteps,model._n_updates,model._episode_num,model.boundary_policy_version)
    architecture=getattr(model,'architecture_migration_manifest',None)
    before=evaluate(model);p0_before=evaluate(model,p0=True)
    old_buffer=model.rollout_buffer;old_buffer.pos=16;old_buffer.full=True
    model._last_obs=np.ones((1,8),np.float32);model._last_original_obs=np.zeros((1,8),np.float32)
    rng=rng_signature()
    manifest=apply(model)
    assert rng_signature()==rng
    assert model.policy.optimizer is optimizer
    assert optimizer_state_hashes(model)==states
    assert all(dict(model.policy.named_parameters())[k] is v for k,v in parameters.items())
    assert all(parameter_hashes(model)[k]==v for k,v in hashes.items() if k!='action_net.bias')
    actual_delta=model.policy.action_net.bias.detach()-bias
    assert torch.count_nonzero(actual_delta)==1 and actual_delta[ROLL_LOGIT_INDEX]<0
    assert actual_delta[ROLL_LOGIT_INDEX].item()==pytest.approx(manifest['delta_logit'],abs=2e-7)
    assert counts==(model.num_timesteps,model._n_updates,model._episode_num,model.boundary_policy_version)
    assert getattr(model,'architecture_migration_manifest',None)==architecture
    assert model.rollout_buffer is not old_buffer and model.rollout_buffer.pos==0 and not model.rollout_buffer.full
    assert model._last_obs is None and model._last_original_obs is None and model._last_episode_starts.all()
    after=evaluate(model)
    old_odds=before[1][2][:,1]/before[1][2][:,0]
    new_odds=after[1][2][:,1]/after[1][2][:,0]
    torch.testing.assert_close(new_odds,old_odds*math.exp(manifest['delta_logit']),atol=2e-7,rtol=2e-6)
    assert after[1][2][0,1].item()==pytest.approx(.3,abs=2e-7)
    torch.testing.assert_close(before[0],after[0],atol=0,rtol=0)
    for i in (0,1):torch.testing.assert_close(before[1][i],after[1][i],atol=0,rtol=0)
    p0_after=evaluate(model,p0=True)
    torch.testing.assert_close(p0_before[0],p0_after[0],atol=0,rtol=0)
    for old,new in zip(p0_before[1],p0_after[1]):
        # Native masking renormalizes logits: allow ordinary float32 roundoff.
        torch.testing.assert_close(old,new,atol=2e-7,rtol=1e-6)
    assert not manifest['forward_function_preserved'] and manifest['new_SGD_updates']==0
    assert not manifest['probability_floor_or_clamp'] and not manifest['masks_changed']
    assert model.exploration_variant==VARIANT and VARIANT in model.policy_variant


@pytest.mark.parametrize('variant',['native','layernorm'])
def test_native_save_and_complete_checkpoint_restore_adam_rng_variant(tmp_path,variant):
    model=detached(tmp_path,variant);manifest=apply(model,target=.2)
    values,probabilities=evaluate(model)
    model.save(tmp_path/'prior_native.zip')
    loaded=MaskablePPO.load(tmp_path/'prior_native.zip',env=None,device='cpu')
    assert type(loaded.policy) is type(model.policy)
    assert parameter_hashes(loaded)==parameter_hashes(model)
    assert optimizer_state_hashes(loaded)==optimizer_state_hashes(model)
    assert loaded.exploration_migration_manifest==manifest and loaded.policy_variant==model.policy_variant
    actual_values,actual_probabilities=evaluate(loaded)
    torch.testing.assert_close(values,actual_values,atol=0,rtol=0)
    for old,new in zip(probabilities,actual_probabilities):torch.testing.assert_close(old,new,atol=0,rtol=0)
    normalizer={'kind':'fixed_observable_scaling','schema':{'flat_shape':[8]},'action_dimensions':[9,3,4]}
    rng=rng_signature()
    path=save_checkpoint(model,tmp_path/'prior_full',fixed_normalization=normalizer,
                         manifest={'exploration_migration':manifest})
    restored,metadata,_=load_checkpoint(path,env=None,device='cpu')
    assert rng_signature()==rng
    assert metadata['normalization']['config']==normalizer
    assert restored.exploration_migration_manifest==manifest
    assert parameter_hashes(restored)==parameter_hashes(model)
    assert optimizer_state_hashes(restored)==optimizer_state_hashes(model)


def test_native_toy_ppo_freely_updates_shifted_bias(tmp_path):
    model=detached(tmp_path,'layernorm');apply(model,target=.2)
    bias=model.policy.action_net.bias
    old_bias=bias.detach().clone();old_step=model.policy.optimizer.state[bias]['step'].item()
    old_updates,old_samples=model._n_updates,model.num_timesteps
    model.set_env(ToyEnv());model.learn(16,reset_num_timesteps=False)
    assert not torch.equal(bias.detach()[ROLL_LOGIT_INDEX],old_bias[ROLL_LOGIT_INDEX])
    assert model.policy.optimizer.state[bias]['step'].item()==old_step+1
    assert model._n_updates==old_updates+1 and model.num_timesteps==old_samples+16
    assert type(model.policy) is FirstLayerNormMaskablePolicy


@pytest.mark.parametrize('case',['attached','repeated','_optimizer_tainted','_architecture_migration_failed',
                               '_observation_migration_failed','_exploration_migration_failed','_batch_ready',
                               'wrong_actions','wrong_optimizer'])
def test_rejects_active_pending_partial_repeated_or_incompatible_without_mutation(tmp_path,case):
    model=detached(tmp_path)
    if case=='attached':model.set_env(ToyEnv())
    elif case=='repeated':apply(model)
    elif case=='wrong_actions':model.action_space=gym.spaces.MultiDiscrete([9,3,5])
    elif case=='wrong_optimizer':model.policy.optimizer=torch.optim.SGD(model.policy.parameters(),lr=.001)
    else:setattr(model,case,True)
    parameters=parameter_hashes(model);state=optimizer_state_hashes(model);rng=rng_signature()
    with pytest.raises(ValueError):
        migrate_roll_prior(model,reference_probability=.7,target_probability=.2,calibration_evidence=evidence())
    assert parameter_hashes(model)==parameters and optimizer_state_hashes(model)==state and rng_signature()==rng


@pytest.mark.parametrize('reference,target,proof',[
    (0,.2,evidence()),(1,.2,evidence()),(float('nan'),.2,evidence()),(.7,0,evidence()),
    (.7,1,evidence()),(.7,float('inf'),evidence()),(True,.2,evidence()),(.7,.7,evidence()),
    (.7,.8,evidence()),(.7,.2,{}),(.7,.2,{'source':'unverified','verified_by_caller':False}),
    (.7,.2,{'source':'','verified_by_caller':True}),
])
def test_bad_probabilities_or_unverified_calibration_are_rejected(tmp_path,reference,target,proof):
    model=detached(tmp_path);parameters=parameter_hashes(model);rng=rng_signature()
    with pytest.raises(ValueError):
        migrate_roll_prior(model,reference_probability=reference,target_probability=target,calibration_evidence=proof)
    assert parameter_hashes(model)==parameters and rng_signature()==rng
