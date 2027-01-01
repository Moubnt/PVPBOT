"""Direct distance/animation inputs, native gradients and checkpoint contracts."""
from copy import deepcopy
import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.logger import configure
from pvpbot2.spacing_light_readout import SpacingLightReadout, VERSION
from pvpbot2.full_tactic_policy import _validate_defense_roll_readout_optimizer_groups
from pvpbot2.boundary_ppo import BoundaryMaskablePPO
from pvpbot2.model_migration import parameter_hashes,optimizer_state_hashes
from test_distance_local_light_readout import prior, cpu_only, NATIVE_ADAM_STEP
from test_distance_local_roll_learning_rate import (local_model, predecessor, direct_model, model,
    rank1_model, compensated_model, scaled_model, sample, outputs)

def attach(m):
 p=m.policy;p.spacing_light_readout=SpacingLightReadout(p.full_tactic_schema)
 p.spacing_light_readout_version=VERSION
 p.optimizer.param_groups[2]['params'].extend(p.spacing_light_readout.parameters())
 m.policy_kwargs={**m.policy_kwargs,'spacing_light_readout_version':VERSION}
 _validate_defense_roll_readout_optimizer_groups(p,p.optimizer)
 return p.spacing_light_readout

def test_zero_extension_nonzero_roundtrip_and_only_light_changes(prior,tmp_path):
 obs,mask,act=sample(prior);p=prior.policy
 expected=outputs(p,obs,mask,act);old=parameter_hashes(prior);adam=optimizer_state_hashes(prior)
 b=attach(prior)
 assert all(torch.equal(x,y) for x,y in zip(expected,outputs(p,obs,mask,act)))
 assert all(parameter_hashes(prior)[k]==v for k,v in old.items())
 assert optimizer_state_hashes(prior)['state']==adam['state']
 with torch.no_grad():b.net[-1].weight.fill_(.01)
 result=outputs(p,obs,mask,act)
 torch.testing.assert_close(result[0][:,:14],expected[0][:,:14],rtol=0,atol=0)
 torch.testing.assert_close(result[0][:,15:],expected[0][:,15:],rtol=0,atol=0)
 prior.save(tmp_path/'spacing')
 restored=BoundaryMaskablePPO.load(tmp_path/'spacing',device='cpu')
 assert parameter_hashes(restored)==parameter_hashes(prior)
 assert optimizer_state_hashes(restored)==optimizer_state_hashes(prior)
 assert all(torch.equal(x,y) for x,y in zip(result,outputs(restored.policy,obs,mask,act)))
 corrupt=deepcopy(b.state_dict());corrupt['indices'][0]+=1
 with pytest.raises(RuntimeError,match='contract mismatch'):b.load_state_dict(corrupt)

def test_distance_and_phase_receive_native_ppo_gradients(prior,monkeypatch):
 monkeypatch.setattr(torch.optim.Adam,'step',NATIVE_ADAM_STEP)
 b=attach(prior);p=prior.policy;obs,_,_=sample(prior);obs=obs[:1].repeat(2,1)
 # Different current distance and enemy phase; no new raw animation ordinal.
 obs[:,b.indices[2]]=torch.tensor([.15,.25])
 obs[:,b.indices[15]]=torch.tensor([.03,.17])
 mask=np.zeros((2,27),bool);mask[:,[0,9,12,14]]=True;act=torch.tensor([[0,0,2],[0,0,2]])
 with torch.no_grad():values,logp,_=p.evaluate_actions(obs,act,action_masks=mask)
 prior.rollout_buffer.reset()
 for step in range(prior.rollout_buffer.buffer_size):
  i=step%2
  prior.rollout_buffer.add(obs[i:i+1].numpy(),act[i:i+1].numpy(),np.array([1. if i else -1.],np.float32),np.array([True]),values[i:i+1],logp[i:i+1],action_masks=mask[i:i+1])
 prior.rollout_buffer.compute_returns_and_advantage(torch.zeros(1),np.array([True]))
 prior._logger=configure(folder=None,format_strings=[]);prior.n_epochs=1;prior.ent_coef=0.
 MaskablePPO.train(prior)
 assert p.optimizer.state[b.net[-1].weight]['step']>0
 assert torch.count_nonzero(b.net[-1].weight)>0
 assert torch.isfinite(b(obs,p.mlp_extractor.animation_embedding)).all()
 # Learned output has actual paths from both core continuous fields.
 x=obs.clone().requires_grad_(True);b(x,p.mlp_extractor.animation_embedding).sum().backward()
 assert x.grad[:,b.indices[2]].abs().sum()>0
 assert x.grad[:,b.indices[15]].abs().sum()>0

def test_invalid_animation_token_is_categorical_invalid(prior):
 b=attach(prior);obs,_,_=sample(prior)
 with torch.no_grad():b.net[-1].weight.fill_(.01)
 bad=obs.clone();bad[:,b.token_indices]=float('nan')
 explicit=obs.clone();explicit[:,b.token_indices]=2
 torch.testing.assert_close(b(bad,prior.policy.mlp_extractor.animation_embedding),b(explicit,prior.policy.mlp_extractor.animation_embedding),rtol=0,atol=0)
