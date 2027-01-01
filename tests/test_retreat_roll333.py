import itertools
import pickle
import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO
from pvpbot2.retreat_roll_exploration import VERSION, RetreatPrior, RetreatDistribution, prepare, validate
from pvpbot2.sprint_attack_distribution import SprintAttackDistribution
from pvpbot2.checkpoint import capture_rng_state
from pvpbot2.model_migration import parameter_hashes, optimizer_state_hashes
from tests.test_guard_reset_exploration289 import source, prepare as prepare_full, single_cpu_thread

CFG=dict(version=VERSION,mixture_fraction=.25,threshold_m=4.,displacement_m=3.,horizon_s=.72,margin_m=.1)


def test_exact_joint_probability_entropy_gradient_mask_sampling():
    torch.manual_seed(333)
    logits=torch.randn(4,28,dtype=torch.float64,requires_grad=True)
    base=SprintAttackDistribution((9,3,16)).proba_distribution(logits)
    eligible=torch.tensor([[1,1,1],[0,1,0],[1,1,1],[0,0,0]],dtype=torch.bool)
    dist=RetreatDistribution(base,eligible,.25)
    masks=torch.ones(4,28,dtype=torch.bool);masks[2,13]=False;masks[1,3]=False
    dist.apply_masking(masks)
    actions=torch.tensor(list(itertools.product(range(9),range(3),range(16))))
    logp=torch.stack([dist.log_prob(a.expand(4,-1)) for a in actions],1);p=logp.exp()
    torch.testing.assert_close(p.sum(1),torch.ones(4,dtype=torch.float64))
    entropy=-(p*torch.where(p>0,logp,0)).sum(1)
    torch.testing.assert_close(dist.entropy(),entropy,atol=1e-10,rtol=1e-9)
    g=torch.autograd.grad(dist.entropy().sum(),logits,retain_graph=True)[0]
    exact=torch.autograd.grad(entropy.sum(),logits,retain_graph=True)[0]
    torch.testing.assert_close(g,exact,atol=1e-10,rtol=1e-9);assert torch.isfinite(g).all()
    assert torch.equal(dist.mode(),actions[p.argmax(1)])
    expected=p[:,(actions[:,0]==6)&(actions[:,1]==0)&(actions[:,2]==1)].sum(1)
    observed=torch.zeros(4)
    for _ in range(900):
        a=dist.sample();observed+=((a[:,0]==6)&(a[:,1]==0)&(a[:,2]==1))
        assert a[2,2]!=1
    torch.testing.assert_close(observed/900,expected.float(),atol=.055,rtol=0)
    before=p.detach();dist.apply_masking(masks)
    after=torch.stack([dist.log_prob(a.expand(4,-1)).exp() for a in actions],1)
    torch.testing.assert_close(before,after)
    direction=torch.stack([p[:,actions[:,0]==i].sum(1) for i in range(9)],1)
    torch.testing.assert_close(dist.distributions[0].probs,direction)


def observations(schema):
    prior=RetreatPrior(schema); x=torch.zeros((6,schema['flat_shape'][0]))
    row=x[:,:prior.rows*prior.width].reshape(6,prior.rows,prior.width)[:,-1]
    for n in ['sample_present','self_valid','enemy_valid','position_valid','facing_valid','self_lock_observed',
              'self_locked','velocity_valid','control_state_observed','control_available','pending_observed','self_toward_enemy']:
        row[:,prior.index[n]]=1
    row[:,prior.index['distance_over_20']]=2/20;row[:,prior.index['forward_over_20']]=2/20
    row[1,prior.index['pending_roll']]=1
    row[2,prior.index['position_valid']]=0
    row[3,prior.index['relative_forward_speed_over_15']]=-8/15
    row[4,prior.index['distance_over_20']]=4.1/20
    row[5,prior.index['self_age_over_1']]=.08
    return prior,x


def test_observable_geometry_unknown_closing_and_outside_fail_closed(source):
    prepare_full(source);prior,x=observations(source.policy.full_tactic_schema)
    eligible,predicted=prior.estimate(x,CFG)
    assert eligible[0].all() and not eligible[1:].any()
    n,npred=prior.estimate(x.numpy(),CFG)
    assert np.array_equal(eligible.numpy(),n)
    np.testing.assert_allclose(predicted.numpy(),npred)
    if torch.cuda.is_available():
        g,gpred=prior.estimate(x.cuda(),CFG)
        assert torch.equal(g.cpu(),eligible);torch.testing.assert_close(gpred.cpu(),predicted)


def test_preserved_weights_rng_save_replay_and_real_native_update(source,tmp_path):
    import gymnasium as gym
    prepare_full(source);_,x=observations(source.policy.full_tactic_schema)
    params,adam=parameter_hashes(source),optimizer_state_hashes(source);rng=capture_rng_state()
    with pytest.raises(ValueError,match='offline migration'):prepare(source,CFG)
    prepare(source,CFG,migrate=True)
    assert parameter_hashes(source)==params and optimizer_state_hashes(source)==adam
    assert pickle.dumps(capture_rng_state()['numpy'])==pickle.dumps(rng['numpy'])
    assert torch.equal(capture_rng_state()['torch_cpu'],rng['torch_cpu'])
    masks=np.zeros((6,27),bool);masks[:,[0,3,6,7,9,12,13,14]]=True;masks[1,13]=False
    a,v,lp=source.policy(x,action_masks=masks);ev,elp,h=source.policy.evaluate_actions(x,a,action_masks=masks)
    torch.testing.assert_close(lp,elp);torch.testing.assert_close(v,ev)
    source.save(tmp_path/'model');loaded=MaskablePPO.load(tmp_path/'model',device='cpu')
    _,rlp,rh=loaded.policy.evaluate_actions(x,a,action_masks=masks)
    torch.testing.assert_close(lp,rlp);torch.testing.assert_close(h,rh)
    assert loaded.policy.retreat_roll_exploration==CFG
    from pvpbot2.frozen_inference import frozen_rollout_policy
    frozen,_=frozen_rollout_policy(loaded,device='cpu')
    with torch.no_grad():_,flp,fh=frozen.evaluate_actions(x,a,action_masks=masks)
    torch.testing.assert_close(flp,lp);torch.testing.assert_close(fh,h)
    class Env(gym.Env):
        observation_space=source.observation_space;action_space=source.action_space
        def reset(self,*,seed=None,options=None):self.steps=0;return x[0].numpy().copy(),{}
        def action_masks(self):return masks[0]
        def step(self,action):
            assert masks[0,action[0]] and masks[0,9+action[1]] and masks[0,12+action[2]]
            self.steps+=1;return x[0].numpy().copy(),float(action[2]==1),self.steps==8,False,{}
    loaded.set_env(Env());loaded.n_epochs=1;loaded.learn(total_timesteps=8)
    assert parameter_hashes(loaded)!=params and loaded.num_timesteps==8


@pytest.mark.parametrize('key,value',[('mixture_fraction',float('nan')),('threshold_m',0),('displacement_m',True)])
def test_bad_configuration_rejected(key,value):
    with pytest.raises(ValueError):validate({**CFG,key:value})
