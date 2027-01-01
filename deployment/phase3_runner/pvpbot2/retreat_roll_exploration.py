"""Observable retreat estimate and exact masked joint exploration, revision333.

No collision/safety claim: the fixed measured displacement is only an exploration
cue. The existing Roll mask remains authoritative. No new observation or weights.
"""
from copy import deepcopy
import math
import numpy as np
import torch
from sb3_contrib.common.maskable.distributions import MaskableDistribution

VERSION = 'retreat_roll_distance_mixture333_v1'
DIRECTIONS = (3, 6, 7)  # S, SA, SD


def validate(value):
    if value is None: return None
    keys={'version','mixture_fraction','threshold_m','displacement_m','horizon_s','margin_m'}
    if not isinstance(value,dict) or set(value)!=keys or value['version']!=VERSION:
        raise ValueError('unsupported retreat roll exploration')
    for key,lo,hi in [('mixture_fraction',0,.35),('threshold_m',3.7,5),('displacement_m',1,4),
                      ('horizon_s',.4,1),('margin_m',0,.5)]:
        x=value[key]
        if isinstance(x,bool) or not isinstance(x,(float,int)) or not math.isfinite(x) or not lo<=x<=hi:
            raise ValueError('invalid retreat roll '+key)
    return deepcopy(value)


class RetreatPrior:
    def __init__(self,schema):
        while 'short_names' not in schema: schema=schema['prefix_schema']
        self.rows,self.width=schema['short_shape']
        names=['sample_present','self_valid','enemy_valid','self_age_over_1','enemy_age_over_1',
               'position_valid','facing_valid','self_lock_observed','self_locked','velocity_valid',
               'distance_over_20','forward_over_20','right_over_20','height_over_5',
               'relative_forward_speed_over_15','relative_right_speed_over_15','self_speed_over_15',
               'control_state_observed','control_available','maintenance_active','pending_observed',
               'pending_roll','pending_light','pending_heavy','self_toward_enemy']
        self.index={n:schema['short_names'].index(n) for n in names}

    def estimate(self,obs,cfg):
        # numpy avoids many tiny torch kernels on the live batch-one CPU path.
        is_tensor=isinstance(obs,torch.Tensor)
        cpu=is_tensor and obs.device.type=='cpu'
        x=obs.detach().numpy() if cpu else obs
        xp=np if isinstance(x,np.ndarray) else torch
        row=x[:,:self.rows*self.width].reshape(-1,self.rows,self.width)[:,-1,:]
        c=lambda n:row[:,self.index[n]]
        valid=xp.isfinite(row).all(axis=1) if xp is np else torch.isfinite(row).all(dim=1)
        for n in ['sample_present','self_valid','enemy_valid','position_valid','facing_valid','self_lock_observed',
                  'self_locked','velocity_valid','control_state_observed','control_available','pending_observed']:
            valid=valid & (c(n)==1)
        for n in ['maintenance_active','pending_roll','pending_light','pending_heavy']:valid=valid & (c(n)==0)
        for n in ['self_age_over_1','enemy_age_over_1']: valid=valid & (c(n)>=0) & (c(n)<=.075)
        d=c('distance_over_20')*20;f=c('forward_over_20')*20;side=c('right_over_20')*20
        valid=valid & (d>0) & (d<=cfg['threshold_m']) & (abs(c('height_over_5'))<=.1) & (c('self_toward_enemy')>=.85)
        vf=c('relative_forward_speed_over_15')*15;vr=c('relative_right_speed_over_15')*15
        # Relative velocity already contains own movement; own speed provides a
        # conservative upper bound for observed opponent inward speed.
        radial=(f*vf+side*vr)/xp.maximum(d,1e-6) if xp is np else (f*vf+side*vr)/d.clamp_min(1e-6)
        closing=xp.maximum(-radial+c('self_speed_over_15')*15,0) if xp is np else (-radial+c('self_speed_over_15')*15).clamp_min(0)
        valid=valid & (abs(c('relative_forward_speed_over_15'))<1) & (abs(c('relative_right_speed_over_15'))<1) & (c('self_speed_over_15')>=0) & (c('self_speed_over_15')<1)
        length=cfg['displacement_m'];diag=length/math.sqrt(2)
        distances=[xp.sqrt((f+length)**2+side**2),xp.sqrt((f+diag)**2+(side-diag)**2),xp.sqrt((f+diag)**2+(side+diag)**2)]
        predicted=xp.stack(distances,axis=1) if xp is np else torch.stack(distances,dim=1)
        predicted=predicted-closing[:,None]*cfg['horizon_s']-cfg['margin_m']
        eligible=valid[:,None] & (predicted>cfg['threshold_m'])
        if cpu:return torch.as_tensor(eligible,device=obs.device),torch.as_tensor(predicted,device=obs.device,dtype=obs.dtype)
        return eligible,predicted


class RetreatDistribution(MaskableDistribution):
    """q=(1-a)p+a*Uniform(legal eligible retreat/Keep/Roll triples)."""
    def __init__(self,base,eligible,fraction):
        super().__init__();self.base=base;self.eligible=eligible;self.fraction=fraction
        self.action_dims=base.action_dims
        self.apply_masking(None,initial=True)

    def apply_masking(self,masks,initial=False):
        if not initial:self.base.apply_masking(masks)
        legal=self.eligible.clone()
        if masks is not None:
            m=torch.as_tensor(masks,device=legal.device,dtype=torch.bool).reshape(-1,sum(self.action_dims))
            legal=legal & m[:,list(DIRECTIONS)] & m[:,9,None] & m[:,13,None]
        else:
            for i,di in enumerate(DIRECTIONS):
                for dist,index in [(self.base.distributions[0],di),(self.base.distributions[1],0),(self.base.distributions[2],1)]:
                    if dist.masks is not None:legal[:,i] &= dist.masks[:,index]
        self.legal=legal;self.alpha=legal.any(1).to(self.base.distributions[0].probs.dtype)*self.fraction
        self.target=legal.to(self.alpha.dtype)/legal.sum(1).clamp_min(1)[:,None]

    def _actions(self,i):
        a=torch.zeros((len(self.alpha),3),device=self.alpha.device,dtype=torch.long);a[:,0]=DIRECTIONS[i];a[:,2]=1;return a

    def _target_mass(self,actions):
        d,s,t=actions.long().unbind(1)
        return sum(self.target[:,i]*(d==di)*(s==0)*(t==1) for i,di in enumerate(DIRECTIONS))

    def log_prob(self,actions):
        lp=self.base.log_prob(actions);add=self.alpha*self._target_mass(actions)
        return torch.logaddexp(torch.log1p(-self.alpha)+lp,torch.where(add>0,add.clamp_min(torch.finfo(add.dtype).tiny).log(),-torch.inf))

    def entropy(self):
        a=self.alpha;scale=1-a
        h=scale*self.base.entropy()-scale*torch.log1p(-a)
        for i in range(3):
            lp=self.base.log_prob(self._actions(i));p=lp.exp();old=scale*p;new=old+a*self.target[:,i]
            # xlogx defined at zero; no NaN gradients from masked outcomes.
            xlog=lambda x:x*x.clamp_min(torch.finfo(x.dtype).tiny).log()
            h=h+xlog(old)-xlog(new)
        return h

    def sample(self):
        ordinary=self.base.sample()
        if not self.legal.any():return ordinary
        fallback=self.target.clone();fallback[:,0]+=~self.legal.any(1)
        chosen=torch.distributions.Categorical(probs=fallback).sample()
        direction=torch.as_tensor(DIRECTIONS,device=chosen.device)[chosen]
        target=torch.stack((direction,torch.zeros_like(direction),torch.ones_like(direction)),1)
        branch=torch.rand_like(self.alpha)<self.alpha
        return torch.where(branch[:,None],target,ordinary)

    def mode(self):
        candidates=[self.base.mode()]+[self._actions(i) for i in range(3)]
        lp=torch.stack([self.log_prob(a) for a in candidates],1)
        all_actions=torch.stack(candidates,1)
        return all_actions[torch.arange(len(lp),device=lp.device),lp.argmax(1)]

    @property
    def distributions(self):
        # Exact direction and sprint marginals; tactic marginal requires the
        # base conditional expectation (27 pairs), used only in diagnostics.
        d=self.base.distributions[0].probs*(1-self.alpha[:,None])
        for i,di in enumerate(DIRECTIONS):d=d+torch.nn.functional.one_hot(torch.tensor(di,device=d.device),9)* (self.alpha*self.target[:,i])[:,None]
        s=self.base.distributions[1].probs*(1-self.alpha[:,None]);s=s+torch.nn.functional.one_hot(torch.tensor(0,device=s.device),3)*self.alpha[:,None]
        # Diagnostic consumers historically inspect base tactic categorical;
        # retain it explicitly; true joint probabilities are log_prob above.
        return [torch.distributions.Categorical(probs=d),torch.distributions.Categorical(probs=s),self.base.distributions[2]]

    def direction_entropy(self):return self.distributions[0].entropy()
    def proba_distribution_net(self,*a,**k):raise NotImplementedError
    def proba_distribution(self,*a,**k):raise NotImplementedError
    def actions_from_params(self,*a,**k):raise NotImplementedError
    def log_prob_from_params(self,*a,**k):raise NotImplementedError


def prepare(model,configuration,*,migrate=False):
    value=validate(configuration);before=validate(getattr(model.policy,'retreat_roll_exploration',None))
    if model.policy_kwargs.get('retreat_roll_exploration')!=before:raise ValueError('saved retreat contract differs')
    if value==before:return None
    if not migrate:raise ValueError('retreat exploration requires explicit offline migration')
    if getattr(model,'rollout_buffer',None) is not None:model.rollout_buffer.reset()
    model._last_obs=None;model.policy.retreat_roll_exploration=deepcopy(value)
    model.policy_kwargs={**model.policy_kwargs,'retreat_roll_exploration':deepcopy(value)}
    return dict(before=before,after=value,new_PPO=0,weights_Adam_RNG_unchanged=True,old_rollouts_reused=False)
