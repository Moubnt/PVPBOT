"""A fitted, version-bound correction of the reset mixture, not a legal-action gate.
All inputs are present animation tokens. No reward or future frame at inference.
"""
from pvpbot2.guard_reset_exploration import ResetMixPrior, WHIFF_MIX_VERSION
import math
import numpy as np
import torch

def validated(payload):
    if not isinstance(payload,dict) or set(payload)!={'format','coefficients'} or payload['format']!='reset_odds_v1':
        raise ValueError('unknown reset calibration')
    result={}
    if not isinstance(payload['coefficients'],list) or len(payload['coefficients'])>128:
        raise ValueError('invalid calibration dimension')
    for row in payload['coefficients']:
        if not isinstance(row,list) or len(row)!=3:raise ValueError('wrong coefficient shape')
        u,v,w=row
        if (type(u)!=int or type(v)!=int or not 3<=u<100000 or not 3<=v<100000 or
                type(w)!=float or not math.isfinite(w) or not 0<abs(w)<=1.6 or (u,v) in result):
            raise ValueError('invalid fitted coefficient')
        result[u,v]=w
    return result

class FittedPrior(ResetMixPrior):
    def __init__(self,schema,payload):
        super().__init__(schema)
        self.coefficients=validated(payload)
        self._self_idx=self.cat_start+(self.rows-1)*self.cat_width+self.cat_indices['self_animation_internal_id_token']
        self._enemy_idx=self.cat_start+(self.rows-1)*self.cat_width+self.cat_indices['enemy_animation_internal_id_token']
        self._valid_idx=self.cat_start+(self.rows-1)*self.cat_width+self.cat_indices['enemy_animation_internal_id_valid']
        self._foe_idx=(self.rows-1)*self.width+self.indices['enemy_valid']
    def _mix_context(self,obs,configuration):
        p=super()._mix_context(obs,configuration)
        if configuration['version']!=WHIFF_MIX_VERSION:raise ValueError('wrong mixture origin')
        if not self.coefficients:return p
        numpy=isinstance(obs,np.ndarray)
        # Floating inputs are checked exactly, including the single-row CPU path.
        if numpy and len(obs)==1:
            if not 0.<p[0]<1. or obs[0,self._valid_idx]!=1 or obs[0,self._foe_idx]!=1:return p
            b=self.coefficients.get((obs[0,self._self_idx],obs[0,self._enemy_idx]))
            if b is None:return p
            t=math.exp(b)
            return p*t/(1.+p*(t-1.))
        where=np.where if numpy else torch.where
        valid=(obs[:,self._valid_idx]==1)&(obs[:,self._foe_idx]==1)&(p>0)&(p<1)
        for (a,b),value in self.coefficients.items():
            k=valid&(obs[:,self._self_idx]==a)&(obs[:,self._enemy_idx]==b)
            t=math.exp(value)
            p=where(k,p*t/(1.+p*(t-1.)),p)
        return p

def attach(policy,payload):
    checked=validated(payload)
    if getattr(policy,'guard_reset_exploration',{}).get('version')!=WHIFF_MIX_VERSION:
        raise ValueError('incompatible guard model')
    existing=getattr(policy,'_guard_mix_prior',None)
    if isinstance(existing,FittedPrior):
        if checked!=existing.coefficients:raise ValueError('already loaded different weights')
        return existing
    if existing is not None and type(existing) is not ResetMixPrior:raise ValueError('unexpected guard mixture')
    prior=FittedPrior(policy.full_tactic_schema,payload)
    indices=policy.spacing_light_readout.token_indices.detach().cpu().tolist()
    if indices!=[prior._self_idx,prior._enemy_idx]:raise ValueError('different feature order')
    policy._guard_mix_prior=prior
    return prior
