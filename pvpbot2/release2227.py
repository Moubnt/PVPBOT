"""V2227 frozen human-data calibration, applied to each actual tactical branch."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from math import exp

import numpy as np
import torch
from sb3_contrib.common.maskable.distributions import MaskableCategorical

from . import release2225 as parent
from .release2226 import SKILL_BUDGET, RISK_RETAIN
from .defense2227 import defense_advice, contract as defense_contract
from .interrupt_guard2226 import interrupt_advice
from .duel_reach2225 import trapped_in_reach
from .pressure29 import PressureDistribution
from .space_table import LIGHT, ROLL_L, RUN_L, RUN_H, _light
from .reach2227 import observation_advice
from .readout2227 import reserve_features, risk_features
from .sprint_attack_distribution import _DeferredTactic
from .full_tactic_policy import FullTacticMaskablePolicy

@lru_cache(maxsize=1)
def contract():
    root=Path(__file__).parent
    files=('release2227.py','reach2227.py','readout2227.py','guard_reset_option.py',
           'full_tactic_contract.py','full_pvp_env.py','release2226.py')
    return sha256(bytes.fromhex(parent.contract())+bytes.fromhex(defense_contract())
                  + b''.join((root/name).read_bytes() for name in files)).hexdigest()

def is_release_policy(p):
    return (type(p) is ReleasePolicy and p.release_contract==contract() and
            tuple(p.pursuit_weights.shape)==(7,) and tuple(p.decision_weights.shape)==(7,))

def scores(s,points,weights):
    """One shared model for all melee moves; confidence is never a hard gate."""
    k=weights
    reserve=[]
    for cost in (11.,22.,33.):
        if points is None or points>=cost+12.:
            reserve.append(1.)
        else:
            p=1./(1.+exp(-k[5]-k[6]*reserve_features(points,cost)[1]))
            # A reversible preference until the cost would exceed the bar.
            reserve.append(max(.05,1.-p) if points>=cost else .06)
    estimated=[.5]*4
    if s is not None:
        moves=(_light(s.us) if s.us!=parent.RUN else LIGHT,
               ROLL_L if 27110<=s.us<=27113 else RUN_L, RUN_H)
        for i,move in enumerate(moves):
            pred=sum(x*y for x,y in zip(risk_features(s,move),k))
            estimated[i]=1./(1.+exp(-pred))
    return reserve,estimated


class Signals(parent.Signals):
    def read(self, obs, weights):
        prior=self.calibrated_prior(obs)
        x=obs.detach().cpu().numpy()
        k=weights.detach().cpu().tolist()
        def c(name):return x[:,self.cols[name]]
        def required(fields,val=1):return np.logical_and.reduce([c(key)==val for key in fields.split()])
        cap=c('self_max_stamina_over_250')*250
        pts=cap*c('self_stamina_raw_fraction')
        valid=(required('sample_present self_valid control_available control_state_observed')
               & (c('maintenance_active')==0))
        measured=(valid & (c('self_stamina_raw_valid')==1)&((abs(cap-155)<.01)|(abs(cap-135)<.01))
                  & (pts>=0) & (pts<=cap+.01))
        points=np.where(measured,np.rint(pts),0.)
        d=c('distance_over_20')*20
        us,foe=x[:,self.tokens].T
        spatial=valid & required('enemy_valid position_valid self_lock_observed self_locked')
        stable=(spatial & required('facing_valid velocity_valid')
                & required('held_heavy held_skill pending_light pending_heavy pending_roll self_charge_active',0)
                & (abs(c('height_over_5'))<=.032)&(d>.1)&(d<=20.01))
        ground=stable & np.isin(us,self.ids)&np.isin(foe,self.ids)
        clear=ground & required('held_guard self_guard_active self_guard_reset_attack_ready',0)&(c('self_toward_enemy')>.72)
        start=valid & required('held_skill self_charge_active',0)
        # Keep the parent movement fields and the forced-roll bit. Added fields
        # are a skill veto, four retained shares, a stop-R1 veto, and reset.
        z=np.zeros((len(x),19),np.float32)
        z[:,3]=clear & measured & (points>=60+np.maximum(0.,d-8.)*2.) & (d>4.45)
        z[:,4]=clear & (d>4.5) & ((points<=34)|~measured)
        z[:,5]=ground & measured
        z[:,6]=points
        z[:,7]=d
        z[:,8]=c('held_space')
        z[:,9]=np.clip(c('relative_forward_speed_over_15')*15,-8.,8.)
        z[:,12:16]=1.
        z[:,18]=1.
        # Compute a single typed scene, then fall back to current distance for
        # a guard, a missing phase, or a target outside the timing table.
        for j,row in enumerate(self.clock.scenes(prior)):
            if not valid[j]:continue
            s=None; cut=None; defense=None
            if spatial[j] and row and row[0]:
                s,h,_=row[0]
                ctx=dict(height=h,charged=row[2],observed=x[j],cols=self.cols)
                cut=interrupt_advice(s,**ctx)
                defense=defense_advice(s,**ctx)
                z[j,10]=bool(measured[j] and points[j]>0 and
                    (defense.roll or trapped_in_reach(s,height=h,charged=row[2])))
                z[j,16]=defense.block_stop_light
            reach=observation_advice(self,x[j],row) if spatial[j] else None
            reserve,risk=scores(s,float(points[j]) if measured[j] else None,k)
            for i,col in enumerate((0,1,2,11)):
                if i==3 and not start[j]:continue
                block=(bool(reach and reach.block[i]) or bool(cut and cut.block[i])
                       or bool(defense and defense.block[i]))
                if i==3 and spatial[j] and d[j]>SKILL_BUDGET:block=True
                # Exhausted observations clamp the fraction to zero and mark
                # it invalid. Do not spam new skill taps on that ambiguity.
                if not measured[j] or points[j]<=0:block=True
                z[j,col]=block
                scale=reserve[(0,0,1,2)[i]]
                if cut and cut.risk[i]:scale*=RISK_RETAIN
                if reach and reach.risk[i]:
                    scale*=max(.12,min(.42,.50-.50*risk[i]))
                z[j,12+i]=scale
            # GuardHold in this curriculum is a deferred R1, not free Block.
            # It may be considered well before its actual cancel window.
            z[j,17]=not measured[j] or points[j]<11.
            z[j,18]=reserve[0]
        return prior,torch.as_tensor(z,dtype=obs.dtype,device=obs.device)


class ReleaseDistribution(parent.ReleaseDistribution):
    def _tactic_categorical(self,logits,masks,*,defer=False,stop_light=False):
        # Do the final mask and mass transfer once. Retain movement, option
        # release semantics, and the forced Roll in the parent distribution.
        base=PressureDistribution._tactic_categorical(self,logits,masks,defer=defer,stop_light=stop_light)
        if self.release is None:return base
        z,_=self.release
        running=self.running & ~self.jumping & (not stop_light)
        def build():
            allow=masks.clone()
            wait=allow[:,0]
            allow[:,12]=False
            if not bool(allow.any(1).all()):
                raise ValueError('jump-only support is not legal in this deployment')
            if not bool(wait.any()) and not bool(masks[:,12].any()):return base
            light=torch.where(running,z[:,1],z[:,0]).bool()
            if stop_light:light=light|z[:,16].bool()
            allow[:,2] &= ~(wait & light)
            allow[:,3:5] &= ~(wait & z[:,2].bool() & ~self.jumping)[:,None]
            allow[:,6:8] &= ~(wait & z[:,11].bool())[:,None]
            allow[:,10] &= ~(wait & z[:,17].bool())
            q=base.probs
            v=q.clone()
            v[:,2]*=torch.where(wait,torch.where(running,z[:,13],z[:,12]),1.)
            v[:,3:5]*=torch.where(wait,z[:,14],1.)[:,None]
            v[:,6:8]*=torch.where(wait,z[:,15],1.)[:,None]
            v[:,10]*=torch.where(wait,z[:,18],1.)
            v=torch.where(allow,v,0.)
            v[:,0]+=(q-v).sum(1)*wait
            return MaskableCategorical(probs=v,masks=allow)
        return _DeferredTactic(build) if defer and self.lazy_conditional_inference else build()


class ReleasePolicy(parent.ReleasePolicy):
    def install_head(self,identity):
        if identity!=contract():raise ValueError('V2227 source mismatch')
        super().install_head(parent.contract())
        self.release_contract=identity
        self.register_buffer('decision_weights',torch.zeros(7,device=self.pursuit_weights.device))
        self.release_read=Signals(self.full_tactic_schema)

    def _punish_context(self,obs):
        prior,z=self.release_read.read(obs,self.decision_weights)
        ctx=FullTacticMaskablePolicy._punish_context(self,prior)
        ctx['release']=z,self.pursuit_weights
        return ctx

    def _get_base_action_dist_from_latent(self,latent_pi):
        if type(self.action_dist) is not ReleaseDistribution:
            self.action_dist=ReleaseDistribution(tuple(self.action_space.nvec),
                attack_facing_rule=self.attack_facing_rule,heavy_tap_scope=self.heavy_tap_scope,
                punish_config=self.punish_light_exploration)
        self.action_dist.lazy_conditional_inference=(not self.training and not torch.is_grad_enabled()
            and latent_pi.device.type=='cpu' and latent_pi.shape[0]==1)
        return self.action_dist.proba_distribution(self.action_logits_from_latent(latent_pi)).set_context(
            **self._sprint_attack_context)
