"""V2226 frozen rule revision. Same trained weights and stamina fit as V2225."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from sb3_contrib.common.maskable.distributions import MaskableCategorical
from . import release2225 as parent
from .duel_reach2225 import _LIMITS
from .interrupt_guard2226 import interrupt_advice, contract as guard_contract
from .reach_motion2226 import motion_gate
from .space_table import RUN_H, LIGHT
from .sprint_attack_distribution import _DeferredTactic
from .tactic_actions import Tactic

# Use the existing standing R1 reach budget as a conservative admission
# threshold for starting Fire Spear. This is not the reach of its projectile,
# nor a claim about an unmeasured flame blade collision.
SKILL_BUDGET = _LIMITS[LIGHT][0]
RISK_RETAIN = .25


@lru_cache(maxsize=1)
def contract():
    root=Path(__file__).parent
    return sha256(bytes.fromhex(parent.contract()) + bytes.fromhex(guard_contract())
                  + (root/'reach_motion2226.py').read_bytes()
                  + Path(__file__).read_bytes()).hexdigest()


def is_release_policy(policy):
    return (type(policy) is ReleasePolicy and policy.release_contract==contract()
            and tuple(policy.pursuit_weights.shape)==(7,))


class Signals(parent.Signals):
    def read(self, obs):
        prior, old = super().read(obs)
        x = obs.detach().cpu().numpy()
        def c(k):
            return x[:,self.cols[k]]
        # New columns: block a fresh skill, soft risks for Light, running
        # Light, running Heavy and skill. Do not alter a pressed key or release.
        extra = np.zeros((len(x),5),dtype=np.bool_)
        block = np.zeros((len(x),3),dtype=np.bool_)
        d = c('distance_over_20')*20.
        valid = np.logical_and.reduce([c(k)==1 for k in
            ('sample_present','self_valid','enemy_valid','position_valid',
             'control_available','control_state_observed','self_lock_observed','self_locked')])
        start = valid & (c('held_skill')==0) & (c('self_charge_active')==0) & (c('maintenance_active')==0)
        extra[:,0] = start & (d > SKILL_BUDGET)
        for j,row in enumerate(self.clock.scenes(prior)):
            if not valid[j] or not row or not row[0]:
                continue
            s,h,_=row[0]
            if s.distance>2.90 and s.us==parent.RUN:
                at = lambda k:x[j,self.cols[k]-2*self.width]
                dt = float(at('age_fraction')) * self.clock.history_secs
                opening=None
                if .045<=dt<=.165 and at('position_valid')==at('sample_present')==1:
                    opening=(s.distance-20.*float(at('distance_over_20')))/(dt*30.)
                block[j,2]=motion_gate(s,RUN_H,height=h,opening_mpf=opening).block
            advice=interrupt_advice(s,height=h,charged=row[2],observed=x[j],cols=self.cols)
            block[j] |= advice.block[:3]
            extra[j,0] |= start[j] and advice.block[3]
            extra[j,1:]=advice.risk
        z = torch.cat((old,torch.as_tensor(extra,dtype=old.dtype,device=old.device)),dim=1)
        z[:,:3] = torch.maximum(z[:,:3],torch.as_tensor(block,dtype=old.dtype,device=old.device))
        return prior,z


class ReleaseDistribution(parent.ReleaseDistribution):
    """Reuse V2225's compulsory dodge and direction/sprint/stamina choices."""
    def _tactic_categorical(self,logits,masks,*,defer=False,stop_light=False):
        base=super()._tactic_categorical(logits,masks,defer=defer,stop_light=stop_light)
        if self.release is None:
            return base
        z,_=self.release
        affected=z[:,11:].bool().any(1) & masks[:,0]
        if not bool(affected.any()):
            return base
        running=self.running & ~self.jumping & (not stop_light)
        def build():
            # Preserve the parent mask (including forbidden Jump and whiffs).
            q=base.probs
            allow=base.masks.clone()
            allow[:,6:8] &= ~(affected & z[:,11].bool())[:,None]
            r=q.clone()
            risk=torch.stack((torch.where(running,z[:,13],z[:,12]),z[:,14],z[:,14],
                              z[:,15],z[:,15]),dim=1).bool()
            idx=[int(t) for t in (Tactic.LIGHT,Tactic.HEAVY_TAP,Tactic.HEAVY_HOLD,
                                  Tactic.SKILL_TAP,Tactic.SKILL_HOLD)]
            r[:,idx] *= torch.where(affected[:,None] & risk, RISK_RETAIN, 1.)
            r=torch.where(allow,r,0.)
            r[:,0] += (q-r).sum(1)
            return MaskableCategorical(probs=r,masks=allow)
        return _DeferredTactic(build) if defer and self.lazy_conditional_inference else build()


class ReleasePolicy(parent.ReleasePolicy):
    def install_head(self,identity):
        if identity!=contract():
            raise ValueError('V2226 frozen source mismatch')
        super().install_head(parent.contract())
        self.release_contract=identity
        self.release_read=Signals(self.full_tactic_schema)

    def _get_base_action_dist_from_latent(self,latent_pi):
        if type(self.action_dist) is not ReleaseDistribution:
            self.action_dist=ReleaseDistribution(tuple(self.action_space.nvec),
                attack_facing_rule=self.attack_facing_rule,heavy_tap_scope=self.heavy_tap_scope,
                punish_config=self.punish_light_exploration)
        self.action_dist.lazy_conditional_inference=(not self.training and not torch.is_grad_enabled()
            and latent_pi.device.type=='cpu' and latent_pi.shape[0]==1)
        return self.action_dist.proba_distribution(self.action_logits_from_latent(latent_pi)).set_context(
            **self._sprint_attack_context)
