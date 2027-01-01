"""Frozen V2223 backbone with a separately fitted approach and reserve policy.

Only the new checkpoint constructs these classes.  Each tactic is evaluated
on its original conditional branch, before sampling.  No input is rewritten.
"""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from sb3_contrib.common.maskable.distributions import MaskableCategorical

from .duel_reach2225 import judge_reach, trapped_in_reach
from .full_tactic_policy import FullTacticMaskablePolicy
from .ground30_v2 import MOBILE
from .pressure29 import ClockAdapter, PressureDistribution
from .space_table import RUN, LIGHT, RUN_L, RUN_H, ROLL_L
from .sprint_attack_distribution import _DeferredTactic
from .tactic_actions import Tactic


@lru_cache(maxsize=1)
def contract():
    root = Path(__file__).parent
    return sha256(b''.join((root / n).read_bytes() for n in
                          ('release2225.py', 'duel_reach2225.py'))).hexdigest()


def is_release_policy(policy):
    return (type(policy) is ReleasePolicy and policy.release_contract == contract()
            and tuple(policy.pursuit_weights.shape) == (7,))


class Signals:
    """Read only current, local data. Distance is also usable outside the
    calibrated 12 m clock and when an idle animation has no phase estimate.
    """
    def __init__(self, schema):
        self.clock = ClockAdapter(schema)
        layer = schema
        while 'prefix_schema' in schema:
            schema = schema['prefix_schema']
        n, w = schema['short_shape']
        self.cols = {k: (n-1)*w+i for i,k in enumerate(schema['short_names'])}
        while 'prefix_schema' in layer:
            self.cols.update({k:layer['prefix_dimension']+i for i,k in enumerate(layer['appended_names'])})
            layer=layer['prefix_schema']
        self.ids = np.array([i for i,v in enumerate(self.clock.ids) if v in MOBILE])
        self.tokens = self.clock.columns[self.clock.start_data:self.clock.start_data+2]
        self.width = w

    def calibrated_prior(self, obs):
        # Only the legacy metre/TAE lookup expects a 135-point reference.
        # Convert absolute points, never show a false fraction to the actor.
        cap = self.cols['self_max_stamina_over_250']
        frac = self.cols['self_stamina_raw_fraction']
        new = ((obs[:,cap]*250-155).abs() < .01) & (obs[:,self.cols['self_stamina_raw_valid']]==1)
        x = obs.clone()
        x[:,cap] = torch.where(new, 135/250., obs[:,cap])
        x[:,frac] = torch.where(new, (obs[:,frac]*(155./135)).clamp(max=1.), obs[:,frac])
        return x

    def read(self, obs):
        x = obs.detach().cpu().numpy()
        def col(k):
            return x[:,self.cols[k]]
        def allset(names, value=1):
            return np.logical_and.reduce([col(k)==value for k in names.split()])
        cap = col('self_max_stamina_over_250')*250
        pts = cap * col('self_stamina_raw_fraction')
        valid = (allset('sample_present self_valid control_available control_state_observed')
                 & (col('maintenance_active')==0))
        measured = (valid & (col('self_stamina_raw_valid')==1)
                    & ((abs(cap-155)<.01)|(abs(cap-135)<.01)) & (pts>=0) & (pts<=cap+.01))
        distance = col('distance_over_20')*20
        us, enemy = x[:,self.tokens].T
        stable = (valid & allset('enemy_valid position_valid facing_valid self_lock_observed self_locked velocity_valid')
                  & allset('held_heavy held_skill pending_light pending_heavy pending_roll self_charge_active',0)
                  & (abs(col('height_over_5'))<=.032) & (distance>.1) & (distance<=20.01))
        ground = stable & np.isin(us,self.ids) & np.isin(enemy,self.ids)
        # No chase cue on a visible attack, a roll, a guard or an uncertain target.
        clear = (ground & allset('held_guard self_guard_active self_guard_reset_attack_ready',0)
                 & (col('self_toward_enemy')>.72))
        raw = np.where(measured,np.rint(pts),0.)
        prior = self.calibrated_prior(obs)
        blocked = np.zeros((len(x),3),bool)
        trapped = np.zeros(len(x),bool)
        v = col('relative_forward_speed_over_15')*15
        old = self.cols['distance_over_20']-self.width*2
        widening = distance-x[:,old]*20.
        history = ((x[:,self.cols['position_valid']-self.width*2]==1)
                   & (x[:,self.cols['sample_present']-self.width*2]==1))
        # Only the short forecast uses the frame curves. The fallback rejects
        # gross misses on the flat, e.g. a long idle with no valid phase.
        for j,row in enumerate(self.clock.scenes(prior)):
            if row and row[0]:
                s,h,_ = row[0]
                trapped[j] = (measured[j] and raw[j] > 0 and
                              trapped_in_reach(s,height=h,charged=row[2]))
                if s.distance>2.9:
                    opening = None
                    if history[j]:
                        dt = x[j,self.cols['age_fraction']-2*self.width]*self.clock.history_secs
                        if .045<=dt<=.165:
                            opening = float(widening[j]/(dt*30.))
                    moves = (ROLL_L,ROLL_L,0) if s.us in range(27110,27114) else (LIGHT,RUN_L,RUN_H)
                    for k,m in enumerate(moves):
                        if m:
                            blocked[j,k] = judge_reach(s,m,height=h,opening_mpf=opening).block
            if ground[j] and distance[j]>5. and history[j]:
                # Use measured relative closing, including our own motion,
                # only for this deliberately loose fallback.
                approach = max(0.,-float(widening[j]),-float(v[j])*.067)
                if approach<.06 and col('self_toward_enemy')[j]>.90:
                    blocked[j] |= (distance[j] > np.array([5.38,6.65,6.65])+approach*15)
                elif distance[j]>12.:
                    blocked[j] = True
        # Neither a stored bad read nor an underflow is evidence of full stamina.
        budget = 60 + np.maximum(0.,distance-8.)*2.
        drive = clear & measured & (raw>=budget) & (distance>4.45)
        rest = clear & (distance>4.5) & ((raw<=34)|~measured)
        # Safe action deferral, pre-empting low-stamina initiations only.
        # An ongoing combo, roll punish, interrupt or incoming hit stays available.
        free = ground & measured
        data = np.stack([*blocked.T,drive,rest,free,raw,distance,
                         (col('held_space')==1),np.clip(v,-8.,8.),trapped],axis=1)
        return prior, torch.as_tensor(data,dtype=obs.dtype,device=obs.device)


def pursuit_design(z):
    distance, energy = z[:,7],z[:,6]
    return torch.stack([torch.ones_like(distance), ((distance-4.45)/3.).clamp(0.,1.),
                        ((energy-60.)/75.).clamp(0.,1.), (z[:,9]/6.).clamp(-1.,1.)],dim=1)


def risk_design(points, cost, distance):
    return torch.stack([torch.ones_like(points), ((cost+12.-points)/12.).clamp(-4.,4.),
                        ((distance-3.)/3.).clamp(-1.,1.)],dim=-1)


class ReleaseDistribution(PressureDistribution):
    def proba_distribution(self,action_logits):
        self.release = None
        return super().proba_distribution(action_logits)

    def set_context(self, *, release, **kwargs):
        self.release = release
        return super().set_context(**kwargs)

    def apply_masking(self,masks):
        # The environment still owns legality, timing and stamina. Narrow
        # support before sampling, without modifying the logged input mask.
        # The outer retreat mixture adds only legal Keep + Roll triples.
        if self.release is not None and masks is not None:
            z,_ = self.release
            m = torch.as_tensor(masks,dtype=torch.bool,device=z.device).reshape(-1,self.total_logits)
            forced = z[:,10].bool() & m[:,13] & m[:,9] & m[:,:9].any(1)
            if forced.any():
                masks = m.clone()
                masks[forced,10:] = False
                masks[forced,13] = True
        return super().apply_masking(masks)

    def _movement_logits_with_prior(self,dm,sm,tm):
        active,d,s = super()._movement_logits_with_prior(dm,sm,tm)
        z,w = self.release
        # Cover the distance with movement, not an attack command. The guard
        # and roll gates, and the 1/6 s direction cadence, retain priority.
        ready = tm[:,0] & ~tm[:,1]
        chase = z[:,3]*ready
        rest = z[:,4]*ready
        confidence = torch.sigmoid(pursuit_design(z)@w[:4])
        amount = chase * (.45+1.65*confidence) * ((z[:,7]-4.45)/1.6).clamp(0.,1.)
        d = d.clone()
        s = (self._sprint_logits if s is None else s).clone()
        d[:,1] += amount
        d[:,[5,8]] += .26*amount[:,None]
        s[:,1] += 1.15*amount
        # Do not force Space release (it can roll). Pause locomotion to
        # recover if already holding it, or keep walking without a sprint.
        s[:,1] -= 5.*rest
        d[:,0] += 4.5*rest*z[:,8]
        return active,d,s

    def _tactic_categorical(self,logits,masks,*,defer=False,stop_light=False):
        base = super()._tactic_categorical(logits,masks,defer=defer,stop_light=stop_light)
        if self.release is None:
            return base
        z,w = self.release
        running = self.running & ~self.jumping & (not stop_light)
        def build():
            allow = masks.clone()
            allow[:,Tactic.JUMP] = False
            can_wait = allow[:,0]
            if not bool((allow.any(1)).all()):
                raise ValueError('jump-only support is not a valid deployment mask')
            # Wait receives withheld mass. Other options, including valid
            # dodges, do not become more likely due to a rejected attack.
            q = base.probs
            r = q.clone()
            r[:,Tactic.JUMP] = 0.
            block_light = torch.where(running,z[:,1],z[:,0]).bool()
            # Sprint entry can admit the running R2 before running_flag rises.
            # On the ground the deployment HeavyTap scope admits only the
            # running attack. Never turn that into a veto on aerial followups.
            block_heavy = z[:,2].bool() & ~self.jumping
            allow[:,2] &= ~(can_wait & block_light)
            allow[:,3] &= ~(can_wait & block_heavy)
            allow[:,4] &= ~(can_wait & block_heavy)
            costs = q.new_tensor([11.,22.,33.]).expand(len(q),-1)
            cost_risk = risk_design(z[:,6,None].expand_as(costs),costs,z[:,7,None].expand_as(costs))
            danger = torch.sigmoid(cost_risk@w[4:])
            free = z[:,5].bool() & can_wait & ~masks[:,1]
            thin = free[:,None] & (z[:,6,None] < costs+12.)
            scale = torch.where(thin, 1.-.85*danger, 1.)
            r[:,2] *= scale[:,0]
            r[:,3] *= scale[:,1]
            r[:,6] *= scale[:,2]
            r = torch.where(allow,r,0.)
            r[:,0] += ((q-r).sum(1)*can_wait)
            return MaskableCategorical(probs=r,masks=allow)
        return _DeferredTactic(build) if defer and self.lazy_conditional_inference else build()


class ReleasePolicy(FullTacticMaskablePolicy):
    def __init__(self,*args,release_contract,**kwargs):
        # The reference builds a typed, ordered Adam layout and validates it
        # against its exact class. Transfer the complete newly built PyTorch
        # module state (including those same Parameter objects) before adding
        # any buffers. No change to the old class or its source contract.
        backbone = FullTacticMaskablePolicy(*args,**kwargs)
        self.__setstate__(backbone.__getstate__())
        self.install_head(release_contract)

    def install_head(self,identity):
        if identity!=contract():
            raise ValueError('release source does not match the trained policy')
        self.release_contract = identity
        self.register_buffer('pursuit_weights',torch.zeros(7,device=self.device))
        self.release_read = Signals(self.full_tactic_schema)

    def _punish_context(self,obs):
        prior,z = self.release_read.read(obs)
        ctx = super()._punish_context(prior)
        ctx['release'] = z,self.pursuit_weights
        return ctx

    def _get_base_action_dist_from_latent(self,latent_pi):
        if type(self.action_dist) is not ReleaseDistribution:
            self.action_dist = ReleaseDistribution(tuple(self.action_space.nvec),
                attack_facing_rule=self.attack_facing_rule,heavy_tap_scope=self.heavy_tap_scope,
                punish_config=self.punish_light_exploration)
        self.action_dist.lazy_conditional_inference = (not self.training and not torch.is_grad_enabled()
            and latent_pi.device.type=='cpu' and latent_pi.shape[0]==1)
        return self.action_dist.proba_distribution(self.action_logits_from_latent(latent_pi)).set_context(
            **self._sprint_attack_context)
