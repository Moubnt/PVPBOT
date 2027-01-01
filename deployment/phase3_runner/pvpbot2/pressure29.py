"""Opt-in V1988-derived pressure prior for the thrust mirror, policy and PPO.

No action overrides or future opponent data. Each proposal competes on the
actual branch of the existing conditional distribution. No change to masks.
"""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from sb3_contrib.common.maskable.distributions import MaskableCategorical

from . import escape29, catch29
from .punish_light_exploration import PunishLightDistribution, TimingPrior, digest, validate_config
from .space_policy import OUTPUTS, VERSION, validate, tactic_distribution
from .space_table import FREE, IDLE, LIGHT, RUN, RUN_H, ROLL_L
from .three28 import Three28, Adapter, punish as measured_punish, heavy_risk

_GROUNDED = FREE | {10026020,10026030}
_STUN = {5000,5001,5002}
_ROLL = {27110,27111,27112,27113}


class ClockAdapter(Adapter):
    """History bins are not decision ticks. Use ages, not an assumed 30 Hz."""
    def _scenes(self,x):
        rows=super()._scenes(x)
        past=x[:,-54:].reshape(len(x),18,3)
        seconds=past[:,:,2]*self.history_secs
        valid=(past[:,:,0]==1)&(past[:,:,1]==1)&np.isfinite(seconds)
        dt=np.diff(seconds,axis=1,prepend=0.)
        uninterrupted=np.logical_and.accumulate(valid&(dt>0)&(dt<=.089),axis=1)
        reached=(uninterrupted&(seconds>=.54)&(seconds<=.70)).any(axis=1)
        held=(x[:,-56]==1)&reached
        return [(row[0],row[1],bool(h)) if row is not None else None
                for row,h in zip(rows,held)]


def punish(snap,charged,energy):
    """Single-frame movement and attack scores. Never predict a later input.

    The archived 166 human practice bouts contain safe stop-R1s from walk
    and brake. Sustained sprint -> stop versus R2 was frequently too late.
    """
    s,h,keys=snap
    st=energy*135.
    if s.enemy not in (LIGHT, RUN_H) or abs(h)>.12 or s.committed or st<9.5:
        return 0.,0.
    step,now,stop=measured_punish(snap,charged,energy)
    # A threat pointing away from us on the first few frames can still
    # pivot. Prefer only a weak stop when already beyond straight reach.
    if (s.enemy==LIGHT and s.us in _GROUNDED-{RUN} and .45<=s.enemy_f<=3.10
            and 4.30<=s.distance<=4.89 and s.our_cos>=.955 and .48<=s.enemy_cos<.86
            and -.095<=s.our_speed<=.025 and abs(s.enemy_speed)<.105 and s.enemy_side<.27):
        return step,.32
    if s.our_cos<.85 or s.enemy_cos<.75 or s.our_side>.15 or s.enemy_side>.15:
        return step,max(now,stop)
    d,f=s.distance,s.enemy_f
    mobile=s.us in _GROUNDED
    if s.enemy==LIGHT:
        # Early range exits. Refresh with observed locomotion on the next row.
        if mobile and charged and f<=2.6 and 3.48<=d<=4.46 and s.our_speed<.08 and st>=19:
            step=max(step,.58 if s.our_speed<.015 else .32)
        if (mobile and s.us!=RUN and f<=3.55 and s.our_cos>=.93 and s.enemy_cos>=.86
            and -.14<=s.our_speed<=.052 and -.12<=s.enemy_speed<=.10):
            # Approximate two-frame braking movement. Positive means closing.
            brake=d-1.7*s.our_speed
            if 4.20<=brake<=4.98 and f>=.40:
                center=4.38<=brake<=4.76 and f<=2.65
                stop=max(stop,.78 if center else .43)
            elif 4.06<=brake<4.20 and s.our_speed<-.045 and f<=2.6:
                stop=max(stop,.27)
    elif mobile and charged and f<=4.6 and 4.68<=d<=6.35 and s.our_speed<.055 and st>=24:
        step=max(step,.74)
    if s.enemy==RUN_H and s.us==RUN and s.our_speed<-.07:
        # U2 prior is insufficient for a running R2 stop, even for correct
        # timing. Use the rollout to evaluate the subsequent brake instead.
        stop=0.
    return step,max(now,stop)


class Pressure:
    feature_names=('catch_r1','catch_r2','exit_strong','exit_possible','heavy_exit',
                   'step_out','punish','pressure','reserve_jump','pressure29')
    adapter=ClockAdapter

    def __init__(self):
        code=b''.join(Path(__file__).with_name(k+'.py').read_bytes()for k in
          ('pressure29','catch29','three28','full_tactic_policy','full_tactics'))
        self.digest=sha256(code+bytes.fromhex(Three28().digest)+bytes.fromhex(escape29.digest())).hexdigest()

    @staticmethod
    def features(row):
        if row is None:return (0.,)*10
        snap,energy,charged=row
        st=135.*energy
        if snap is None:
            # Still know our own energy. A missing target is not a cue to attack.
            return (0.,)*8+(.99 if st<35 else .60,0.)
        s,h,keys=snap
        d=s.distance
        plausible=(st>=38 and s.our_cos>.956 and 2.72<=d<=4.55 and s.enemy_speed>=-.05
                   and (s.enemy in _GROUNDED|_STUN or (s.enemy in _ROLL and s.enemy_f>=14.)) and abs(h)<.14)
        waste=.45 if plausible else (.995 if st<33 or s.our_cos<.935 else .935)
        if s.committed or abs(h)>.25:
            return (0.,)*8+(waste,0.)
        light,heavy=catch29.advise(snap,energy)
        retreat,hit=punish(snap,charged,energy)
        strong,weak=escape29.features(snap) if not (light or heavy or hit) else (0.,0.)
        out=heavy_risk(snap)
        # Compare a short continuation of the *observed* motion to the
        # edge. Aim for a band, ensure no distance reward for a stalemate.
        press=0.
        if (st>=27 and .65<=s.our_cos and s.us in _GROUNDED|_STUN and
            not (light or heavy or hit or retreat) and d<10. and
            (s.enemy in _GROUNDED|_STUN or (s.enemy in _ROLL and s.enemy_f>=3.)
             or (s.enemy==LIGHT and s.enemy_f>=19.5 and s.enemy_speed<.03))):
            predicted=d-3.0*max(-.19,min(.19,s.enemy_speed))-2.*max(0.,s.our_speed)
            press=min(1.,max(0.,(predicted-3.18)/1.30))
            if s.enemy_speed<-.055 and d>=2.45:press=max(press,.60)
            if st<42:press*=.45
            if s.us in _STUN and s.our_f<5.:press=0.
        # An already observed running heavy can beat an attempted late R1.
        # Preserve the roll branch. Do not apply to a chain or a guard reset.
        interrupt=0.
        if s.enemy==RUN_H and s.us in _GROUNDED and abs(h)<=.13:
            if 3.20<=d<=5.85 and 2.5<=s.enemy_f<14 and s.enemy_cos>.79 and s.enemy_speed>=-.02:
                interrupt=.8 if s.enemy_f>=4. else .42
        return (light,heavy,strong,weak,out,retreat,hit,press,waste,interrupt)


def configuration(press=1.28,jump=1.,risk=1.,attack=1.):
    # Matrix is defined per half-odds update for Light. Its final log odds
    # adjustment below is twice the bounded value. Jump uses a mass transfer.
    w=dict(light=[1.23*attack,0.,-1.9*risk,-.775*risk,0.,0.,1.16*attack,0.,0.,-.97],
           heavy=[0.,2.*attack,0.,0.,-.94,0.,0.,0.,0.,0.],
           forward=[0.,0.,0.,0.,0.,-1.55,0.,press,0.,0.],
           guard_reset=[0.]*10,jump=[0.]*8+[-jump,0.])
    table=Pressure()
    cfg=dict(version=VERSION,limit=2.,table_sha=table.digest,weights=w,feature_names=list(table.feature_names))
    validate(cfg)
    return cfg


class PressurePrior:
    def __init__(self,schema,cfg):
        validate(cfg)
        self.adapter=ClockAdapter(schema)
        self.table=Pressure()
        if self.table.digest!=cfg['table_sha']:
            from .ground30 import verify_pre_dispatch_build
            verify_pre_dispatch_build(self.table.digest, cfg['table_sha'])
        if list(self.table.feature_names)!=cfg['feature_names']:
            raise ValueError('pressure table or version mismatch')
        self.w=np.array([cfg['weights'][k]for k in OUTPUTS],dtype=np.float64)
        self.limit=cfg['limit']

    def __call__(self,obs):
        x=np.array([self.table.features(r) for r in self.adapter.scenes(obs)],dtype=np.float64)
        v=np.einsum('nf,of->no',x,self.w)
        if not np.isfinite(v).all():raise ValueError('invalid pressure features')
        np.clip(v,-self.limit,self.limit,out=v)
        v[:,0]*=2.
        # Stop-then-R1 hints are restricted to the existing stop branch
        # when running. A free standing Light has no such requirement.
        stop=x[:,6]
        extras=np.column_stack((1.55*stop,1.22*stop,stop+x[:,9]))
        return torch.as_tensor(np.column_stack((v,extras)),device=obs.device,dtype=obs.dtype)


def make_prior(schema,config):
    config=validate_config(config)
    core=deepcopy(config)
    fit=core.pop('space_fit')
    core['sha256']=digest(core)
    if 'ground30' in core:
        from .ground30 import GroundTiming
        prior=GroundTiming(schema,core)
    else:
        prior=TimingPrior(schema,core)
    prior.config=config
    prior.spatial=PressurePrior(schema,fit)
    return prior


class PressureDistribution(PunishLightDistribution):
    def set_context(self, *, ground_advice=None, **kwargs):
        self.ground_advice=ground_advice
        return super().set_context(**kwargs)

    def _movement_logits_with_prior(self,direction_mask,sprint_mask,tactic_mask):
        active,direction,sprint=super()._movement_logits_with_prior(direction_mask,sprint_mask,tactic_mask)
        if self.space_delta is not None:
            drive=self.space_delta[:,2]
            eligible=tactic_mask[:,0]&~tactic_mask[:,1]&sprint_mask[:,1]
            sprint=self._sprint_logits.clone() if sprint is None else sprint
            sprint[:,1]+=torch.where(eligible,.61*drive.abs(),0.)
        return active,direction,sprint

    def _tactic_categorical(self,logits,masks,*,defer=False,stop_light=False):
        if self.space_delta is None:
            return super()._tactic_categorical(logits,masks,defer=defer,stop_light=stop_light)
        delta=self.space_delta.clone()
        running=self.running & ~self.jumping
        if not stop_light:
            delta[:,0]=torch.where(running,0.,delta[:,0])
            delta[:,7]=torch.where(running,0.,delta[:,7])
        jump=(-delta[:,4]).clamp(0.,.997)
        delta[:,4]=0.
        mixture=self.guard_reset_mix
        advice=getattr(self,'ground_advice',None)
        def build():
            base=tactic_distribution(logits,masks,mixture,delta,running)
            # Move only unwanted jump probability into Wait. This also works
            # when the original policy was almost certain to jump. No change
            # in Dodge, Guard or other tactics, including when Dodge is legal.
            q=base.probs
            amount=q[:,12]*jump*masks[:,0]*masks[:,12]
            res=q.clone()
            res[:,0]=q[:,0]+amount
            res[:,12]=q[:,12]-amount
            if advice is not None:
                from .ground30 import reweight
                res=reweight(res,masks,advice,running,stop_light)
            return MaskableCategorical(probs=res,masks=masks)
        if defer and self.lazy_conditional_inference:
            from .sprint_attack_distribution import _DeferredTactic
            return _DeferredTactic(build)
        return build()
