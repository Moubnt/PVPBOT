"""V2228. A fitted, frozen tactical head plus a legal first-frame roll punish.

No delayed commands or state shared between actors. The existing branch
distribution and recovery manager still own dispatch and action legality.
"""
from hashlib import sha256
import json
from math import exp, hypot, isfinite
from pathlib import Path
from types import MethodType

import numpy as np
import torch

from . import profile2227r5 as base
from . import profile2227r3 as catch
from .space_table import FREE, LIGHT, RUN, RUN_L, RUN_H, ROLL_L, _light, _val
from .reach2227 import _TABLE as T
from .interrupt_guard2226 import _consistent
from .defense2227 import _escape_contact, _TRAVEL

ROOT=Path(__file__).resolve().parents[1]
WEIGHTS=ROOT/'runs/verified/release2228/v2228/adapter/manifest.json'
BACKBONE='0ad6b5095cc9365a2b343b063fe82d600a222d3e92581d199e825fb83c32e354'
FEATURES=('bias','distance','guard','roll_exit','roll_thrust','chain','hurt','r1',
          'other_light','incoming','open_after_roll','late','opener_beats_next',
          'reset_in_contact','low','enemy_winding','recent_hp_loss','damaged_roll')
CATCH_LIGHT,CATCH_RUN,CATCH_HEAVY=5,6,7

def features(s,guard,points,lost):
    roll=s.us in T.rolls
    follow=s.us==ROLL_L
    opening=s.enemy==LIGHT and 0<=s.enemy_f<13.
    other=LIGHT<s.enemy<=LIGHT+50 and 0<=s.enemy_f<14.
    wind=s.enemy in T.a and 0<=s.enemy_f<T.a[s.enemy]['active'][0]
    return (1.,min(s.distance,6.)/3.,guard,roll,follow,LIGHT<=s.us<=LIGHT+50,
            5000<=s.us<5400,opening,other,wind and not other,opening and follow,
            min(s.enemy_f/8.,1.) if wind else 0.,
            follow and opening and s.enemy_f>=.45,guard and follow and other,
            points<35, s.enemy in (RUN_L,RUN_H,ROLL_L) and wind,lost,roll and other and lost)

def risk(w,s,guard,points,lost):
    raw=sum(a*b for a,b in zip(w,features(s,guard,points,lost)))
    return 1./(1.+exp(-max(-20.,min(20.,raw))))

def lost_hp(x,cols):
    width=cols['last_action_age_over_3']-cols['sample_present']+1
    if x[cols['self_hp_valid']]!=1:return False
    for back in (6,13,21,29):
        b=back*width
        if (x[cols['sample_present']-b]==1 and x[cols['self_hp_valid']-b]==1
            and x[cols['self_hp_fraction']-b]>x[cols['self_hp_fraction']]+.02):
            return True
    return False

def margin(s,move,lag):
    """Reach at one and the same *vulnerable* frame. No turn veto.
    Account for lateral movement and the remaining displacement of both
    animations, without assuming the other player comes closer after roll.
    """
    a=T.a[move]
    low,early,end=T._target(s,T.gates(s.enemy,s.enemy_f),True)
    if early is None or end is None:return -100.
    base_advance=T._me(s,lag)
    advance=T._curve(s,move)
    best=-100.
    # Contact up to the start of the next dodge, including the one-frame
    # R1 cancel (the opponent cannot roll during that attack's startup).
    for k in range(*a['active']):
        t=max(low,k+lag)
        if min(end,k+lag+1.)-t<.25:continue
        dx,dy=T._foe(s,t)
        dist=hypot(s.distance-base_advance-dx,dy)
        best=max(best,a['reach'][k]+advance[k]-dist)
    return best

def opening(s,points):
    if (s.committed or s.enemy not in T.rolls or not 0<=s.enemy_f<13
            or points<11 or not T._valid(s) or not T._known(s.us)):
        return 0
    gate=T._our_gates(s.us,s.our_f)['attack']
    if gate is None:return 0
    lag=max(T.lag,gate)
    # Input to animation on the 19 measured catches took two ticks.
    # A current lock can follow a close contact through an opponent's roll.
    if s.us==RUN:
        if points>=22 and margin(s,RUN_H,lag)>=.15:return CATCH_HEAVY
        if margin(s,RUN_L,lag)>=.15:return CATCH_RUN
        return 0
    return CATCH_LIGHT if margin(s,_light(s.us),lag)>=.15 else 0

def _read(self,obs,weights):
    prior,z=base.NeutralSignals.read(self,obs,weights)
    x=obs.detach().cpu().numpy()
    cols=self.cols
    sel=np.flatnonzero(np.isin(x[:,self.tokens[1]],self.response_tokens)
                      | (x[:,self.tokens[0]]==self.follow_token))
    if not len(sel):return prior,z
    signals=z.detach().cpu().numpy().copy()
    for j,row in zip(sel,self.clock.scenes(prior[sel.tolist()])):
        r=x[j];out=signals[j];pts=out[6]
        if (not row or not row[0] or pts<=0 or not all(r[cols[k]]==1 for k in (
             'sample_present','self_valid','enemy_valid','position_valid','self_locked',
             'control_available','control_state_observed','self_lock_observed',
             'enemy_frame_phase_known','self_frame_phase_known'))
             or max(r[cols['enemy_age_over_1']],r[cols['self_age_over_1']])>.035):
            continue
        s,h,held=row[0]
        if abs(h)>.08 or s.committed:continue
        if s.enemy in T.rolls:
            if not out[19]:out[19]=opening(s,pts)
            continue
        if s.enemy in _TRAVEL and T._known(s.us):
            lo,hi=T.a[s.enemy]['active']
            if (0.<=s.enemy_f<lo and _consistent(s,r,cols,lo,hi)
                and _escape_contact(s,row[2]) is not None):
                out[10]=1.
        # Preserve full weight for a favourable trade. A learned risk is
        # not a physical veto and cannot close an existing evasion window.
        lost=lost_hp(r,cols)
        for guard in (False,True):
            prob=risk(self.cut_fit,s,guard,pts,lost)
            scale=max(.045,min(1.,(1.-prob)/.68))**2
            if guard:
                if s.us==ROLL_L and s.enemy in T.a:out[18]*=max(.04,scale)
            elif (s.enemy in T.a and s.enemy_f<T.a[s.enemy]['active'][0]
                  and (s.us in T.rolls or s.us==ROLL_L or s.us in FREE or s.us in T.a)):
                out[12]*=max(.04,scale)
                if s.us==RUN:out[13]*=max(.04,scale)
    return prior,torch.as_tensor(signals,dtype=z.dtype,device=z.device)

def _narrow(self,masks):
    # Codes 1..4 are the original measured approaches. Do not make codes
    # 5..7 look like a neutral R1 in their narrower legacy gate.
    if masks is None or self.release is None:return catch.CatchDistribution.narrow(self,masks)
    z,w=self.release
    extra=z[:,19]>=5
    if not extra.any():return catch.CatchDistribution.narrow(self,masks)
    compat=z.clone()
    compat[extra,19]=0
    self.release=compat,w
    try:
        before=catch.CatchDistribution.narrow(self,masks)
    finally:
        self.release=z,w
    m=torch.as_tensor(before,dtype=torch.bool,device=z.device).reshape(-1,self.total_logits)
    result=m.clone()
    adds=[]
    ix=torch.arange(len(m),device=z.device)
    keep=torch.zeros_like(ix)
    eligible=extra & m[:,9] & m[:,12] & ~m[:,13] & ~z[:,10].bool() & ~self.jumping
    heavy=z[:,19]==CATCH_HEAVY
    run=z[:,19]!=CATCH_LIGHT
    col=heavy.long()+run.long()
    eligible &= (m[ix,14+heavy.long()] & (self.running==run) & ~z[ix,col].bool()
                & ~(heavy & self._heavy_blocked_for(keep)))
    # Keep legal existing movement support, including a single fixed
    # direction. Never replace an unavailable attack or fabricate a turn.
    if eligible.any():
        choices=m[:,:9].clone()
        for d in range(9):
            direction=torch.full_like(ix,d)
            choices[:,d] &= (~self._blocked_for(direction,keep)
                  & ~(self._special(direction,keep) & (z[:,16].bool()|run)))
        use=ix[eligible & choices.any(1)]
        result[use,:9]=choices[use]
        result[use,10:]=False
        result[use,14+heavy[use].long()]=True
        adds=use.tolist()
    self.catches=tuple(sorted((*self.catches,*adds)))
    return result

def _distribution(policy,latent):
    dist=catch._distribution(policy,latent)
    if 'narrow' not in vars(dist):dist.narrow=MethodType(_narrow,dist)
    return dist

def fit_data():
    info=json.loads(WEIGHTS.read_bytes())
    if (info['parent']!=base.signature() or info['checkpoint']!=BACKBONE or
        info['features']!=list(FEATURES) or len(info['weights'])!=len(FEATURES)
        or not all(isfinite(v) for v in info['weights'])):
        raise ValueError('invalid V2228 adapter')
    return info

def equip(policy):
    info=fit_data()
    base.equip(policy)
    r=policy.release_read
    r.cut_fit=tuple(info['weights'])
    r.response_tokens=tuple(i for i,v in enumerate(r.clock.ids) if v in T.rolls or v in T.a)
    r.follow_token=list(r.clock.ids).index(ROLL_L)
    r.read=MethodType(_read,r)
    policy._get_base_action_dist_from_latent=MethodType(_distribution,policy)
    return policy

attach=base.attach

def signature():
    fit_data()
    return sha256(bytes.fromhex(base.signature())+Path(__file__).read_bytes()+WEIGHTS.read_bytes()).hexdigest()
