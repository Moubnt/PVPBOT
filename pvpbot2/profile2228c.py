"""Optional close-tracking fix for the V2228B trial.

Only legal rolls. Never edit an action or force a roll before timing opens.
"""
from hashlib import sha256
from pathlib import Path
from types import MethodType
import numpy as np
import torch

from . import profile2228b as base
from .defense2227 import _approach
from .interrupt_guard2226 import _consistent
from .space_table import LIGHT

def tracking(s,h,r,cols):
    if not (s.enemy in range(LIGHT,LIGHT+51,10) and not s.committed and
            .2<s.distance<=1.25 and .5<=s.enemy_cos<.75 and abs(h)<=.08
            and s.our_side<=.09 and s.enemy_side<=.09):return False
    lo,hi=base.T.a[s.enemy]['active']
    if not (0.<lo-s.enemy_f<=6. and _consistent(s,r,cols,lo,hi)):return False
    prev=_approach(r,cols)
    if prev is None:return False
    d,c,f=prev
    # Require actual lock-on rotation into us and a stable close gap,
    # not the assumption that any opponent facing away will turn.
    return (abs(d-s.distance)<.11 and .25<=s.enemy_f-f<=2.5 and
            s.enemy_cos-c>=.10 and s.enemy_cos+(s.enemy_cos-c)/(s.enemy_f-f)>=.88)

def _read(sig,obs,weights):
    prior,z=base._read(sig,obs,weights)
    x=obs.detach().cpu().numpy()
    c=sig.cols
    rows=np.flatnonzero((x[:,c['distance_over_20']]<=.06251)
         & (x[:,c['enemy_toward_self']]>=.50) & (x[:,c['enemy_toward_self']]<.75))
    if len(rows):
        for i,v in zip(rows,sig.clock.scenes(prior[rows.tolist()])):
            if (v and v[0] and z[i,6]>0 and all(x[i,c[key]]==1 for key in
                ('sample_present','self_valid','enemy_valid','position_valid','control_available',
                 'control_state_observed','self_lock_observed','self_locked','facing_valid'))
                and max(x[i,c['enemy_age_over_1']],x[i,c['self_age_over_1']])<=.035
                and tracking(v[0][0],v[0][1],x[i],c)):
                z[i,10]=1.
    return prior,z

def equip(policy):
    base.equip(policy)
    sig=policy.release_read
    sig.read=MethodType(_read,sig)
    return policy

attach=base.attach

def signature():
    return sha256(bytes.fromhex(base.signature())+Path(__file__).read_bytes()).hexdigest()
