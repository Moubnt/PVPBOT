"""V2228 second frozen test. Same fit, corrected threats and radial travel."""
from hashlib import sha256
from math import hypot, isfinite
from pathlib import Path
from types import MethodType
import numpy as np
import torch

from . import profile2228 as original
from .space_table import FREE, LIGHT, RUN, RUN_L, RUN_H, ROLL_L, _val
from .reach2227 import _lead, _target, _TABLE as T, _MOBILE, _FRAMES
from .interrupt_guard2226 import _consistent
from .profile2227r5 import STAND
from .profile2227r4 import Guard as BaseGuard

DRAW=884040000

def brake_miss(s):
    """A neutral R1 cannot benefit from both actors' full forward steps."""
    if s.us not in _MOBILE or s.distance<=STAND or s.enemy not in (RUN_L,RUN_H):return False
    travel=T.a[s.enemy]['advance']
    until=_target(s,None)[1]
    coast=max(0.,min(.21,s.our_speed))
    # Credit an extra turn allowance. Use only the incoming lunge's radial
    # component, never cap an outgoing running attack for a poor heading.
    axis=min(1.,max(s.enemy_cos,s.enemy_speed/max(.01,hypot(s.enemy_side,s.enemy_speed)))+.15)
    potential=max(0.,_val(travel,s.enemy_f+min(until,22.))-_val(travel,s.enemy_f))
    return s.distance>STAND+coast+potential*max(0.,axis)+1e-5

def close_threat(s,h,x,cols):
    """Point blank, visible, short single thrust only. Timing gate still mandatory."""
    if (abs(h)>.08 or s.enemy not in original._TRAVEL or not .15<s.distance<=2.5
            or not .75<=s.enemy_cos<=1.001 or s.enemy_side>.13 or s.our_side>.21):return False
    lo,hi=T.a[s.enemy]['active']
    left=lo-s.enemy_f
    if not 0.<left<=10. or not _consistent(s,x,cols,lo,hi):return False
    # At close range the player capsule limits displacement. Compare the
    # current gap plus fastest retreat with the smallest measured extension.
    end=hi-1
    back=max(.18,-s.our_speed)*(end-s.enemy_f)
    travel=min(max(0.,line[end]-_val(line,s.enemy_f)) for line in original._TRAVEL[s.enemy])
    safe=T.a[s.enemy]['reach'][end]+travel*s.enemy_cos
    return s.distance+back+.10<safe

def intercept(s):
    return (s.us==ROLL_L and s.enemy==LIGHT and 16.5<=s.our_f<=20.5
            and .45<=s.enemy_f<10. and .15<s.distance<2.23
            and s.enemy_cos>.94 and s.enemy_side<.095 and s.our_side<.08)

def _read(sig,obs,weights):
    prior,z=original._read(sig,obs,weights)
    x=obs.detach().cpu().numpy()
    cols=sig.cols
    sel=np.flatnonzero((x[:,cols['distance_over_20']]>.15) |
            np.isin(x[:,sig.tokens[1]],sig.threat_tokens))
    if not len(sel):return prior,z
    data=z.detach().cpu().numpy().copy()
    for j,row in zip(sel,sig.clock.scenes(prior[sel.tolist()])):
        a=data[j];r=x[j]
        if (not row or not row[0] or not a[6]>0. or not all(r[cols[k]]==1 for k in (
             'sample_present','self_valid','enemy_valid','position_valid','self_locked',
             'control_available','control_state_observed','self_lock_observed'))
             or max(r[cols['enemy_age_over_1']],r[cols['self_age_over_1']])>.035):continue
        s,h,held=row[0]
        if (abs(h)>.08 or s.committed or not .1<=s.distance<=20. or
            not all(isfinite(q) for q in (s.enemy_f,s.our_f,s.enemy_speed,s.our_speed,
                                       s.enemy_side,s.our_side,s.our_cos,s.enemy_cos))):continue
        if close_threat(s,h,r,cols):a[10]=1.
        if intercept(s):
            # The next R1 would start behind an already active priority.
            a[0]=a[16]=1.
        if s.enemy==RUN_H and a[10] and 0.<s.enemy_f<16. and s.us==RUN:
            # Stop-light has a brake delay not shared by running light.
            if 16.-s.enemy_f+2.<13.+6.46:a[16]=1.
        if brake_miss(s):
            a[16]=1.
            if s.us!=RUN and s.enemy_cos<.76 and s.enemy_side>.08 and s.distance>6.:
                a[0]=1.
        if s.enemy==DRAW and 12.<=s.enemy_f<27. and s.distance<3.1 and s.enemy_cos>.88:
            # Starting the same long cast after theirs risks both hits.
            # A feint remains possible. Retain a small soft probability.
            a[15]*=.012
            if s.enemy_f>=16.:
                a[12:15]*=.045
                a[18]*=.045
        if s.enemy in T.rolls and 13.<=s.enemy_f<21. and s.distance<=3.35:
            # Late requests cannot be roll catches. A rolling counter
            # is possible but not certain, so keep some tactical freedom.
            a[12:16]*=.14
            a[18]*=.14
        if (s.us in T.rolls and s.distance>=2.7 and s.enemy not in T.a
                and s.enemy not in T.rolls and s.enemy_speed<-.04):
            first=T.a[ROLL_L]['active'][0]
            coast=_lead(s,ROLL_L,T.lag)
            peak=max(v for _,v in _FRAMES[ROLL_L])
            # Verify movement over two measured bins. Include the previously
            # omitted sprint-start transition. No assumption about turning.
            old=lambda k:float(r[cols[k]-2*sig.width])
            dt=30.*old('age_fraction')*sig.clock.history_secs
            if (1.35<=dt<=4.95 and old('sample_present')==old('position_valid')==1.
                and s.distance-old('distance_over_20')*20.>.065*dt):
                if s.distance-coast-min(9.,first+T.lag)*s.enemy_speed>peak:
                    a[0]=a[1]=1.
                else:a[12:14]*=.22
        if s.us in FREE and s.enemy in _MOBILE and s.distance>4.14 and s.our_speed<.02:
            # The very edge depends on sustained approach. Do not count a
            # single tiny inward shuffle as a fully committed lunge.
            if s.enemy_speed<.11 or s.enemy_side>.06:a[12]*=.19
    return prior,torch.as_tensor(data,dtype=z.dtype,device=z.device)

def equip(policy):
    original.equip(policy)
    sig=policy.release_read
    sig.threat_tokens=tuple(i for i,v in enumerate(sig.clock.ids)
                            if v in original._TRAVEL or v in T.rolls or v==DRAW)
    sig.read=MethodType(_read,sig)
    return policy

class Guard(BaseGuard):
    def observe(self,row,control_available):
        super().observe(row,control_available)
        if not (self.active and control_available and self.prefix_due()
                and self.manager.backend.policy_version==2227 and not row.get('external_gap')):return
        me,foe=row['slots'][:2]
        if not (me.get('valid') and foe.get('valid') and me.get('locked')
                and me.get('lock_target_handle') is not None and me['lock_target_handle']==foe.get('local_id')
                and foe.get('animation_clock_observed') and foe.get('animation_internal_id') in T.rolls
                and foe.get('animation_elapsed_seconds') is not None):return
        if (13.<=foe['animation_elapsed_seconds']*30.<21.
                and hypot(me['position_x']-foe['position_x'],me['position_z']-foe['position_z'])<3.35):
            self.abort('no_roll_tail_for_guard_r1',release=False)
            self.manager.backend.emit('reset_safety_brake',version='v28_late_reset',source_sequence=row['sequence'])

def attach(backend):
    original.attach(backend)
    m=backend.full_tactic_manager
    m.guard_reset_option=Guard(m,version=m.guard_reset_option.version)

def signature():
    return sha256(bytes.fromhex(original.signature())+Path(__file__).read_bytes()).hexdigest()
