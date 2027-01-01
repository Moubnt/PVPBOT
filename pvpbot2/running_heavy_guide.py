"""Running heavy, F27 mirror. Advisory queries on one decision prefix.

Only backward roll and escape by retreat are in scope. Predictions use
30 Hz animation frames and metres. Position is relative to the input
sample, so the measured pre-animation displacement must not be added twice.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

from .first_light_guide import _valid, _movement, _face
from .spatial_precision import (PhysicalTable, FREE, IDLE, RUN, RUN_H, clamp,
                                pos, dot, unit)

BACK = 27111
LAGS = (1., 1.5, 2.)
# Full forward request to body at active F16/17/18. Historical fit, locked W.
ADVANCE = (3.949, 4.151, 4.232)


def _ready(row):
    keys = set(row.get('held', ()))
    return (row['me']['id']==RUN and {'space','w'}<=keys and 's' not in keys
            and not row.get('pending') and not row.get('stop_light_pending')
            and not row.get('stop_light_commitment') and not row.get('guard_reset_light'))


class RunningHeavyGuide:
    def __init__(self, physics=None):
        self.ph = physics or PhysicalTable()
        self.digest = hashlib.sha256(Path(__file__).read_bytes()+self.ph.sha.encode()
                                     +Path(__file__).with_name('first_light_guide.py').read_bytes()).hexdigest()
        if tuple(self.ph.a[RUN_H]['active'])!=(16,19):
            raise ValueError('unexpected heavy window')

    def _setup(self, obs, i):
        v = obs[i]
        me = v['me']
        axis = unit(pos(v['foe'])-pos(me))
        flags = set()
        box = self.ph.room(v)
        if box is None:
            flags.add('unknown_wall')
        if dot(_face(me),axis)<.94 or set(v.get('held',())) & {'a','d'}:
            flags.add('turn')
        speed = dot(_movement(obs,i,'me'),axis)
        if speed < -.02:
            flags.add('reversal')
        return pos(me),axis,box,flags

    def _contact(self, loc, goal, k, wait, lag, face, box, flags):
        # A fixed locked line. Body blocking near the opponent is uncertain.
        raw = loc + face*(wait*.1915+ADVANCE[k-16]+(lag-1.5)*.19)
        body = clamp(raw,box)
        if abs(raw-body)>.02:
            flags.add('wall')
        z = goal-body
        if dot(z,face)<.76:
            flags.add('body_contact')
        return self.ph.margin(RUN_H,k,z,face)

    def catch(self, obs, i, *, lags=LAGS):
        """One entry per future request. Exclude active frames after F20."""
        if not _valid(obs,i):
            return None
        row = obs[i]
        if row['foe']['id']!=BACK:
            return None
        track = self.ph.roll.track(obs,i)
        if not track:
            return None
        ready = _ready(row)
        out = dict(attack=RUN_H,ready=ready,phase=track.f,advisory=True,
                   window=[16.5,20.],plans=[])
        if not ready:
            out['reason'] = ('cold_start' if row['me']['id']==IDLE and not row.get('held')
                             else 'forward_run_unconfirmed')
            return out
        origin, axis, box, flags = self._setup(obs,i)
        for wait in range(4):
            variants = []
            for lag in lags:
                if not math.isfinite(lag) or not .5<=lag<=4:
                    raise ValueError('invalid input latency')
                checks = []
                warnings = set(flags)
                for k in range(16,19):
                    t = track.f + wait + lag + k
                    lo, hi = max(t,16.5), min(t+1.,20.)
                    if hi-lo<.01:
                        continue
                    p = track.at(lo)
                    warnings.update(p['flags'])
                    goal = complex(p['x'],p['z'])
                    margin = self._contact(origin,goal,k,wait,lag,axis,box,warnings)
                    checks.append(dict(f=k,foe_f=round(lo,3),span=round(hi-lo,3),margin=round(margin,4)))
                best = max((p['margin'] for p in checks),default=None)
                variants.append(dict(lag=lag,checks=checks,margin=best,
                                     overlap=round(sum(p['span'] for p in checks if p['margin']>=0),3),
                                     flags=sorted(warnings)))
            if not any(r['checks'] for r in variants):
                break
            main=min(variants,key=lambda v:abs(v['lag']-1.5))
            out['plans'].append(dict(request=wait,request_phase=round(track.f+wait,3),
                                     start_phase=round(track.f+wait+main['lag'],3),
                                     nominal=main,feasible=(None if 'body_contact' in main['flags']
                                         and main['overlap']==0 else main['overlap']>0),
                                     across_lags=all(r['overlap']>0 for r in variants),
                                     variants=variants))
        return out

    def opener(self, obs, i, *, reaction_ms=150., motion='hot'):
        """A forward-running R2 now against continued or reactive retreat."""
        if not _valid(obs,i) or not _ready(obs[i]) or obs[i]['foe']['id'] not in FREE:
            return None
        if not 0<=reaction_ms<=500 or motion not in ('hot','cold','stay'):
            raise ValueError('invalid retreat')
        row=obs[i]
        origin,axis,box,flags=self._setup(obs,i)
        y=row['foe']
        vel=_movement(obs,i,'foe')
        speed=dot(vel,axis)
        if abs(dot(vel,1j*axis))>.045 or speed<-.04:
            flags.add('changing_heading')
        already=speed>.06 and y['id']!=IDLE
        checks=[]
        for lag in LAGS:
            delay=0. if already else lag+.03*reaction_ms
            if motion=='cold' and y['id']==IDLE:
                delay+=self.ph.c['input_frames']
            route=self.ph.route(obs,i,'foe',mode=motion,delay=delay)
            if route is None:
                return None
            samples=[]
            for k in range(16,19):
                t=lag+k
                target=route.at(t)
                if abs(target-route.origin+route.axis*route.displacement(t))>.02:
                    flags.add('wall')
                margin=self._contact(origin,target,k,0.,lag,axis,box,flags)
                samples.append(dict(f=k,t=t,back_m=round(dot(target-pos(y),axis),3),
                                    margin=round(margin,4)))
            checks.append(dict(lag=lag,samples=samples,margin=max(s['margin'] for s in samples)))
        m=checks[1]['margin']
        margins=[r['margin'] for r in checks]
        uncertain = 'changing_heading' in flags or ('body_contact' in flags and m<0)
        return dict(attack=RUN_H,advisory=True,already_retreating=already,reaction_ms=reaction_ms,
                    motion=motion,margin=m,out_of_range=None if uncertain else m<0,
                    sensitive=min(margins)<0<=max(margins) or abs(m)<.20,flags=sorted(flags),variants=checks)
