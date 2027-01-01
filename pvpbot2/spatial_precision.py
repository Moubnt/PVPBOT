"""Read-only physical queries for F27 mirror. Positions use metres and TAE frames.

A query conditions on a route (pre-held sprint, cold sprint, or roll).
It never changes masks and never guesses an opponent's future input.
"""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

from .roll_motion24 import RollMotion, ROLL
from .space_table import SpaceTable, RUN, LIGHT, IDLE, RUN_L, RUN_H, ROLL_L, FREE, _val


def pos(v):
    return complex(v['x'],v['z'])


def unit(z):
    return z/abs(z) if abs(z)>1.e-6 else 0j


def dot(z,axis):
    return (z*axis.conjugate()).real


def other(k):
    return 'foe' if k=='me' else 'me'


def continuous(a,b):
    return (not a['gap'] and not b['gap'] and a['mode']==b['mode']=='combat'
            and a['h']+1==b['h'] and 0<b['t']-a['t']<.075
            and all(a[k]['actor']==b[k]['actor'] and a[k]['valid'] and b[k]['valid'] for k in ('me','foe')))


@dataclass(frozen=True)
class Route:
    mode:str
    origin:complex
    axis:complex
    wait:float
    age:float
    box:tuple|None
    residual:tuple
    phase:float
    hot:tuple
    run:float
    walk:float
    cold:float
    scale:float

    def displacement(self,t):
        def acceleration(f):
            return _val(self.hot,f)+self.run*max(0.,f-(len(self.hot)-1))
        t=max(0.,t)
        raw=_val(self.residual,self.phase+min(t,self.wait))-_val(self.residual,self.phase)
        u=max(0.,t-self.wait)
        if self.mode=='cold':
            back=self.walk*min(u,self.cold)+self.run*max(0.,u-self.cold)
        elif self.mode=='stay':
            back=0.
        else:
            back=acceleration(self.age+u)-acceleration(self.age)
        return back*self.scale-raw

    def at(self,t):
        return clamp(self.origin-self.axis*self.displacement(t),self.box)


def clamp(z,b):
    if b is None:
        return z
    return complex(min(b[1],max(b[0],z.real)),min(b[3],max(b[2],z.imag)))


class PhysicalTable:
    def __init__(self):
        base=Path(__file__).resolve().parents[1]/'configs'
        raw=(base/'precision24/physics.json').read_bytes()
        self.c=json.loads(raw)
        self.legacy=SpaceTable()
        self.roll=RollMotion()
        for field in ('timing','mirror'):
            if self.c[field]!=hashlib.sha256((base/f'space24/{field}.json').read_bytes()).hexdigest():
                raise ValueError('unverified frame source')
        if self.c['roll']!=self.roll.digest or self.c['hz']!=30:
            raise ValueError('unverified roll data')
        self.sha=hashlib.sha256(raw+Path(__file__).read_bytes()+Path(__file__).with_name(
            'roll_motion24.py').read_bytes()+self.legacy.digest.encode()).hexdigest()
        self.a=self.legacy.a

    def room(self,row):
        b=self.roll.bounds
        if all(v.get('y') is not None and abs(v['y']-self.roll.floor)<.15
               and b[0]-.12<=v['x']<=b[1]+.12 and b[2]-.12<=v['z']<=b[3]+.12
               for v in (row['me'],row['foe'])):
            return b
        return None

    def route(self,obs,i,side='foe',*,mode='hot',delay=0.,scale=1.):
        """Conditional backward travel. delay is the remaining direction lock.

        hot means guard/sprint already prepared. It is a hypothesis for the
        enemy even if the local policy can observe its own held keys.
        """
        if mode not in ('hot','cold','stay') or not 0<=scale<=1 or not 0<=delay<60:
            raise ValueError('invalid retreat scenario')
        row=obs[i]
        v,y=row[side],row[other(side)]
        a,f=v['id'],v['f']
        if (not v['valid'] or not y['valid'] or row['gap'] or f is None
            or not math.isfinite(f) or f<0 or a in ROLL or a is None):
            return None
        axis=unit(pos(y)-pos(v))
        if not axis:
            return None
        age=0.
        wait=0.
        residual=(0.,)
        if a in FREE:
            if a==RUN:
                j=i
                while j>max(0,i-12) and continuous(obs[j-1],obs[j]) and obs[j-1][side]['id']==RUN:
                    j-=1
                # The first visible sprint frame is one sample after our
                # final pre-sprint reference. Don't restart acceleration
                # on every frame of an already moving sprint.
                age=min(13.,1+(row['t']-obs[j]['t'])*30)
                if i>j:
                    j0=max(j,i-3)
                    avg=dot(pos(obs[j0][side])-pos(v),axis)/((row['t']-obs[j0]['t'])*30)
                    if avg<=.02:
                        age=0.
                    elif avg>=.155:
                        age=max(age,9.)
                if mode!='stay':
                    mode='hot'
            elif mode=='cold':
                wait=self.c['input_frames']
        else:
            gates=self.legacy.gates(a,f)
            if gates['move'] is None:
                return None
            early=self.c['release'].get(str(a))
            wait=max(0.,early-f) if mode=='hot' and early is not None else gates['move']
            if a in self.a:
                residual=tuple(self.a[a]['advance'])
        return Route(mode,pos(v),axis,max(delay,wait),age,self.room(row),residual,f,
                     tuple(self.c['hot_curve']),self.c['run'],self.c['walk'],
                     self.c['cold_to_run']-self.c['input_frames'],scale)

    def curve(self,aid,velocity,side):
        a=self.a[aid]
        k='advance'
        if abs(velocity)>.04:
            k=('other_' if side=='foe' else '')+'advance_'+('forward' if velocity>0 else 'back')
        return a.get(k,a['advance'])

    def margin(self,aid,k,z,face):
        """Signed longitudinal and lateral clearance, including target radius.

        Near the tip, approximate the tip by a rounded end cap. The stored
        offset is unsigned, so lateral uncertainty is retained in results.
        """
        a=self.a[aid]
        if not a['active'][0]<=k<a['active'][1]:
            raise ValueError('inactive')
        rel=z*face.conjugate()
        width=a['half_width']
        off=a['tip_offset_abs'][k-a['active'][0]]
        lat=max(0.,abs(rel.imag)-off)
        radius=math.sqrt(max(0.,width*width-lat*lat))
        return min(rel.real, width-lat, a['reach'][k]-width+radius-rel.real)

    def attack(self,obs,i,side,aid,*,start=0.,phase=0.,velocity=0.,mode='hot',
               delay=0.,scale=1.,roll=False,lead=0.):
        """Project only from the supplied decision forward. No HP labels.

        start is the time to animation onset if not yet visible. phase
        applies only to an attack already on screen. lead compensates for
        remote attack observation lag, never for our own inputs.
        """
        if aid not in self.a or phase<0 or start<0 or (phase and start):
            return None
        row=obs[i]
        me=row[side]
        vs=other(side)
        target=row[vs]
        if not me['valid'] or not target['valid'] or row['gap']:
            return None
        origin=pos(me)
        axis=unit(pos(target)-origin)
        if not axis:
            return None
        route=None if roll else self.route(obs,i,vs,mode=mode,delay=delay,scale=scale)
        track=self.roll.track(obs,i,vs) if roll else None
        if track is None and not route:
            return None
        curve=self.curve(aid,velocity,side)
        box=self.room(row)
        active=self.a[aid]['active']
        rows=[]
        for k in range(*active):
            lo=max(0.,start+k-phase-lead)
            hi=start+k+1-phase-lead
            if track is not None:
                lo=max(lo,self.c['dodge_end']-track.f)
                hi=min(hi,self.c['strict_end']-track.f)
            if hi-lo<.015:
                continue
            flags=[]
            if track:
                p=track.at(track.f+lo)
                if not p:continue
                where=complex(p['x'],p['z'])
                flags=p['flags']
                aim=track.at(min(21.,track.f+min(lo,start+(3. if aid==RUN_H else 7.))))
                face=unit(complex(aim['x'],aim['z'])-origin) or axis
            else:
                where=route.at(lo)
                face=axis
            if phase>3. and me.get('fx') is not None and me.get('fz') is not None:
                face=unit(complex(me['fx'],me['fz'])) or face
            here=clamp(origin+face*(curve[k]-_val(curve,phase)),box)
            z=where-here
            if dot(z,face)<.75:
                flags=[*flags,'contact_or_crossing']
            rows.append(dict(k=k,t=lo,span=hi-lo,margin=self.margin(aid,k,z,face),
                             d=abs(z),flags=flags))
        best=max((u['margin']for u in rows),default=None)
        return dict(samples=rows,margin=best,overlap=sum(u['span']for u in rows if u['margin']>=0),
                    flags=sorted(set(v for u in rows for v in u['flags'])))

    def catch_windows(self,obs,i,side,aid,*,earliest,lag,velocity=0.,interval=1.):
        """Enumerate already prepared moves. No assumption that running R2
        is legal from standing. Pass the measured request gate and delay."""
        if not all(math.isfinite(v)for v in (earliest,lag,interval)) or min(earliest,lag)<0 or interval<.25:
            raise ValueError('timing')
        t=self.roll.track(obs,i,other(side))
        if not t or aid not in self.a:return None
        q=earliest
        result=[]
        while q+lag+self.a[aid]['active'][0] < self.c['strict_end']-t.f:
            r=self.attack(obs,i,side,aid,start=q+lag,velocity=velocity,roll=True)
            if r and r['overlap']>0:
                result.append({'request':q,**r})
            q+=interval
        return result
