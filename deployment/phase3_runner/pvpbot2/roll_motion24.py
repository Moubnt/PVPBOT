"""Predict remaining medium roll displacement from a single local prefix.

Coordinates use the flat x,z plane. The two actors use distinct measured
trajectories. A known wall is a clip, player contact is an uncertain branch.
No controls, no I/O before construction, no use of frames after i.
"""
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

ROLL=(27110,27111,27112,27113)

def _point(v):
    return complex(v['x'],v['z'])

def _unit(z):
    return z/abs(z) if abs(z)>1.e-7 else 0j

def _value(curve,f):
    if f>=21:return curve[21]
    i=int(f)
    return curve[i]+(curve[i+1]-curve[i])*(f-i)

def _heading(v):
    return _unit(complex(v['fx'],v['fz']))*(1,-1,1j,-1j)[v['id']-27110]

def _ok(v):
    return v.get('valid',False) and all(v.get(k) is not None and math.isfinite(v[k]) for k in ('x','z','fx','fz'))

@dataclass(frozen=True)
class _Track:
    origin:complex
    axis:complex
    distance:float
    heading:complex
    curve:tuple
    f:float
    bounds:tuple|None
    side:str
    animation:int
    age:int
    bands:dict

    def at(self,target_f):
        if not math.isfinite(target_f) or not self.f<=target_f<=21:
            return None
        flags=[]
        t=_value(self.curve,target_f)-_value(self.curve,self.f)
        raw=t*self.heading
        dest=self.origin+raw
        if self.side=='foe' and self.age==0:
            flags.append('first_remote')
        if self.bounds is not None:
            x0,x1,z0,z1=self.bounds
            b=complex(max(x0,min(x1,dest.real)),max(z0,min(z1,dest.imag)))
            if abs(dest-b)>.01:
                flags.append('wall')
                dest=b
        else:
            flags.append('map_unknown')
        actual=dest-self.origin
        along=self.axis*self.distance*self.heading.conjugate()
        # An early, near-head-on approach may slide around the other actor
        # or be stopped. Never extrapolate this as a certain pass-through.
        if 0<along.real<t+.85 and abs(along.imag)<.88:
            flags.append('contact')
            if along.real<t:flags.append('crossing')
            if abs(along.imag)<.68 and self.animation==27110:
                overlap=max(0.,t-max(0.,along.real-.75))
                # Partial blocking. Coefficient falls to zero for a glancing roll.
                loss=min(abs(actual),.56*overlap*(1-(abs(along.imag)/.68)**2))
                actual-=loss*_unit(actual)
                dest=self.origin+actual
        key=('first' if 'first_remote'in flags else 'contact' if 'contact'in flags
             else 'wall' if 'wall'in flags else 'ordinary')
        typ='front' if self.animation==27110 else 'back' if self.animation==27111 else 'side'
        band=self.bands.get(f'{self.side}_{key}_{typ}',{'first':4.5,'contact':2.2,'wall':.9,'ordinary':.55}[key])
        if 'map_unknown'in flags:band=max(band,min(2.,t))
        rel=actual*self.axis.conjugate()
        return dict(x=dest.real,z=dest.imag,dx=actual.real,dz=actual.imag,
            toward=rel.real,lateral=abs(rel.imag),signed_lateral=rel.imag,
            uncertainty=band,flags=flags,phase=self.f,target_f=target_f,
            age=self.age,heading_x=self.heading.real,heading_z=self.heading.imag)

class RollMotion:
    def __init__(self,path=None,*,arena='auto'):
        if arena not in ('auto',None,'library'):
            raise ValueError('arena must be auto, library, or None')
        data=Path(path or Path(__file__).resolve().parents[1]/'configs/precision24/roll_motion.json').read_bytes()
        self.digest=hashlib.sha256(data).hexdigest()
        doc=json.loads(data)
        if doc['schema']!=1 or doc['hz']!=30:raise ValueError('unknown motion schema')
        self.curves={(s,int(k)):tuple(v) for s,q in doc['curves'].items() for k,v in q.items()}
        for s in ('foe','me'):
            for a in ROLL:
                c=self.curves[s,a]
                if len(c)!=22 or not all(math.isfinite(w) and w>=0 for w in c) or any(x>y for x,y in zip(c,c[1:])):
                    raise ValueError('invalid trajectory')
        self.arena=arena
        self.bounds=tuple(doc['bounds'])
        self.floor=doc['floor']
        self.bands=doc.get('bands',{})

    def track(self,obs,i,side='foe'):
        if side not in ('me','foe') or i<0 or i>=len(obs):
            return None
        row=obs[i]
        other='foe' if side=='me' else 'me'
        v,q=row[side],row[other]
        a,f=v.get('id'),v.get('f')
        if row.get('gap') or row.get('mode','combat')!='combat' or a not in ROLL or not _ok(v) or not _ok(q):
            return None
        if f is None or not math.isfinite(f) or not 0<=f<=21:return None
        z=_point(v);axis=_point(q)-z
        if abs(axis)<.01:return None
        heading=_heading(v)
        if not heading:return None
        j=i
        while j>max(0,i-3):
            x,y=obs[j-1],obs[j]
            p=x[side]
            if (x.get('gap') or x.get('mode')!='combat' or not 0<y['t']-x['t']<.075
                    or not _ok(p) or p['id']!=a or p['f'] is None or not 0<=p['f']<=y[side]['f']+.1
                    or p.get('actor')!=v.get('actor') or x[other].get('actor')!=q.get('actor')
                    or y['h']!=x['h']+1):
                break
            j-=1
        # The first observed remote facing can still describe the preceding
        # animation. Do not claim certainty or consume the next snapshot.
        if j==i and side=='foe' and a==27111:
            heading=-_unit(axis)
        bounds=None
        if self.arena is not None:
            x0,x1,z0,z1=self.bounds
            if all(t.get('y') is not None and abs(t['y']-self.floor)<.15
                   and x0-.12<=t['x']<=x1+.12 and z0-.12<=t['z']<=z1+.12 for t in (v,q)):
                bounds=self.bounds
        return _Track(z,_unit(axis),abs(axis),heading,self.curves[side,a],f,
                      bounds,side,a,i-j,self.bands)

    def predict(self,obs,i,side='foe',target_f=16.):
        t=self.track(obs,i,side)
        return t.at(target_f) if t is not None else None
