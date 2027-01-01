"""Second, separately bound pass for roll-edge and Flame Spear recovery.

No projectile lifetime is inferred. No optimistic window is a confirmed catch.
"""
from dataclasses import dataclass, replace
from hashlib import sha256
import math
from pathlib import Path
import json

from .space_table import SpaceTable, IDLE, EPS, Scene


@dataclass(frozen=True, slots=True)
class MeasuredScene(Scene):
    # Optional, contemporaneous map measurement along the roll vector.
    # V1988 has no such observation. Do not infer this from the roll endpoint.
    remaining_roll_room: float | None = None


class FollowupTable(SpaceTable):
    feature_names = SpaceTable.feature_names + ('uncertain_roll_followup',)

    def __init__(self,directory=None):
        super().__init__(directory)
        base = Path(directory) if directory else Path(__file__).resolve().parents[1]/'configs/space24'
        blob = (base/'followup.json').read_bytes()
        doc = json.loads(blob)
        if (doc['hz'] != 30 or doc['catalog'] != json.loads((base/'timing.json').read_bytes())['catalog']
                or doc['id'] != 884040001 or doc['after'] != 12):
            raise ValueError('invalid flame recovery source')
        self.flame = doc['id']
        self.phase = doc['after']
        self.rows[self.flame] = doc['row']
        self.digest = sha256(self.digest.encode() + b'\0' + blob + b'\0'
                             + Path(__file__).read_bytes().replace(b'\r\n',b'\n')).hexdigest()

    def _valid(self,s):
        room = getattr(s,'remaining_roll_room',None)
        if room is not None and (not math.isfinite(room) or room<0 or s.enemy not in self.rolls):
            return False
        if s is not None and s.us == self.flame:
            # Only the local post-release phase is modelled. Enemy active
            # projectiles are still the responsibility of the existing mask.
            return (super()._valid(replace(s,us=IDLE)) and s.our_f >= max(24,self.phase)
                    and s.enemy in self.rolls)
        return super()._valid(s)

    def _foe(self,s,t):
        x,y = super()._foe(s,t)
        room = getattr(s,'remaining_roll_room',None)
        if room is None or s.enemy not in self.rolls:
            return x,y
        d = math.hypot(x,y)
        if d<=room:
            return x,y
        return x*room/d,y*room/d

    def _edge(self,s,u,plan,lo,strict,fast):
        """Positive timing overlap but just shy of nominal spatial reach.

        Use root-sum-square as a sensitivity band, not a quantile or confidence
        interval. A late overlap after the first attack gate is not included.
        """
        i,r,extra = plan
        a = self.a[i]
        first,last = a['active']
        limit = math.hypot(a['uncertainty'],self.rolls[s.enemy]['uncertainty'])
        if strict is None or strict<=lo or (fast and r>EPS):
            return []
        end = strict-first-self.lag-extra
        answer = []
        for step in range(min(1 if fast else 30,max(0,math.ceil(end-r)))):
            q = r+step
            start = q+self.lag+extra
            origin = self._me(s,start)+self._prep(s,u,i,q)
            curve = self._curve(s,i)
            margin = -math.inf
            overlap = 0.
            for k in range(first,last):
                l = max(lo,start+k)
                h = min(strict,start+k+1)
                if h <= l:
                    continue
                m = self._margin(s,i,k,l,origin,curve)
                margin=max(margin,m)
                if -limit<=m<0:
                    overlap+=h-l
            if overlap>EPS and margin<0:
                answer.append(dict(request=round(q,4),gap=round(-margin,4),
                                   band=round(limit,4),overlap=round(overlap,4)))
        return answer

    def _response(self,s,u,e,plans,roll,fast=False):
        obj=super()._response(s,u,e,plans,roll,fast)
        if roll:
            lo,strict,_=self._target(s,e,True)
            for name,p in plans.items():
                if name not in obj:
                    continue
                row=obj[name]
                row['edge_windows']=self._edge(s,u,p,lo,strict,fast)
                row['edge_now']=any(w['request']<=EPS for w in row['edge_windows'])
        return obj

    def _features(self,s,u,e,own,roll,threat,turned):
        raw=super()._features(s,u,e,own,roll,threat,turned)
        if len(raw)==len(self.feature_names):
            return raw  # no discretionary choice
        edge=roll.get('light',{}).get('edge_now',False)
        features=list(raw)
        if roll:
            for kind,feature in [('light','light_catch'),('run_heavy','heavy_catch')]:
                row=roll.get(kind,{})
                strict=any(w['request']<=EPS and w['strict']>EPS for w in row.get('windows',()))
                if not strict:
                    features[self.feature_names.index(feature)]=0.
            if edge:
                # Do not actively reward uncertain catches. Restore the
                # baseline instead of discouraging a plausible second thrust.
                for key in ('light_short','enemy_roll_approach'):
                    features[self.feature_names.index(key)]=0.
            if s.us==self.flame:
                # Unknown residual step at release. A possible buff hit must
                # not be reused as proof of the follow-up.
                for key in ('light_short','enemy_roll_approach'):
                    features[self.feature_names.index(key)]=0.
                return tuple(.5*x for x in features)+(float(edge),)
        return tuple(features)+(float(edge),)
