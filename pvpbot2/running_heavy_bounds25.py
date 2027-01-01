"""Library, straight locked running heavy. Supplement the geometric query.

From d2 + v1: at the input edge the last observed straight hit and first
observed straight miss bracket the frontier for two fixed reaction times.
Do not extrapolate that bracket to an already moving or turning opponent.
"""
import hashlib
from pathlib import Path
from .running_heavy_guide import RunningHeavyGuide
from .spatial_precision import IDLE, pos


class HeavyBounds25(RunningHeavyGuide):
    def __init__(self,physics=None):
        super().__init__(physics)
        self.digest=hashlib.sha256(self.digest.encode()+Path(__file__).read_bytes()).hexdigest()

    def catch(self,obs,i,*,lags=(1.,1.5,2.)):
        r=super().catch(obs,i,lags=lags)
        if r:
            for p in r['plans']:
                v=p['nominal']
                if 'body_contact' in v['flags']:
                    p.update(feasible=None,across_lags=False)
                p['sensitive']=(not p['across_lags'] or v['margin'] is None or abs(v['margin'])<.2 or
                                bool(set(v['flags']) & {'turn','wall','body_contact','reversal'}))
        return r

    def opener(self,obs,i,*,reaction_ms=150.,motion='hot'):
        r=super().opener(obs,i,reaction_ms=reaction_ms,motion=motion)
        if r is None:
            return None
        r.update(raw_escape=r['out_of_range'],raw_margin=r['margin'],band=None)
        if 'body_contact' in r['flags']:
            r.update(out_of_range=None,sensitive=True)
        if (r['out_of_range'] is None or motion!='hot' or reaction_ms not in (0.,150.)
                or obs[i]['foe']['id']!=IDLE or r['already_retreating']
                or set(r['flags']) & {'wall','turn','reversal','changing_heading'}):
            return r
        a,b=(2.970,3.282) if reaction_ms==0. else (4.062,4.463)
        d=abs(pos(obs[i]['me'])-pos(obs[i]['foe']))
        m=round((a+b)/2.-d,4)
        r.update(band=[a,b],sensitive=a-.10<d<b+.10,margin=m,out_of_range=m<0)
        return r
