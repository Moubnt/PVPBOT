"""Regularized odds from observed HP in the second exchange.
The first ~0.4 s usually resolves the attack in progress. A reset
initiated now typically does not pay out until ~0.9 s later. Do not
use a fragment that ends before that outcome, or invent a better action.
"""
from collections import defaultdict
from runs.analysis.human_feedback2248.calibration48 import attach,ResetMixPrior
import numpy as np
import math

def learn(net,ds):
    prior=ResetMixPrior(net.full_tactic_schema)
    group=defaultdict(lambda:defaultdict(list))
    for d in ds:
        if d['side']!='host':continue
        g=(int(d['version']),int(d['game']))
        m=d['m'][:,12:];valid=m[:,0]&m[:,10]&(m.sum(axis=1)==2)
        valid&=(d['j']+38<=len(d['r']))
        ids=np.flatnonzero(valid)
        if not len(ids):continue
        mix=prior._mix_context(d['x'][ids],net.guard_reset_exploration)
        for j,b in zip(ids,mix,strict=True):
            if not 0.<b<1.:continue
            k=tuple(map(int,d['tokens'][j]))
            if min(k)<3:continue
            a=int(d['a'][j,2]);assert a in [0,10]
            group[k][a,g].append(float(np.clip(np.rint(d['follow_net'][j]),-380.,380.)))
    stats=[];weights=[]
    for key,sub in sorted(group.items()):
        x,y=[np.array([np.mean(z) for (t,g),z in sub.items()if t==a]) for a in (10,0)]
        # Each duel has at most one vote per choice. Require overlap and
        # replication across versions before changing the exploration bias.
        if min(len(x),len(y))<3 or len(set(g for t,g in sub))<5:continue
        if len(set(g[0]for t,g in sub))<2:continue
        effect=float(x.mean()-y.mean())
        se=math.sqrt(sum(u.var(ddof=1)/len(u) for u in (x,y)))
        # Soft-threshold a noisy difference using both its uncertainty and
        # half a light hit, then shrink the log odds for small effective n.
        ess=2./(1./len(x)+1./len(y))
        excess=max(0.,abs(effect)-.7*se-115.)
        shift=math.copysign(min(1.40,excess/87.*ess/(ess+2.)),effect)
        stats.append(dict(tokens=list(key),reset=len(x),keep=len(y),difference=effect,se=se,log_odds=shift))
        if shift:weights.append([*key,shift])
    return dict(format='reset_odds_v1',coefficients=weights),stats

def apply(net,ds):
    payload,stats=learn(net,ds)
    attach(net,payload)
    return dict(payload=payload,contrasts=stats)
