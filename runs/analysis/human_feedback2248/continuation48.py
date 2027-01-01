"""Adjust the optional reset output at train time, using delayed dual-sided HP.
Use duel means and shrink overlap estimates. No hand-picked tags or future
information go into observations, and no new runtime path is introduced.
"""
from collections import defaultdict
import numpy as np
import torch

def estimate(ds):
    # use only paired alternatives with the same legal choices and current
    # animations; censored encounters don't estimate the 2nd exchange.
    rows=[]; by=defaultdict(lambda:defaultdict(list))
    for d in ds:
        if d['side']!='host':continue
        m=d['m'][:,12:]
        for j in np.flatnonzero(m[:,10]&m[:,0]):
            g=(int(d['version']),int(d['game']))
            key=tuple(map(int,d['tokens'][j]))+tuple(map(int,np.flatnonzero(m[j])))
            act=int(d['a'][j,2])
            if act in (0,10) and key[2:]==(0,10) and d['j'][j]+38<=len(d['r']):
                by[key][act,g].append(np.clip(d['follow_net'][j],-380.,380.))
            rows.append((key,g,int(d['seq_id'][j]),d['x'][j]))
    evidence=[];target={};weights={}
    for k,v in by.items():
        a,b=[np.array([np.mean(l) for (t,g),l in v.items() if t==i])for i in (10,0)]
        if min(len(a),len(b))<2 or len(set(g for t,g in v))<4:continue
        # Wins and losses count symmetrically. Reduce the effect of noisy
        # contrasts and of groups with little support for one alternative.
        se=np.sqrt(sum(x.var(ddof=1)/len(x)for x in (a,b)))
        gap=float(a.mean()-b.mean())
        strength=np.clip((abs(gap)-.60*se-30.)/166.,0.,1.)
        strength*=min(1.,min(len(a),len(b))/3.)
        if strength<.10:continue
        target[k]=float(np.sign(gap)*strength)
        evidence.append(dict(key=k,reset_duels=len(a),other_duels=len(b),reset=float(a.mean()),other=float(b.mean()),stderr=float(se),target=target[k]))
    return rows,target,evidence

@torch.no_grad()
def correct(net,ds):
    rows,target,evidence=estimate(ds)
    hidden=[]
    # The same 32 existing features that the deployed reset output uses.
    last=net.tactic_only_residual.net[-1]
    hook=last.register_forward_pre_hook(lambda module,x:hidden.append(x[0].cpu().double().numpy()))
    try:
        for lo in range(0,len(rows),128):
            x=torch.from_numpy(np.stack([r[3] for r in rows[lo:lo+128]]))
            net.get_distribution(x)
    finally:
        hook.remove()
    h=np.concatenate(hidden);assert h.shape==(len(rows),32)
    X=np.column_stack((h,np.ones(len(h))))
    y=np.array([target.get(k,0.) for k,g,s,x in rows])
    group=defaultdict(list)
    for i,(k,g,_,_) in enumerate(rows):group[k,g].append(i)
    w=np.full(len(y),1./len(y))
    from collections import Counter
    counts=Counter(k for k,g in group)
    for (k,g),ix in group.items():
        if k in target:
            w[ix]+=.075/(counts[k]*len(ix))
    # Existing logit's ridge residual. Keep other action logits bit-identical.
    delta=np.linalg.solve(X.T@(X*w[:,None])+.0004*np.eye(X.shape[1]),X.T@(y*w))
    change=X@delta
    norm=float(np.linalg.norm(delta))
    alpha=1./max(1.,norm/2.,np.abs(change).max()/.95,np.sqrt(np.mean(change[y==0]**2))/.042)
    delta*=alpha;change*=alpha
    last.weight[10].add_(torch.as_tensor(delta[:-1],dtype=last.weight.dtype))
    last.bias[10].add_(float(delta[-1]))
    for e in evidence:
        e['change']=float(np.mean([change[i]for i,(k,g,s,x) in enumerate(rows)if k==e['key']]))
    return dict(observed=len(y),supported=int(np.count_nonzero(y)),groups=evidence,scale=alpha,
                max_shift=float(np.abs(change).max()),other_rms=float(np.sqrt(np.mean(change[y==0]**2))),
                prior='closed-form ridge on the preexisting output only, no running state')
