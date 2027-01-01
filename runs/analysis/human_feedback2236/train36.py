"""Complete-episode V2236. Evaluate credit choices by paired, held-out game.
This module never adds tactical requests or changes any live action mask.
"""
from base36 import *
import json
from collections import Counter
from copy import deepcopy
from returns26 import estimate
LOCAL_GAMMA=2.**(-1./27)
def add_returns(ds):
    from collections import defaultdict
    eps={(e['group'],e['local']):e for e in read(T/'pool.json')['episodes']}
    actual=defaultdict(list)
    for v in [2234,2235]:
        run=T.parents[1]/f'live/human_restart_v{v}_next_v{v}_01'
        for r in src.rows(run/'transitions.jsonl'):
            if r['event']=='transition':
                actual[r['before']['episode_id']].append(r)
    for d in ds:
        ep=eps[d['group'],d['game']]
        own=d['side']=='host'
        seq=d['seq']
        net=np.zeros(len(seq),np.float64)
        tally=Counter()
        if own:
            tt=actual[ep['episode']]
            assert len(seq)==len(tt)
            for i,t in enumerate(tt):
                assert t['before']['sample_id'].endswith(':'+str(seq[i]))
                for e in t['hp_events']:
                    if e['kind']!='damage':continue
                    assert e['actor'] in ('self','enemy') and e['scope']=='combat'
                    direction=1 if e['actor']=='enemy' else -1
                    net[i]+=direction*e['amount']
                    tally[direction]+=e['amount']
        else:
            for s,side,amount,kind in ep['human']['damage']:
                direction=1 if side=='opponent' else -1
                index=int(s)-1-int(seq[0])
                assert 0<=index<len(seq) and seq[index]==s-1
                net[index]+=direction*amount
                tally[direction]+=amount
        assert (tally[1],tally[-1])==((ep['dealt'],ep['taken']) if own else (ep['taken'],ep['dealt'])),tally
        # Use the same trusted return estimator. No terminal bonuses or imagined
        # opponent probabilities enter the local HP comparison.
        rb=estimate(ep,[dict(reward=v/2612,action=dict(value_estimate=0.)) for v in net],
            dict(gamma=LOCAL_GAMMA,gae_lambda=1.))
        d['local']=np.asarray(rb.returns[d['j'],0],np.float64)
        # Distinct validation horizon, never used as a target.
        cs=np.r_[0.,np.cumsum(net)]/2612.
        d['near']=cs[np.minimum(d['j']+45,len(net))]-cs[d['j']]
        d['free_tactic']=d['m'][:,12:].sum(1)>1
        d['seq_id']=seq[d['j']]
    return ds

def standardize(train, key):
    mu=np.mean([d[key].mean() for d in train])
    sd=math.sqrt(np.mean([np.mean((d[key]-mu)**2) for d in train]))
    assert sd>0 and np.isfinite(sd)
    return float(mu),sd

def update(net,stream,steps,evaluate_at=None):
    trained=params(net)
    for k,p in net.named_parameters():p.requires_grad_(k in trained)
    opt=torch.optim.Adam(trained.values(),lr=RATE,eps=1e-5)
    evidence=[]
    for epoch in range(steps):
        total=0.
        opt.zero_grad(set_to_none=True)
        for d in stream:
            for ix,x,a,m in chunks(d):
                change=score(net,x,a,m,d['parent_mass'][ix],d['side']=='human')-torch.from_numpy(d['ref'][ix])
                w=torch.from_numpy(d['weight'][ix])
                if d['side']=='host':
                    ratio=change.exp()
                    component=torch.minimum(w*ratio,w*ratio.clamp(.9,1.1))
                else:
                    component=w*change
                loss=-component.sum()
                assert torch.isfinite(loss)
                loss.backward()
                total+=float(loss.detach())
        grad=torch.nn.utils.clip_grad_norm_(list(trained.values()),max_norm=.5,error_if_nonfinite=True)
        assert grad>0
        opt.step()
        evidence.append(dict(epoch=epoch+1,loss=total,grad_norm=float(grad)))
        if evaluate_at:evaluate_at(epoch+1)
    return trained,opt,evidence


from cache36 import core
from collections import defaultdict
from itertools import groupby
from pathlib import Path
import os,time
HUMAN_MASS=.045
# History is the fraction of the auxiliary human objective, never of host returns.
SETTINGS={'recent':0.,'balanced':.5,'history':.8}
def init(final=False):
    runtime()
    spec=lineage()
    base,meta,_=src.get(BASE)
    assert parent_check(base,meta['manifest'])
    cache=read(T/'reference.json')
    assert cache['files']==dict(core())
    key=lambda d:(d['group'],d['game'],d.get('side',d.get('role')))
    lookup={key(r):r for r in cache['result']}
    ds=add_returns(dataset('batch.json' if final else 'pool.json'))
    info=[]
    for d in ds:
        r=lookup[key(d)]
        d['ref']=np.array(r['values'])
        assert len(d['a'])==len(d['ref'])==r['observations'] and np.isfinite(d['ref']).all()
        info.append({k:x for k,x in r.items() if k!='values'})
        # Downweight clusters of neighbouring decisions without using the chosen
        # action, category of hit, outcome or human opinions to set the weights.
        j=d['j']
        neighbours=np.searchsorted(j,j+8)-np.searchsorted(j,j-7)
        d['group_w']=1./np.sqrt(neighbours)
        if d['side']=='human':
            a=d['a']
            cuts=(np.diff(j)!=1)|(a[1:]!=a[:-1]).any(axis=1)|(a[1:,2]!=0)
            ids=np.cumsum(np.r_[0,cuts])
            d['group_w']=1./np.bincount(ids)[ids]
    print('verified',sum(len(d['a']) for d in ds),'records',len(ds),flush=True)
    return base,meta,ds,info,spec

def weights(ds,history):
    hos=[d for d in ds if d['side']=='host']
    ml,sl=standardize(hos,'local')
    ma,sa=standardize(hos,'A')
    for d in hos:
        w=d['group_w']
        z=(d['local']-ml)/sl
        a=(d['A']-ma)/sa
        ratio=np.exp(d['ref']-d['logged_lp']).clip(.8,1.2)
        # Reduce outcome confounding within games. No isolated targeted punishment.
        wl=(z-.5*z.mean()).clip(-3.,3.)*ratio*w*d['free_tactic']
        wa=(a-.5*a.mean()).clip(-3.,3.)*ratio*w
        d['weight']=.55*wl/max(abs(wl).sum(),1.e-8)+.45*wa/max(abs(wa).sum(),1.e-8)
    def set_mass(sub,z):
        den=sum(abs(d['weight']).sum() for d in sub)
        assert den>0
        for d in sub:d['weight']*=z/den
    for v in (2234,2235):set_mass([d for d in hos if d['version']==v],(1.-HUMAN_MASS)*.5)
    for previous,f in [(False,1.-history),(True,history)]:
        humans=[d for d in ds if d['side']=='human' and (d['version']<2235)==previous]
        if f==0:
            assert not humans
            continue
        # No joint wait supervision. Contrast successful and costly trajectories
        # within the same demonstrated direction/sprint action. The frequent
        # backward/side step by itself cannot build up a global imitation prior.
        n=lambda k:np.concatenate([d[k] for d in humans])
        x=n('a');z=n('local');u=n('A')
        v=.55*((z-z.mean())/max(z.std(),.03)).clip(-2,2)+.45*((u-u.mean())/max(u.std(),.03)).clip(-2,2)
        w=n('group_w')
        moves=x[:,2]==0
        active=~moves
        for dr,sp in set(map(tuple,x[moves,:2])):
            ix=moves&(x[:,0]==dr)&(x[:,1]==sp)
            v[ix]-=np.average(v[ix],weights=w[ix])
        # Few matched tactical examples. Keep them bounded and do not magnify
        # a rare attack with inverse frequency. Unmatched actions are absent.
        v[active]=np.expm1(np.clip(v[active],-.7,.7))
        idx=0
        for d in humans:
            end=idx+len(d['a'])
            d['weight']=(w*v)[idx:end].copy()
            idx=end
        set_mass(humans,HUMAN_MASS*f)
    assert abs(sum(abs(d['weight']).sum()for d in ds)-1)<1e-7

def pick(ds,history):
    return [d for d in ds if d['side']=='host' or d['version']==2235 or history>0]
def combined(ds):
    return [dict(side=role,**{k:np.concatenate([d[k] for d in ds if d['side']==role]) for k in ('a','x','m','parent_mass','ref','weight')}) for role in ROLES]

@torch.no_grad()
def validate(net,train,test):
    out=[]
    for d in test:
        diff=evaluate(net,d)-d['ref']
        change=np.expm1(diff).clip(-.2,.2)
        host=d['side']=='host';ix=d['free_tactic'] if host else np.ones(len(diff),bool)
        stats=dict(game=d['game'],role=d['side'],n=int(ix.sum()),drift=float(np.abs(diff).mean()),maxchange=float(np.abs(diff).max()))
        assert ix.any()
        for key in ('A','near'):
            mu,sd=standardize([x for x in train if x['side']==d['side']],key)
            z=((d[key]-mu)/sd).clip(-3.,3.)
            stats[key]=float(np.mean(z[ix]*change[ix]))
        for k,g in [('gain',d['near']>0),('loss',d['near']<0),('roll',d['a'][:,2]==1)]:
            m=ix & g & (d['a'][:,2]!=0)
            stats[k]=float(change[m].mean()) if m.any() else None
        out.append(stats)
    return out

def evaluate_fold(block):
    # The twelve genuinely fresh games were not used by the parent.
    # Group both perspectives together, with half of both halves held out.
    base,meta,ds,_,spec=init()
    seed=deepcopy(base.policy.state_dict())
    held={1,3,5,8,10,12} if block==0 else {2,4,6,7,9,11}
    test=[d for d in ds if d['version']==2235 and d['game']in held]
    train=[d for d in ds if not (d['version']==2235 and d['game']in held)]
    assert not {(d['version'],d['game'])for d in test}&{(d['version'],d['game'])for d in train}
    assert sum(d['side']=='host'for d in test)==6
    out=[]
    for mode,hist in SETTINGS.items():
        base.policy.load_state_dict(seed)
        group=pick(train,hist)
        weights(group,hist)
        def after(i):
            rows=validate(base.policy,group,test)
            out.extend(dict(fold=block,mode=mode,step=i,**row)for row in rows)
            print(block,mode,i, np.mean([r['near']for r in rows if r['role']=='host']),flush=True)
            write(T/f'progress_{block}.json',out)
        update(base.policy,combined(group),3,after)
    write(T/f'fold_{block}.json',dict(code=sha(__file__),base=sha(T/'base36.py'),pool=sha(T/'pool.json'),rows=out))
if __name__=='__main__':evaluate_fold(int(sys.argv[1]))

