"""Complete-episode V2235. Evaluate credit choices by paired, held-out game.
This module never adds tactical requests or changes any live action mask.
"""
from base35 import *
import json
from collections import Counter
from copy import deepcopy
from returns26 import estimate
LOCAL_GAMMA=2.**(-1./27)
def add_returns(ds):
    from collections import defaultdict
    eps=read(T/'batch.json')['episodes']
    actual=defaultdict(list)
    run=T.parents[1]/'live/human_restart_v2234_next_v2234_01'
    for r in src.rows(run/'transitions.jsonl'):
        if r['event']=='transition':
            actual[r['before']['episode_id']].append(r)
    for d in ds:
        ep=eps[d['game']-1]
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

def normalize(ds):
    for side in ROLES:
        sub=[d for d in ds if d['side']==side]
        den=sum(np.abs(d['weight']).sum() for d in sub)
        assert np.isfinite(den) and den>0
        for d in sub:d['weight']/=(2*den)
        assert abs(sum(np.abs(d['weight']).sum()for d in sub)-.5)<1e-9

def weights(ds,fraction,center=False):
    # Unmodified long-horizon weighting is one end of this interpolation.
    # Local credit uses every verified tactic decision, including waits.
    assert 0<=fraction<=1
    for side in ROLES:
        sub=[d for d in ds if d['side']==side]
        mu,sd=standardize(sub,'local')
        for d in sub:
            z=(d['local']-mu)/sd
            if center:
                # Partial within-episode centering. Keep half of the original
                # between-game contrast to credit the terminal result too.
                z-=.5*z.mean()
                global_mean,global_sd=standardize(sub,'A')
                zz=(d['A']-global_mean)/global_sd
                zz-=.5*zz.mean()
                if side=='host':
                    v=np.clip(zz,-3,3)*np.clip(np.exp(d['ref']-d['logged_lp']),.8,1.2)
                else:
                    v=np.exp(np.clip(zz,-2,2))
                d['weight']=v/len(v)
            if side=='host':
                ratios=np.clip(np.exp(d['ref']-d['logged_lp']),.8,1.2)
                w=np.clip(z,-3,3)*ratios
            else:
                w=np.exp(np.clip(z,-2,2))
            # A shorter credit horizon for tactical choices. Keep ground
            # locomotion-only rows in the unmodified return estimator.
            d['short_w']=w*d['free_tactic']/len(w)
        if center:
            den=sum(np.abs(d['weight']).sum() for d in sub)
            for d in sub:d['weight']/=2*den
        scale=sum(np.abs(d['short_w']).sum() for d in sub)
        assert scale>0
        for d in sub:d['weight']=(1-fraction)*d['weight']+fraction*d['short_w']/(2*scale)
    normalize(ds)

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
                change=score(net,x,a,m,d['parent_mass'][ix])-torch.from_numpy(d['ref'][ix])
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

def init():
    runtime()
    spec=lineage()
    base,meta,_=src.get(BASE)
    assert parent_check(base,meta['manifest'])
    ds=add_returns(dataset())
    info=configure(base.policy,ds)
    print('verified',sum(len(d['a'])for d in ds),max(q.get('max_behavior_error',0.)for q in info),flush=True)
    return base,meta,ds,info,spec

# Chronological groups stay together, with both perspectives kept in the
# same fold. No source labels, drill or pre-V2234 game is mixed in.
SETTINGS={'prior':(.4,False),'local':(.7,False),'center':(.4,True)}
@torch.no_grad()
def heldout(net,train,test):
    scores=[]
    for d in test:
        diff=evaluate(net,d)-d['ref']
        mask=d['free_tactic']
        stats=dict(game=d['game'],role=d['side'],drift=float(np.abs(diff).mean()))
        # New observations are the same recorded states for all fits.
        # Compare all tactical choices, with no response from the opponent simulated.
        r=np.expm1(diff).clip(-.2,.2)
        for key in ('near','A'):
            mu,sd=standardize([x for x in train if x['side']==d['side']],key)
            z=np.clip((d[key]-mu)/sd,-3.,3.)
            stats[key]=float((z[mask]*r[mask]).mean())
        # Auxiliary diagnostics on active recorded choices and outcomes,
        # never used for gradient weights or selecting individual examples.
        act=mask&(d['a'][:,2]!=0)
        stats['demo']=float(diff[mask].mean())
        for k,m in [('gain',act&(d['near']>0)),('loss',act&(d['near']<0)),('roll',mask&(d['a'][:,2]==1))]:
            stats[k]=float(r[m].mean()) if np.any(m) else None
            stats[k+'_n']=int(m.sum())
        scores.append(stats)
    return scores

def cross():
    model,meta,data,_,spec=init()
    start=deepcopy(model.policy.state_dict())
    out=[]
    for block in range(3):
        train=[x for x in data if (x['game']-1)//4!=block]
        test=[x for x in data if (x['game']-1)//4==block]
        assert len(train)==16 and len(test)==8 and not {d['game']for d in train}&{d['game']for d in test}
        for mode,(f,ctr) in SETTINGS.items():
            model.policy.load_state_dict(start)
            configure(model.policy,train)
            weights(train,f,ctr)
            update(model.policy,train,1)
            result=heldout(model.policy,train,test)
            out.extend(dict(fold=block,mode=mode,f=f,center=ctr,step=1,**r) for r in result)
            print(block,mode,round(np.mean([r['near']for r in result if r['role']=='host']),6),flush=True)
            write(T/'cross_progress.json',out)
    summary=[]
    for side in ROLES:
        for name in SETTINGS:
            z=[r for r in out if r['role']==side and r['mode']==name]
            assert len(set(r['game']for r in z))==len(z)==12
            summary.append(dict(side=side,mode=name,positive_games=sum(r['near']>0 for r in z),
                **{k:float(np.mean([r[k]for r in z if r[k] is not None])) for k in ('A','near','demo','drift','gain','loss','roll')}))
    write(T/'cross.json',dict(summary=summary,rows=out,code=sha(__file__),dataset=sha(T/'batch.json'),
        scope='three paired development folds from V2234, no autonomous trial'))
    print(summary,flush=True)
if __name__=='__main__':
    cross()
