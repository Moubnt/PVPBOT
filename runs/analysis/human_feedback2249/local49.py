"""Train the existing 32-unit spacing readout against grouped comparisons of signed realized returns.
All features are observations already consumed by the live actor. No new outputs.
"""
import sys, json,hashlib, numpy as np, torch, os
from pathlib import Path
import torch.nn as nn
T=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def inputs():
    source=T/'space.npz'
    proof=read(T/'space.json')
    assert proof['data']==sha(source) and proof['code']==sha(T/'space49.py') and proof['source']==sha(T/'pool.json')
    z=dict(np.load(source,allow_pickle=False))
    return z
def blockmask(z,block):
    return (z['version']>=2237)&np.isin(z['game'],[[1,3,5,8,10,11],[2,4,6,7,9,12],[]][block])
def make_net():
    p=T.parent/'human_feedback2248/trial01'
    assert sha(p/'state.pt')==read(p/'fit.json')['state']
    src=torch.load(p/'state.pt',weights_only=True,map_location='cpu')['policy']
    m=nn.Sequential(nn.Linear(71,32),nn.Tanh(),nn.Linear(32,1))
    root='spacing_light_readout.net.'
    m.load_state_dict({k[len(root):]:v for k,v in src.items()if k.startswith(root)})
    return m

def targets(z,block,roll,matched=False):
    proof=read(T/'window.json')
    assert sha(T/'space.json')==proof['src'] and sha(T/'window.npy')==proof['data'] and sha(T/'window49.py')==proof['program']
    # Identify local differences without assigning rewards to an untried action.
    # No chosen animation IDs, hit flags, game winners or probes enter grouping.
    tok=z['tok'][:,1]; a=z['act'][:,2]
    game=z['version']*100+z['game']; s=z['seq']
    x=z['features']; active=z['stop']&(z['off']>3.)
    use=(~blockmask(z,block)) & z['legal'][:,1 if roll else 2]
    if not roll:use &= (z['p'][:,0]>0.)
    quick=np.clip(np.load(T/'window.npy'),-350,350)
    later=np.clip(z['value'].astype(float)*2612.,-350,350)
    money=(.75*quick+.25*later if roll else .25*quick+.75*later)
    groups=np.stack([tok, np.zeros(len(tok),int) if roll else active,
                     np.zeros(len(tok),int) if roll else z['legal'][:,1]],1)
    if matched:
        assert not roll
        # Match own animation as well as the enemy. Compare light vs deferral
        # only where those two choices were both seen. Exclude simultaneous roll
        # alternatives here to avoid learning that waiting equals a dodge.
        groups=np.column_stack([groups,z['tok'][:,0]])
        use &= np.isin(a,[0,2]) & (~z['legal'][:,1])
        money=.48*quick+.52*later
    pred=np.zeros(len(a)); audit=[]
    # One vote per observed trajectory segment. Repeated events in a game share weight.
    def stats(ix):
        row=np.cumsum(np.r_[True,(np.diff(game[ix])!=0)|(np.diff(s[ix])>8)])
        w=1./np.bincount(row)[row]
        _,inv=np.unique(game[ix],return_inverse=True)
        w/=np.sqrt(np.bincount(inv,weights=w)[inv])
        val=np.bincount(inv,weights=money[ix]*w)/np.bincount(inv,weights=w)
        return np.average(money[ix],weights=w),np.std(val,ddof=1)/np.sqrt(len(val)),w
    for key in np.unique(groups[use],axis=0):
        idx=np.flatnonzero(use & (groups==key).all(1))
        take=(a[idx]==(1 if roll else 2))
        j,k=idx[take],idx[~take]
        ne=min(len(np.unique(game[j])),len(np.unique(game[k])))
        if ne<(6 if matched else 4) or min(len(j),len(k))<5:continue
        r,se,w=stats(j); v,ve,h=stats(k)
        diff=r-v
        if matched:
            # Overlap across distance, relative speed and phase is necessary.
            # Compare per-episode averages. A long wait is one opportunity.
            j0,k0=j,k
            def overlap(ix,refs):
                f=x[:,[2,6,15]]/np.array([.20,.95,.08])
                return np.concatenate([(((f[q,None]-f[None,refs])**2).sum(2).min(1)<3.) for q in np.array_split(ix,max(1,len(ix)//160))])
            j=j0[overlap(j0,k0)];k=k0[overlap(k0,j0)]
            ne=min(len(np.unique(game[j])),len(np.unique(game[k])))
            if ne<5:continue
            idx=np.sort(np.r_[j,k])
            r,se,w=stats(j);v,ve,h=stats(k);diff=r-v
        # Require evidence of cost for risk reduction. Preserve existing rolls
        # when the non-roll group can simply be standing outside of reach.
        noise=np.hypot(se,ve)
        gap=np.sign(diff)*max(abs(diff)-.55*noise-10.,0.)
        if roll and (gap<=0 or v>=-45):continue
        if not roll and (gap==0 or (gap>0 and r<0) or (gap<0 and r>(-30 if matched else -45))):continue
        features=x[:,[2,6,15,21]]/np.array([.18,.83,.09,.11])
        def estimate_at(q,refs,weight,mu):
            d=features[q,None,:]-features[None,refs,:]
            kernel=np.exp(-.5*(d*d).sum(2))*weight[None,:]
            count=kernel.sum(1)
            return (kernel@money[refs]+mu*2)/(count+2),count
        for i in range(0,len(idx),128):
            q=idx[i:i+128]
            pos,ns=estimate_at(q,j,w,r);alt,nt=estimate_at(q,k,h,v)
            near=np.clip(np.minimum(ns,nt)/1.5,0,1)
            strength=np.clip((pos-alt)*np.sign(gap)/110.,0,1)*np.clip(abs(gap)/75.,0,1)
            strength*=np.sqrt(near)*np.sqrt(ne/(ne+4))
            if roll:
                # Compare the existing roll odds with the *whole* remaining choice
                # mass, including strongly preferred alternatives to waiting.
                odds=np.log(np.clip(z['p'][q,2],1e-10,1-1e-10)/(1.-np.clip(z['p'][q,2],1e-10,1-1e-10)))
                change=(1.45-odds).clip(0.,12.)*strength
            else:
                # Cap the logit shift. Do not normalize an entire action to zero.
                excess=np.maximum(0.,-np.sign(gap)*z['pre'][q])
                change=np.sign(gap)*(excess.clip(0.,11.)+1.2)*strength*z['temp'][q]
            pred[q]=change
        audit.append(dict(token=int(key[0]),own=int(key[3]) if matched else None,stop=bool(key[1]),roll=bool(key[2]) or roll,chosen=len(j),other=len(k),games=ne,mean=float(r),alt=float(v),stderr=float(noise),margin=float(gap),mean_adjustment=float(pred[idx].mean())))
    assert not pred[blockmask(z,block)].any()
    return pred,audit
def calibrated(z,block,strength):
    # Independent duels, one vote per decision opening. Reduce overconfidence
    # without asserting that an unobserved alternative would have dealt damage.
    v=z['version'];game=v*100+z['game']; s=z['seq'];a=z['act'][:,2]; m=z['legal']
    u,t=z['tok'].T; f=z['features']
    family=np.where(np.isin(u,[46,47,48,49]),46,np.where(np.isin(u,[456,457,458,459]),456,u))
    change=np.r_[True,(np.diff(s)>6)|(np.diff(game)!=0)|(np.diff(t)!=0)|(np.diff(family)!=0)]
    legal=(~blockmask(z,block))&m[:,0]&m[:,2]&(m.sum(1)==2)
    choose=legal&change&(a==2)&(z['p'][:,0]>.80)
    quick=np.load(T/'window.npy')
    val=z['value'].astype(float)*2612.
    amounts=.60*np.clip(val,-380.,380.)+.40*np.clip(quick,-380.,380.)
    pairs=np.column_stack([family,t])
    delta=np.zeros(len(a));audit=[]
    for me,opp in np.unique(pairs[choose],axis=0):
        sel=(family==me)&(t==opp)
        ids=np.flatnonzero(choose&sel)
        gs,inv=np.unique(game[ids],return_inverse=True)
        if len(gs)<6:continue
        r=np.bincount(inv,weights=amounts[ids])/np.bincount(inv)
        upper=r.mean()+1.5*r.std(ddof=1)/np.sqrt(len(gs))
        if upper>=-50. or np.mean(r<-65)<.65:continue
        # Leave the query's match out; pull high confidence toward neutral
        # in proportion to recurring cost. Tether unrelated decisions.
        query=np.flatnonzero(legal&sel&(z['p'][:,0]>.52))
        feat=f[:,[2,6,15]]/np.array([.24,1.,.070])
        sim=np.exp(-.5*((feat[query,None]-feat[None,ids])**2).sum(2))
        sim*=game[query,None]!=game[None,ids]
        sim/=np.bincount(inv)[inv][None,:]
        n=sim.sum(1)
        local=(sim@amounts[ids])/(n+1.)
        margin=np.clip((-local-45.)/125.,0.,1.)*np.minimum(1.,n/4.)
        shift=np.maximum(0.,z['pre'][query]-.15).clip(0.,8.)
        delta[query]=-strength*z['temp'][query]*shift*margin
        audit.append(dict(token=int(opp),own=int(me),games=len(gs),n=len(ids),upper=float(upper),mean=float(r.mean()),adjusted=int(np.count_nonzero(margin)),confidence=True))
    return delta,audit

def repeat_cost(z,block,scale):
    # Repeated opportunity cost at the action that can still be changed.
    # Each game has one vote per context. No counterfactual success labels.
    u,t=z['tok'].T; game=z['version']*100+z['game']; s=z['seq']
    a=z['act'][:,2];m=z['legal'];p=z['p'][:,0];x=z['features']
    cost=.63*np.clip(z['value']*2612.,-380.,380.)+.37*np.clip(np.load(T/'window.npy'),-380,380)
    valid=(~blockmask(z,block)) & m[:,0] & m[:,2] & (m.sum(1)==2)
    tokens=np.column_stack((u,t))
    out=np.zeros(len(a));audit=[]
    for own,opp in np.unique(tokens[valid&(a==2)],axis=0):
        sel=valid&(u==own)&(t==opp)
        j=np.flatnonzero(sel&(a==2)&(p>.45))
        games,gi=np.unique(game[j],return_inverse=True)
        if len(games)<7:continue
        r=np.bincount(gi,weights=cost[j])/np.bincount(gi)
        upper=r.mean()+1.35*r.std(ddof=1)/np.sqrt(len(games))
        if upper>-65 or (r<-55).mean()<.70:continue
        f=x[:,[2,6,15]]/np.array([.22,.87,.065])
        # Do not infer a better choice when comparable delayed actions lost
        # just as much. No continuation partials treated as separate wins.
        ks=np.flatnonzero(sel&(a==0))
        def compare(q,ix):
            _,inv=np.unique(game[ix],return_inverse=True)
            w=np.exp(-.5*((f[q,None]-f[None,ix])**2).sum(2))
            w*=game[q,None]!=game[None,ix]
            w/=np.bincount(inv)[inv][None,:]
            n=w.sum(1)
            return w@cost[ix]/(n+.5),n
        q=np.flatnonzero(sel&(p>.1))
        r0,n=compare(q,j); rw,nw=compare(q,ks)
        advantage=np.minimum(0,r0-np.minimum(0,rw))
        weight=np.clip((-advantage-35)/135.,0.,1.)*np.clip(n/5.,0.,1.)
        margin=np.clip(z['pre'][q]+2.2,0.,9.)
        shift=scale*margin*weight
        out[q]=-shift*z['temp'][q]
        audit.append(dict(token=int(opp),own=int(own),games=len(games),upper=float(upper),adjusted=int((shift>0).sum()),mean_delta=float(out[q].mean()),temporal=True))
    return out,audit

LIGHT_EPOCHS=1450
def measured_risk(z,block,scale):
    # Offline estimate of the *additional* cost of early commitment. Each
    # game can contribute at most one unit of support per query and choice.
    # No decisions use any future information at execution time.
    a=z['act'][:,2]; f=z['features']; game=z['version']*100+z['game']
    match=(~blockmask(z,block)) & (z['tok'][:,1]==5206) & z['legal'][:,2]
    qi=np.flatnonzero(match)
    # Limit inference to states resembling outcomes in the fitting fold.
    q=np.load(T/'window.npy')
    r=np.clip(.75*z['value']*2612+.25*q,-320,320)
    x=f[:,[2,15,6]]/np.array([.116,.045,1.7])
    def estimate(use):
        ids=np.flatnonzero(match&use)
        sim=np.exp(-.5*((x[qi,None]-x[None,ids])**2).sum(2))
        for g in np.unique(game[ids]):
            ix=game[ids]==g
            sim[:,ix]/=np.maximum(1.,sim[:,ix].sum(1,keepdims=True))
        n=sim.sum(1)
        return (sim@r[ids])/(n+1.5),n
    light,n=estimate(a==2)
    wait,j=estimate((a==0)|(a==1))
    # A subsequent attack can also spoil the 'wait' outcome. Mix a
    # conservative paired contrast with the absolute exposure evidence.
    risk=np.minimum(np.clip((-light-12.)/103.,0.,1.),np.clip((wait-light+32.)/60.,0.,1.))
    risk*=np.clip(np.minimum(n,j)/4.,0.,1.)
    shift=np.zeros(len(a))
    odds=z['pre'][qi]-np.logaddexp(0.,np.where(z['legal'][qi,1],z['roll_pre'][qi],-60.))
    shift[qi]=-scale*risk*np.clip(odds+3.8,0.,25.)*z['temp'][qi]
    detail=dict(token=5206,training_games=len(np.unique(game[qi])),early_risk=True,scale=scale,
                adjusted=int((shift<0.).sum()),min_shift=float(shift.min()))
    return shift,detail

def fit(z,net,block,kind,epochs):
    torch.manual_seed(2243)
    train=~blockmask(z,block)
    scale={'balanced':.82,'timing':1.1,'guard':.59,'patient':1.42}.get(kind)
    if scale:kind='hybrid'
    offset,audit=targets(z,block,False)
    if kind in ('matched','blend','precise'):
        narrower,detail=targets(z,block,False,True)
        # Back off to the group estimate at small scale when the matched data
        # are sparse. Never sum contradictory gradients as independent events.
        a,b={'matched':(.54,.09),'blend':(.72,.22),'precise':(.92,0.)}[kind]
        offset=np.where(narrower!=0,a*narrower,b*offset)
        audit+=detail
    if kind in ('share','pair','hybrid'):
        # For all contexts showing a credible advantage of rolling over
        # alternative actions, estimate how much the light bias competes
        # with the roll. Only penalize observed costly attacks. Cap the
        # change and tether the optimizer to all unrelated encounters.
        better,evidence=targets(z,block,True)
        g=z['version']*100+z['game']
        a=z['act'][:,2]; t=z['tok'][:,1]; f=z['features']
        add=np.zeros(len(a))
        for row in evidence:
            mask=train & (t==row['token']) & z['legal'][:,1] & z['legal'][:,2]
            ids=np.flatnonzero(mask & (a==2))
            if len(np.unique(g[ids]))<3:continue
            cost=np.clip(z['value'][ids]*2612,-300.,300.)
            rr=np.array([np.mean(cost[g[ids]==u]) for u in np.unique(g[ids])])
            conservative=rr.mean()+.5*rr.std(ddof=1)/np.sqrt(len(rr))
            if conservative>=0:continue
            q=np.flatnonzero(mask & (better>0) & (z['p'][:,0]>.1))
            if not len(q):continue
            x=f[:,[2,6,15]]/np.array([.16,.78,.09])
            sim=np.exp(-.5*((x[q,None]-x[None,ids])**2).sum(2))
            avg=(sim@cost+conservative*2.)/(2.+sim.sum(1))
            strength=np.clip(-avg/140.,0,1.)*np.clip(-conservative/80.,0,1.)
            # Split correction over both readouts in proportion to existing
            # action odds, without increasing the incentive to stand still.
            delta=np.minimum(better[q],np.clip(z['pre'][q]+1.,0.,12.))*strength
            add[q]=-delta*z['temp'][q]
            audit.append(dict(token=int(row['token']),n=len(ids),games=len(rr),adjusted=len(q),conservative=float(conservative),paired=True))
        offset=.36*offset+(.49 if kind in ('share','hybrid') else .88)*add
    if kind in ('adapt','regular','steady','decisive'):
        factor={'adapt':.8,'regular':.52,'steady':.32,'decisive':1.04}[kind]
        delta,detail=calibrated(z,block,factor)
        narrower,matched=targets(z,block,False,True)
        offset=np.where(delta!=0,delta,np.where(narrower!=0,.62*narrower,.14*offset))
        audit+=detail+matched
    if kind in ('sequence','hybrid','cautious','extended'):
        change,record=repeat_cost(z,block,{'sequence':.88,'hybrid':.89,'cautious':.50,'extended':1.30}[kind])
        narrow,additional=targets(z,block,False,True)
        back=np.where(narrow!=0,.57*narrow,.12*offset)
        if kind=='hybrid':back=np.where(z['legal'][:,1],offset,back)
        offset=np.where(change!=0,change,back)
        audit+=record+additional
    if scale:
        delta,history=measured_risk(z,block,scale)
        audit.append(history)
        offset=np.where(delta<0.,np.minimum(delta,offset),offset)
    x=torch.from_numpy(z['features']); y=torch.from_numpy(z['base'])
    assert (net(x).detach()[:,0]-y).abs().max()<.001
    for p in net.parameters():p.requires_grad_(True)
    opt=torch.optim.Adam(net.parameters(),lr=.008)
    strength={'sequence':1.,'hybrid':1.,'cautious':1.,'extended':1.,'adapt':1.,'regular':1.,'steady':1.,'decisive':1.,'soft':.40,'broad':.84,'reserve':.12,'share':1.,'pair':1.,'matched':1.,'blend':1.,'precise':1.}[kind]
    target=y+torch.from_numpy(offset*strength).float()
    focus=torch.from_numpy(np.flatnonzero(train&(offset!=0)))
    other=torch.from_numpy(np.flatnonzero(train&(offset==0)))
    assert len(focus) and len(other)
    ref=torch.from_numpy(z['p'][:,0]).float().clamp(1e-7,1.-1e-7).logit()
    for step in range(epochs):
        if step in (epochs*3//4,epochs*9//10):opt.param_groups[0]['lr']*=.23
        idx=other[torch.randint(len(other),(2168,))]
        sub=focus[torch.randint(len(focus),(768,))]
        if scale:
            if not step:select=torch.from_numpy(np.flatnonzero(delta<0.))
            sub=torch.cat([sub,select[torch.randint(len(select),(200,))]])
        ids=torch.cat([sub,idx])
        pred=net(x[ids])[:,0]; err=(pred-target[ids]).square()
        k=len(sub)
        d=(pred[k:]-y[idx])*.5
        penalty=(torch.sigmoid(ref[idx]+d)-torch.sigmoid(ref[idx])).square().mean()
        loss=.22*err[:k].mean()+err[k:].mean()+25*penalty
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    return opt,audit

if __name__=='__main__':
    import psutil
    block=int(sys.argv[1]);psutil.Process().cpu_affinity([12+block]);torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    z=inputs()
    (T/'development').mkdir(exist_ok=True)
    for kind in sys.argv[2:] or ('reserve','soft','broad','share','pair'):
        net=make_net()
        opt,audit=fit(z,net,block,kind,LIGHT_EPOCHS)
        print(kind,[(a['token'],round(a['margin'],2),round(a['mean_adjustment'],2))for a in audit if 'margin'in a],flush=True)
        torch.save(dict(head=net.state_dict(),opt=opt.state_dict(),audit=audit,source=sha(Path(__file__))),T/'development'/f'local_{block}_{kind}.pt')
