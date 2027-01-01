"""Fit local differences in damage returns at the first opportunity, per duel.
Light and roll readouts are unchanged at runtime. Historical inputs only.
"""
import sys, json,hashlib, numpy as np, torch, os
from pathlib import Path
import torch.nn as nn
T=Path(__file__).resolve().parent
from local48 import inputs,sha,read,make_net,blockmask,targets
def outcomes(z):
    # Net of all real damage events in the 36-tick interval. Compare it
    # to the original discounted return, including the price of a whiff.
    target=np.empty(len(z['seq']),float);target[:]=np.nan
    log=read(T/'space.json')
    for name,v in read(T/'pool.json')['sources'].items():
        packet=T.parent/v['batch']
        assert sha(packet)==v['batch_sha']
        for ep in read(packet)['episodes']:
            if ep['group']!=name:continue
            ix=(z['game']==ep['local'])&(z['version']==ep['version'])
            path=packet.parent/'batches'/ep['host']['name']
            assert sha(path)==log['inputs'][ep['episode']]
            with np.load(path,allow_pickle=False)as b:
                seq=b['seq'];j=np.searchsorted(seq,z['seq'][ix])
                assert np.array_equal(seq[j],z['seq'][ix]) and np.isnan(target[ix]).all()
                val=b['r'].astype('float64')
                # Retain exactly once the actual in-game outcome and costs.
                x=np.r_[0,np.cumsum(val)]
                target[ix]=2612*(x[np.minimum(len(seq),j+36)]-x[j])
    assert np.isfinite(target).all()
    return np.clip(target,-400,400)
def opportunity(z,block,recipe):
    hold=blockmask(z,block);train=~hold
    a=z['act'][:,2];raw=z['features'];g=z['version']*100+z['game'];s=z['seq']
    u,t=z['tok'].T
    # Group directional variants of the same dodge, preserve their angles
    # and relative speed in continuous comparisons. Pool airborne starts,
    # never confuse a ground light with a running light.
    family=np.where(np.isin(u,[456,457,458,459]),456,np.where(np.isin(u,[46,47,48,49]),46,u))
    foe=np.where(np.isin(t,[456,457,458,459]),456,np.where(np.isin(t,[2826,2835]),2826,np.where(np.isin(t,[5228,5230]),5228,t)))
    legal=z['legal']
    risk=(z['stop'] & (z['off']>3)).astype(int)
    keys=np.column_stack((family,foe,legal[:,1],risk))
    opened=np.r_[True,(g[1:]!=g[:-1])|(np.diff(s)>7)|(keys[1:]!=keys[:-1]).any(1)]
    ok=train & legal[:,0] & legal[:,2] & (z['p'][:,0]>1e-8)
    # Direction-conditioned prices are fitted at the first real opening.
    # Avoid treating five correlated waits as five successful choices.
    choose=ok & opened & np.isin(a,[0,1,2])
    feat=raw[:,[2,6,15,7,10,11]]/np.array([.175,1.1,.085,1.3,1.2,1.2])
    later=np.clip(2612.*z['value'].astype(float),-400,400)
    outcome=outcomes(z)
    money=.65*outcome+.35*later
    adjustment=np.zeros(len(t)); evidence=[]
    p=z['p'][:,0];odds=np.log(np.clip(p,1e-8,1-1e-8)/(1-np.clip(p,1e-8,1-1e-8)))
    floor,weight,blend={'sparse':(5,.68,0.),'smooth':(4,.98,.07),'hold':(4,1.32,.14)}[recipe]
    for key in np.unique(keys[choose],axis=0):
        use=ok&(keys==key).all(1);ids=np.flatnonzero(use&choose)
        l=ids[a[ids]==2];r=ids[a[ids]!=2]
        def group(j):
            games,h=np.unique(g[j],return_inverse=True)
            h=h.ravel()
            score=np.bincount(h,weights=money[j])/np.bincount(h)
            return games,score
        gl,ml=group(l);gr,mr=group(r)
        if min(len(gl),len(gr))<floor:continue
        diff=ml.mean()-mr.mean()
        se=np.hypot(ml.std(ddof=1)/np.sqrt(len(gl)),mr.std(ddof=1)/np.sqrt(len(gr)))
        if abs(diff)<max(22.,se*.78):continue
        if diff<0 and ml.mean()>-25:continue
        if diff>0 and (ml.mean()<30 or key[2]):continue
        q=np.flatnonzero(use & (p>.014 if diff<0 else p<.985))
        if not len(q):continue
        def near(j):
            # Leave out the entire query match; cap each other game's
            # total kernel mass, and shrink sparse comparisons toward zero.
            B=np.exp(-.5*((feat[q,None]-feat[None,j])**2).sum(2))
            B*=g[q,None]!=g[None,j]
            for val in np.unique(g[j]):
                k=g[j]==val
                B[:,k]/=np.maximum(1,B[:,k].sum(1,keepdims=True))
            n=B.sum(1)
            return (B@money[j])/(n+1.),n
        al,nl=near(l);ar,nr=near(r)
        reliable=np.clip(np.minimum(nl,nr)/2.6,0,1)**.65
        reliable*=np.clip((abs(diff)-se*.55)/84.,0.,1.)
        adv=np.clip((np.sign(diff)*(al-ar)-10)/104.,0,1)
        realized=np.clip((np.sign(diff)*al-3.)/62.,0,1)
        # A conservative change in odds. Large moves are reserved for
        # overconfident actions repeatedly losing against local alternatives.
        room=np.clip(1.05-np.sign(diff)*odds[q],.15,6.)
        delta=weight*np.sign(diff)*adv*realized*reliable*room
        if diff>0:delta=np.clip(delta,0,.86)
        adjustment[q]=delta*z['temp'][q]
        evidence.append(dict(own=int(key[0]),token=int(key[1]),legal_roll=bool(key[2]),stop=bool(key[3]),n=[len(l),len(r)],games=[len(gl),len(gr)],mean=float(ml.mean()),alt=float(mr.mean()),stderr=float(se),adjusted=int((abs(delta)>.025).sum()),range=[float(delta.min()),float(delta.max())]))
    if blend:
        extra,audit=targets(z,block,False,True)
        adjustment+=np.where(adjustment==0,blend*extra,0)
        evidence+=audit
    assert not adjustment[hold].any()
    return adjustment,evidence

def fit(z,net,block,kind,epochs):
    torch.manual_seed(2247)
    train=~blockmask(z,block)
    delta,audit=opportunity(z,block,kind)
    x=torch.from_numpy(z['features']);y=torch.from_numpy(z['base'])
    assert (net(x).detach().flatten()-y).abs().max()<.001
    for p in net.parameters():p.requires_grad_(True)
    p=torch.from_numpy(z['p'][:,0]).float().clamp(1e-7,1.-1e-7).logit()
    temperature=torch.from_numpy(z['temp']).float()
    active=np.abs(delta)>.055
    focus=torch.from_numpy(np.flatnonzero(train&active))
    neutral=torch.from_numpy(np.flatnonzero(train&~active))
    uncertain=torch.from_numpy(np.flatnonzero(train&~active&z['legal'][:,2]&(abs(p.numpy())<4.)))
    # Preserve the ability to punish and catch a roll by anchoring
    # unchanged outputs on all other kinds of successful attacks.
    converted=torch.from_numpy(np.flatnonzero(train&~active&(z['act'][:,2]==2)&(z['value']>0)))
    goal=torch.from_numpy(delta).float()
    assert len(focus)>0
    audit.append(dict(token=-1,n=len(focus),pivotal=len(uncertain),positive=len(converted),fold=block))
    opt=torch.optim.Adam(net.parameters(),lr=.007)
    def sample(ix,n):return ix[torch.randint(len(ix),(n,))]
    for step in range(epochs):
        if step in (epochs*3//4,epochs*9//10):opt.param_groups[0]['lr']*=.24
        sub=sample(focus,640)
        idx=torch.cat([sample(neutral,1408),sample(uncertain,384),sample(converted,128)])
        q=torch.cat([sub,idx]);k=len(sub)
        d=net(x[q]).flatten()-y[q]
        actual=torch.sigmoid(p[q]+d/temperature[q])
        desired=torch.sigmoid(p[q]+goal[q]/temperature[q])
        prob=(actual-desired).square()
        loss=.36*(d[:k]-goal[sub]).square().mean()+d[k:].square().mean()+36*prob[:k].mean()+120*prob[k:].mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    return opt,audit
if __name__=='__main__':
    import psutil
    block=int(sys.argv[1]);psutil.Process().cpu_affinity([12+block]);torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    z=inputs()
    (T/'development').mkdir(exist_ok=True)
    for kind in sys.argv[2:] or ('sparse','smooth','hold'):
        net=make_net()
        opt,audit=fit(z,net,block,kind,2300)
        print(kind,[(a['own'],a['token'],a['adjusted']) for a in audit if 'range'in a and a['adjusted']],audit[-1],flush=True)
        torch.save(dict(head=net.state_dict(),opt=opt.state_dict(),audit=audit,source=sha(Path(__file__))),T/'development'/f'local_{block}_{kind}.pt')
        save=lambda p,data:p.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf8')
        save(T/'development'/f'local_{block}_{kind}.json',audit)
