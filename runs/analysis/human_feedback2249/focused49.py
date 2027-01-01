"""Estimate conservative returns only in supported neighborhoods, re-open when actions become legal.
Weight a decision window once, retain successful alternatives and anchor surrounding states.
"""
from precision49 import inputs,sha,make_net,blockmask,T,outcomes
import sys,numpy as np,torch

def estimate(z,block,paired=False):
    g=z['version']*100+z['game'];s=z['seq'];train=~blockmask(z,block)
    legal=z['legal']; a=z['act'][:,2]; u,v=z['tok'].T;p0=z['p'][:,0]
    ok=train&legal[:,0]&legal[:,2]&(p0>1.e-6)
    def family(x):
        return np.select([np.isin(x,ar) for ar in [[456,457,458,459],[46,47,48,49],[2826,2835],[5228,5230]]],[456,46,2826,5228],x)
    k=np.column_stack((family(u),family(v),legal[:,1],z['stop']&(z['off']>3)))
    opened=ok&np.r_[True,~ok[:-1]|(g[1:]!=g[:-1])|(np.diff(s)>7)|(k[1:]!=k[:-1]).any(1)]
    score=outcomes(z)
    value=.77*score+.23*np.clip(z['value']*2612.,-400,400)
    good=ok&(a==2)&(score>10)
    f=z['features'][:,[2,6,15,7,10,11]]/np.array([.18,.92,.092,1.1,1.25,1.25])
    rem=np.zeros(len(s));audit=[]
    for key in np.unique(k[opened&(a==2)],axis=0):
        ids=np.flatnonzero(opened&(k==key).all(1))
        hits=ids[a[ids]==2];other=ids[np.isin(a[ids],[0,1])]
        if len(np.unique(g[hits]))<7:continue
        q=hits[(p0[hits]>.66)&~good[hits]]
        if paired:
            q=np.r_[q,hits[(p0[hits]>.15)&(p0[hits]<.89)&good[hits]]]
        if len(q)==0:continue
        def avg(j):
            w=np.exp(-.5*((f[q,None]-f[None,j])**2).sum(2))
            w*=g[q,None]!=g[None,j]
            for game in np.unique(g[j]):
                r=g[j]==game
                w[:,r]/=np.maximum(1.,w[:,r].sum(1,keepdims=True))
            n=w.sum(1)
            mu=(w@value[j])/(n+.75)
            sigma=np.sqrt(np.maximum(0,(w@(value[j]**2))/(n+.75)-mu**2))
            return mu,n,sigma/np.sqrt(n+1.)
        mu,n,se=avg(hits);alt,m,se2=avg(other)
        risk=np.clip((-mu-.75*se-34.)/85.,0.,1.)
        credible=np.clip((n-2.5)/8.,0.,1.)
        advantage=np.clip((alt-mu-.5*se2-18.)/92.,0.,1.)
        # Downweight unsupported alternatives even when the logged choice lost.
        support=m/(m+2.)
        penalty=risk*credible*((1.-support)*.51+support*advantage)
        p=p0[q].clip(1.e-6,1.-1.e-6)
        odds=np.log(p/(1.-p)).clip(0.,8.)
        rem[q]=-penalty*z['temp'][q]*(odds+.38)
        if paired:
            # Positive corrections need support for both the attack and the alternatives.
            benefit=np.clip((mu-.75*se-22.)/90.,0.,1.)*credible
            better=np.clip((mu-alt-.5*se2-15.)/92.,0.,1.)*m/(m+4.)
            rem[q]=np.where(good[q],z['temp'][q]*benefit*better*1.3,rem[q])
        if (np.abs(rem[q])>.15).any():
            audit.append(dict(own=int(key[0]),token=int(key[1]),roll=bool(key[2]),stop=bool(key[3]),affected=int((rem[q]<-.15).sum()),n=int(len(hits)),min_delta=float(rem[q].min()),raised=int((rem[q]>.15).sum())))
    assert not rem[~train].any()
    return rem,opened,good,audit

def repeated_window(z,block,score,rem,audit):
    """Cluster contiguous choices and compare actual net outcomes in the training games only.
    No gesture IDs or preferred ranges are hard-coded. Contrast separate duels
    and reduce confidence for unsupported, mixed or tiny groups.
    """
    from collections import defaultdict
    g=z['version']*100+z['game']
    s=z['seq']; train=~blockmask(z,block)
    m=z['legal']; a=z['act'][:,2]; p=z['p'][:,0]
    eligible=train&m[:,0]&m[:,2]&~m[:,1]&(p>1.e-6)
    u,v=z['tok'].T
    key=np.column_stack((u,v,z['stop']&(z['off']>3)))
    start=eligible&np.r_[True,~eligible[:-1]|(g[1:]!=g[:-1])|(np.diff(s)>4)|(key[1:]!=key[:-1]).any(1)|(a[:-1]!=0)]
    windows=defaultdict(list)
    for first in np.flatnonzero(start):
        last=first
        while last+1<len(s) and eligible[last+1] and not start[last+1]:last+=1
        if a[last] not in (0,2):continue
        windows[tuple(key[first])].append((first,last))
    support=np.zeros(len(s),bool)
    for tok,ws in windows.items():
        if len(ws)<14:continue
        f,t=np.asarray(ws).T
        # Net reward horizon begins at first option, regardless of whether the
        # player acted immediately or spent several decisions waiting.
        attack=a[t]==2
        if min(len(set(g[f[attack]])),len(set(g[f[~attack]])))<5:continue
        value=np.clip(score[f],-530.,530.)
        means=[]
        for choose in (attack,~attack):
            vals=defaultdict(list)
            for n,x in zip(g[f[choose]],value[choose]):vals[n].append(x)
            means.append({n:np.mean(x)for n,x in vals.items()})
        idx=[]
        for j in np.where(attack & (value<0))[0]:
            lo,hi=f[j],t[j]
            paid,waited=[np.array([x for n,x in d.items()if n!=g[lo]])for d in means]
            if len(paid)<8 or len(waited)<4:continue
            def se(x):return np.std(x)/np.sqrt(len(x))
            risk=np.clip((-paid.mean()-se(paid)-28.)/108.,0.,1.)
            diff=np.clip((waited.mean()-paid.mean()-se(paid)-se(waited)-15.)/110.,0.,1.)
            certainty=np.clip(((paid<0).mean()-.55)/.30,0.,1.)
            strength=risk*diff*certainty
            if strength<.08:continue
            q=np.arange(lo,hi+1);idx.append(lo)
            rem[q]=np.minimum(rem[q],-strength*2.3*z['temp'][q])
            support[q]=True
        if idx:
            audit.append(dict(cluster=[int(x) for x in tok],windows=len(f),repeated=len(idx),loss=float(value[attack].mean()),wait=float(value[~attack].mean())))
    assert not support[~train].any()
    return support

def fit(z,net,block,kind,epochs):
    torch.manual_seed(2249)
    rem,opening,good,audit=estimate(z,block,kind in ('paired','timed'))
    if kind=='timed':
        more=repeated_window(z,block,outcomes(z),rem,audit)
        opening|=more
    train=~blockmask(z,block)
    p=z['p'][:,0]
    k=z['tok'][:,0]
    own=np.where(np.isin(k,[456,457,458,459]),456,k)
    scale,match,protect={'narrow':(2.3,1.,1.),'firm':(3.8,1.65,1.),'soft':(1.6,.69,1.65),'gentle':(.65,.48,2.0),'steady':(1.08,.62,1.82),'paired':(1.08,.62,1.82),'timed':(1.08,.62,1.82)}[kind]
    focus=train&(np.abs(rem)>.2)
    good=good&~focus
    strong=focus&(rem<-.9)
    near=opening&np.isin(own,np.unique(own[strong]))&~focus&(p>.04)
    anchors=train&~focus&((p>.05)&(p<.95))
    idx=lambda x:torch.from_numpy(np.flatnonzero(x))
    e,r,ne,b,w,u=map(idx,(strong,focus,near,good,train&~focus,anchors))
    assert min(map(len,(e,r,ne,b,w,u)))>0
    x=torch.from_numpy(z['features']);y=torch.from_numpy(z['base'])
    assert (net(x).detach().flatten()-y).abs().max()<.001
    for param in net.parameters():param.requires_grad_(True)
    temp=torch.from_numpy(z['temp']).float()
    want=torch.from_numpy(np.clip(scale*rem,-12.,1.9)).float()
    p=torch.from_numpy(p).float().clamp(1.e-7,1.-1.e-7).logit()
    audit.append(dict(token=-1,fold=block,focus=len(r),positive=len(b),boosted=int((rem>.2).sum()),strong=len(e),similar=len(ne),uncertain=len(u)))
    opt=torch.optim.Adam(net.parameters(),lr=.0065)
    def take(j,m):return j[torch.randint(len(j),(m,))]
    for step in range(epochs):
        if step in (epochs*3//4,epochs*9//10):opt.param_groups[0]['lr']*=.23
        index=torch.cat((take(e,104),take(r,152),take(w,832),take(ne,224),take(u,256),take(b,224)))
        d=net(x[index]).flatten()-y[index]
        loss=(d-want[index]).square()
        prob=(torch.sigmoid(p[index]+d/temp[index])-torch.sigmoid(p[index]+want[index]/temp[index])).square()
        cost=match*(loss[:256].mean()+23*prob[:256].mean())
        cost+=protect*(1.8*loss[256:].mean()+195*prob[256:].mean())
        cost+=1.35*loss[-224:].mean()+180*prob[-224:].mean()
        opt.zero_grad(set_to_none=True);cost.backward();opt.step()
    return opt,audit
if __name__=='__main__':
    import psutil
    block=int(sys.argv[1]);psutil.Process().cpu_affinity([12+block]);torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    z=inputs()
    (T/'development').mkdir(exist_ok=True)
    for kind in sys.argv[2:] or ('narrow','firm','soft'):
        net=make_net()
        opt,audit=fit(z,net,block,kind,2300)
        print(kind,audit[-1],flush=True)
        torch.save(dict(head=net.state_dict(),opt=opt.state_dict(),audit=audit,source=sha(T/'focused49.py'),opportunity=sha(T/'precision49.py')),T/'development'/f'local_{block}_{kind}.pt')
