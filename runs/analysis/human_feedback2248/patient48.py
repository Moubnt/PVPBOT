"""Separate ablation protecting successful decisions among comparable states.
No forced choices, direction, distance threshold or runtime code.
"""
from focused48 import estimate, inputs, sha, make_net, blockmask, T, outcomes, sys, np, torch
def consistency(z,block,score,rem,audit):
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
        if len(ws)<20:continue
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
            if len(paid)<10 or len(waited)<4:continue
            def se(x):return np.std(x)/np.sqrt(len(x))
            risk=np.clip((-paid.mean()-se(paid)-28.)/108.,0.,1.)
            diff=np.clip((waited.mean()-paid.mean()-se(paid)-se(waited)-15.)/110.,0.,1.)
            certainty=np.clip(((paid<0).mean()-.55)/.30,0.,1.)
            # Do not fall back to the cost alone. Require repeated
            # losses in distinct duels and a better observed alternative.
            # A weaker advantage estimate gets less, never opposite, weight.
            raw_advantage=np.clip((waited.mean()-paid.mean())/65.,0.,1.)
            confidence=np.clip(((paid<0).mean()-.69)/.24,0.,1.)
            strength=risk*confidence*(.5*raw_advantage+.5*diff)
            if strength<.08:continue
            q=np.arange(lo,hi+1);idx.append(lo)
            rem[q]=np.minimum(rem[q],-strength*2.75*z['temp'][q])
            support[q]=True
        if idx:
            audit.append(dict(cluster=[int(x) for x in tok],windows=len(f),repeated=len(idx),loss=float(value[attack].mean()),wait=float(value[~attack].mean())))
    assert not support[~train].any()
    return support

def fit(z,net,block,kind,epochs):
    torch.manual_seed(2248)
    rem,opening,good,audit=estimate(z,block,True)
    train=~blockmask(z,block)
    p=z['p'][:,0]
    k=z['tok'][:,0]
    own=np.where(np.isin(k,[456,457,458,459]),456,k)
    assert kind=='patient'
    more=consistency(z,block,outcomes(z),rem,audit)
    opening|=more
    scale,match,protect=1.38,.73,1.80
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
    # For each repeatedly observed **own** animation, protect the existing
    # choices with real positive return separately. Fallback to ordinary positives.
    saved=idx(good&np.isin(own,np.unique(own[strong])))
    assert len(saved)>0
    audit[-1]['protected']=len(saved)
    opt=torch.optim.Adam(net.parameters(),lr=.0065)
    def take(j,m):return j[torch.randint(len(j),(m,))]
    for step in range(epochs):
        if step in (epochs*3//4,epochs*9//10):opt.param_groups[0]['lr']*=.23
        index=torch.cat((take(e,104),take(r,152),take(w,832),take(ne,224),take(u,256),take(b,112),take(saved,112)))
        d=net(x[index]).flatten()-y[index]
        loss=(d-want[index]).square()
        prob=(torch.sigmoid(p[index]+d/temp[index])-torch.sigmoid(p[index]+want[index]/temp[index])).square()
        cost=match*(loss[:256].mean()+23*prob[:256].mean())
        cost+=protect*(1.8*loss[256:].mean()+195*prob[256:].mean())
        cost+=1.35*loss[-224:].mean()+180*prob[-224:].mean()
        # Charge for any erosion of the comparable profitable action. No bonus for increasing it further.
        cost+=6.*torch.relu(-d[-112:]).square().mean()+1100.*prob[-112:].mean()
        opt.zero_grad(set_to_none=True);cost.backward();opt.step()
    return opt,audit
if __name__=='__main__':
    import psutil
    block=int(sys.argv[1]);psutil.Process().cpu_affinity([12+block]);torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    z=inputs()
    (T/'development').mkdir(exist_ok=True)
    for kind in sys.argv[2:] or ('patient',):
        net=make_net()
        opt,audit=fit(z,net,block,kind,2300)
        print(kind,audit[-1],flush=True)
        torch.save(dict(head=net.state_dict(),opt=opt.state_dict(),audit=audit,source=sha(T/'patient48.py'),parent=sha(T/'focused48.py'),opportunity=sha(T/'precision48.py')),T/'development'/f'local_{block}_{kind}.pt')
