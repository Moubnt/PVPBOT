"""Offline calibration of the existing light readout on cross-match returns.
Do not add any gameplay rules. No opponent future state is supplied to the actor.
"""
from precision48 import inputs,sha,make_net,blockmask,opportunity,T,outcomes
import sys,numpy as np,torch
from reserve48 import fit as baseline
def pressure(z,block):
    # One observation per opening per choice. Use the other matches for
    # reliability. Keep a modest separate contribution for repeated loss
    # with few observed alternatives; this is not a counterfactual value.
    train=~blockmask(z,block)
    u,v=z['tok'].T
    def family(x):
        return np.select([np.isin(x,ar) for ar in [[456,457,458,459],[46,47,48,49],[2826,2835],[5228,5230]]],
                         [456,46,2826,5228],x)
    g=z['version']*100+z['game'];s=z['seq']
    k=np.column_stack((family(u),family(v),z['legal'][:,1],z['stop']&(z['off']>3)))
    opened=np.r_[True,(g[1:]!=g[:-1])|(np.diff(s)>7)|(k[1:]!=k[:-1]).any(1)]
    a=z['act'][:,2];p=z['p'][:,0].clip(1.e-7,1.-1.e-7)
    y=.74*outcomes(z)+.26*np.clip(z['value'].astype(float)*2612,-400,400)
    gate=train & z['legal'][:,0] & z['legal'][:,2] & (p>1.e-5)
    lead=gate & opened & np.isin(a,[0,1,2])
    out=np.zeros(len(g))
    detail=[]
    for key in np.unique(k[lead],axis=0):
        same=(k==key).all(1)&gate
        ids=np.flatnonzero(lead&same)
        actual=ids[a[ids]==2];alt=ids[a[ids]!=2]
        def groups(ids):
            games,j=np.unique(g[ids],return_inverse=True)
            j=j.ravel()
            return games,np.bincount(j,weights=y[ids])/np.bincount(j)
        games,vals=groups(actual)
        if len(games)<6:continue
        _,other=groups(alt)
        # Leave-one-game-out estimates. Collapse repeated attempts within
        # each match. Most neutral observations are left at the parent policy.
        for duel in np.unique(g[same]):
            sub=np.flatnonzero(same&(g==duel))
            l=vals[games!=duel]
            if len(l)<5:continue
            # Upper confidence adjusted risk. Negative mean alone not enough.
            risk=-np.mean(l)-.75*np.std(l,ddof=1)/np.sqrt(len(l))-19.
            if risk<8:continue
            tr=alt[g[alt]!=duel]
            if len(tr):
                _,b=groups(tr)
                observed=np.clip((np.mean(b)-np.mean(l)-.45*np.std(b)/np.sqrt(len(b))-6)/88.,0,1)
                support=len(b)/(len(b)+4.)
            else:
                observed=support=0.
            loss=np.clip(risk/100.,0.,1.)*np.clip((len(l)-3)/10.,.1,1)
            # More gradient when the actor was confident about a recurrent
            # costly action. Retain timing, distance, and matchup variation.
            certainty=np.log(p[sub]/(1.-p[sub])).clip(0.,5.8)
            stability=np.mean(l<0)
            penalty=loss*(support*observed+(1-support)*.45*stability)
            out[sub]=-penalty*(certainty+.5)*z['temp'][sub]
        picked=same&(out<-.05)
        if picked.any():
            detail.append(dict(own=int(key[0]),token=int(key[1]),roll=bool(key[2]),stop=bool(key[3]),
                games=[len(vals),len(other)],mean=float(np.mean(vals)),alternative=float(np.mean(other)) if len(other) else None,
                affected=int(picked.sum()),mean_adjustment=float(out[picked].mean())))
    assert not out[~train].any()
    return out,detail
def fit(z,net,block,kind,epochs):
    if kind=='protect':return baseline(z,net,block,kind,epochs)
    torch.manual_seed(2247)
    train=~blockmask(z,block);delta,audit=opportunity(z,block,'smooth')
    risk,stats=pressure(z,block)
    audit+=stats
    act=z['act'][:,2];real=outcomes(z);p0=z['p'][:,0]
    positive=train & (act==2) & (real>15)
    uncertain=train&z['legal'][:,2]&(p0>.03)&(p0<.97)
    # Do not create a forced "wait" label. Bound the correction, and
    # anchor contexts that are effective or unsupported.
    strong,scale,weight,reg,gamma={'pool':(1.3,.48,1.,1.,.45),
        'trust':(2.35,.54,1.65,1.,.4),'conservative':(1.85,.28,1.5,1.6,.15),
        'broad':(3.25,.57,2.25,1.,.45)}[kind]
    rem=np.minimum(0,risk)
    desired_delta=np.minimum(delta*scale,rem*strong)+np.maximum(0,delta*scale)
    desired_delta=np.clip(desired_delta,-10,2)
    # Succeeding in one attack cannot erase adverse expectation on all others.
    desired_delta[positive]=np.maximum(0,desired_delta[positive])
    desired_delta[~train]=0
    group=train& (desired_delta<-.2)
    focus=train & (np.abs(desired_delta)>.05)
    strict=train&(rem<-.1)&(p0>.5)&~positive
    neutral=train&~focus
    idx=lambda x:torch.from_numpy(np.flatnonzero(x))
    f,s,n,u,b=map(idx,(focus,strict,neutral,neutral&uncertain,positive))
    assert min(map(len,(f,s,n,u,b)))>0
    x=torch.from_numpy(z['features']);y=torch.from_numpy(z['base'])
    assert (net(x).detach().flatten()-y).abs().max()<.001
    for param in net.parameters():param.requires_grad_(True)
    temp=torch.from_numpy(z['temp']).float()
    goal=torch.from_numpy(desired_delta).float()
    p=torch.from_numpy(p0).float().clamp(1.e-7,1.-1.e-7).logit()
    audit.append(dict(token=-1,fold=block,n=len(f),positive=len(b),strict=len(s),bank=len(n),uncertain=len(u)))
    opt=torch.optim.Adam(net.parameters(),lr=.0065)
    def take(j,m):return j[torch.randint(len(j),(m,))]
    for step in range(epochs):
        if step in (epochs*3//4,epochs*9//10):opt.param_groups[0]['lr']*=.23
        index=torch.cat((take(s,192),take(f,384),take(n,1152),take(u,320),take(b,320)))
        d=net(x[index]).flatten()-y[index]
        loss=(d-goal[index]).square()
        prob=(torch.sigmoid(p[index]+d/temp[index])-torch.sigmoid(p[index]+goal[index]/temp[index])).square()
        cost=(loss[:192].mean()+32*prob[:192].mean())*weight
        cost+=gamma*(loss[192:576].mean()+36*prob[192:576].mean())
        cost+=reg*(loss[576:-320].mean()+120*prob[576:-320].mean())
        cost+=.6*loss[-320:].mean()+170*prob[-320:].mean()
        opt.zero_grad(set_to_none=True);cost.backward();opt.step()
    return opt,audit
if __name__=='__main__':
    import psutil
    block=int(sys.argv[1]);psutil.Process().cpu_affinity([12+block]);torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    z=inputs()
    (T/'development').mkdir(exist_ok=True)
    for kind in sys.argv[2:] or ('protect','pool','trust','conservative','broad'):
        net=make_net()
        opt,audit=fit(z,net,block,kind,2300)
        print(kind,audit[-1],flush=True)
        torch.save(dict(head=net.state_dict(),opt=opt.state_dict(),audit=audit,source=sha(T/'adaptive48.py'),opportunity=sha(T/'precision48.py')),T/'development'/f'local_{block}_{kind}.pt')
