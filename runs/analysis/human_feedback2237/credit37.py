"""Separate tactical credit from the movement and sprint conditionals.
No additional rules or synthetic action labels. Test only on withheld episodes.
"""
from train37 import *
from pvpbot2.retreat_roll_exploration import DIRECTIONS
# motion credit coefficient for the host, share of the slower return component,
# auxiliary demo objective, historical share, optimizer span
RECIPES={'branch':(0.,.20,.045,.5,'all'),
         'head':(0.,.20,.045,.5,'head'),
         'context':(.12,.05,.045,.5,'small'),
         'residual':(0.,.30,.045,.5,'residual')}
def conditional(net,x,a,m,mass):
    dist=net.get_distribution(x,action_masks=m)
    # Marginalize tactical choices exactly, including the public roll mixture.
    un=dist.base.distributions
    lm=un[0].log_prob(a[:,0])+un[1].log_prob(a[:,1])
    if dist.alpha.max()>0:
        pmix=sum(dist.target[:,i]*(a[:,0]==di)*(a[:,1]==0) for i,di in enumerate(DIRECTIONS))
        lm=((1-dist.alpha)*lm.exp()+dist.alpha*pmix).clamp_min(1e-35).log()
    full=dist.log_prob(a).double()
    tact=full-lm.double()
    assert torch.isfinite(tact).all() and tact.max()<1.e-4
    return tact,lm.double()
def setup(net,ds):
    with torch.no_grad():
        for d in ds:
            if d['side']!='host':continue
            parts=[conditional(net,x,a,m,None) for ix,x,a,m in chunks(d)]
            d['ct']=np.concatenate([x.numpy()for x,y in parts])
            d['cm']=np.concatenate([y.numpy()for x,y in parts])
            assert np.abs(d['ct']+d['cm']+np.log1p(-d['parent_mass'])-d['ref']).max()<2e-5
def weight_split(ds,recipe):
    motion,long,h,history,span=RECIPES[recipe]
    weights(ds,history)
    host=[d for d in ds if d['side']=='host']
    for d in host:
        # A decision with no extra tactical degree of freedom receives no
        # tactical gradient. A forced conditional also has zero gradient.
        w=d['group_w']*d['free_tactic']
        ratio=np.exp(d['ref']-d['logged_lp']).clip(.8,1.2)
        def term(key):
            z=d[key]
            avg,sd=standardize(host,key)
            z=(z-.70*z.mean()-.30*avg)/sd
            a=z.clip(-3.,3.)*ratio*w
            return a/max(np.abs(a).sum(),1.e-8)
        d['wt']=long*term('A')+(1.-long)*term('local')
        d['wm']=motion*d['weight']
    for v in (2235,2236):
        sub=[d for d in host if d['version']==v]
        total=sum(np.abs(d['wt']).sum()for d in sub)
        for d in sub:
            d['wt']*=.5*(1.-motion)*(1.-h)/total
            d['weight']=d['wt']+d['wm']
    # Matched human labels, retaining no joint tactical target on movement rows.
    assert h==HUMAN_MASS
def trainable(net,recipe):
    span=RECIPES[recipe][-1]
    ans=params(net)
    if span=='all':return ans
    if span=='head':names=('action_net.','tactic_only_residual.','sprint_only_residual.','defense_roll_readout.','distance_local_','spacing_light_readout.')
    elif span=='small':names=('tactic_only_residual.','sprint_only_residual.','defense_roll_readout.','spacing_light_readout.','mlp_extractor.full_tactic_policy.')
    elif span=='residual':names=('tactic_only_residual.','sprint_only_residual.','mlp_extractor.animation_policy.')
    else: raise ValueError(span)
    return {k:v for k,v in ans.items()if k.startswith(names)}
def pack(ds,recipe):
    out=[]
    for role in ROLES:
        keep=[d for d in ds if d['side']==role]
        keys=['a','x','m','parent_mass','ref','weight']
        if role=='host':keys+=['ct','cm','wt','wm']
        d={k:np.concatenate([x[k]for x in keep]) for k in keys}
        if role=='host':
            ok=(d['wt']!=0)|(d['wm']!=0)
            d={k:v[ok]for k,v in d.items()}
        out.append(dict(side=role,**d))
    return out
def split_update(net,ds,recipe,steps,callback=None):
    weight_split(ds,recipe)
    stream=pack(ds,recipe)
    trained=trainable(net,recipe)
    for k,p in net.named_parameters():p.requires_grad_(k in trained)
    rate=RATE if RECIPES[recipe][-1]=='all' else RATE*3
    optim=torch.optim.Adam(trained.values(),lr=rate,eps=1e-5)
    evidence=[]
    for i in range(steps):
        optim.zero_grad(set_to_none=True)
        total=0.
        for d in stream:
            for ix,x,a,m in chunks(d):
                if d['side']=='host':
                    t,mv=conditional(net,x,a,m,None)
                    parts=[]
                    for nm,y in (('t',t),('m',mv)):
                        ratio=(y-torch.from_numpy(d['c'+nm][ix])).exp()
                        w=torch.from_numpy(d['w'+nm][ix])
                        parts.append(torch.minimum(w*ratio,w*ratio.clamp(.9,1.1)))
                    loss=-sum(parts).sum()
                else:
                    delta=score(net,x,a,m,d['parent_mass'][ix],True)-torch.from_numpy(d['ref'][ix])
                    w=torch.from_numpy(d['weight'][ix])
                    loss=-(w*delta).sum()
                assert torch.isfinite(loss)
                loss.backward()
                total+=loss.item()
        grad=torch.nn.utils.clip_grad_norm_(list(trained.values()),max_norm=.5,error_if_nonfinite=True)
        assert grad>0
        optim.step()
        evidence.append(dict(epoch=i+1,loss=total,grad_norm=float(grad)))
        if callback:callback(i+1)
    return trained,optim,evidence
def experiment(block):
    base,meta,ds,_,spec=init()
    setup(base.policy,ds)
    seed=deepcopy(base.policy.state_dict())
    held={1,3,5,8,10,12} if block==0 else {2,4,6,7,9,11}
    test=[d for d in ds if d['version']==2236 and d['game']in held]
    train=[d for d in ds if not(d['version']==2236 and d['game']in held)]
    assert not {(d['version'],d['game'])for d in test}&{(d['version'],d['game'])for d in train}
    out=[]
    for mode in RECIPES:
        base.policy.load_state_dict(seed)
        def after(i):
            rows=validate(base.policy,train,test)
            out.extend(dict(fold=block,mode=mode,step=i,**row) for row in rows)
            print(block,mode,i,np.mean([r['near']for r in rows if r['role']=='host']),flush=True)
            write(T/f'split_progress_{block}.json',out)
        split_update(base.policy,train,mode,3,after)
    write(T/f'split_{block}.json',dict(code=sha(__file__),base=sha(T/'base37.py'),pool=sha(T/'pool.json'),rows=out))
if __name__=='__main__':experiment(int(sys.argv[1]))

