"""Separate tactical credit from the movement and sprint conditionals.
No additional rules or synthetic action labels. Test only on withheld episodes.
"""
from train49 import *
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
            d['tokens']=d['x'][:,net.spacing_light_readout.token_indices.detach().cpu().numpy()].astype(np.int64)
            parts=[conditional(net,x,a,m,None) for ix,x,a,m in chunks(d)]
            d['ct']=np.concatenate([x.numpy()for x,y in parts])
            d['cm']=np.concatenate([y.numpy()for x,y in parts])
            assert np.abs(d['ct']+d['cm']+np.log1p(-d['parent_mass'])-d['ref']).max()<2e-5
def relative_credit(host):
    # Baseline from DIFFERENT duels in this training split, with the same
    # threat animation, response family and eligibility. One vote per match.
    pop=defaultdict(list)
    for d in host:
        keys=defaultdict(list)
        v=.28*d['fast']+.72*d['local']
        d['relative']=v.copy()
        masks=np.packbits(d['m'][:,12:].astype(bool),axis=1)
        for j in np.flatnonzero(d['free_tactic']):
            u,t=d['tokens'][j]
            own=46 if u in (46,47,48,49) else 456 if u in (456,457,458,459) else u
            keys[own,t,masks[j].tobytes()].append(j)
        for key,idx in keys.items():
            pop[key].append((d,idx,v[idx].mean()))
    for entries in pop.values():
        n=len(entries)-1
        val=sum(row[2] for row in entries)
        for d,idx,x in entries:
            d['relative'][idx]-=(val-x)/(n+3.)
def until_next_commit(d):
    # An evasion followed by an unsafe counter and an attack followed by a
    # late dodge are separate choices. Carry a fraction of the later result
    # but stop the extra term at the next nonempty tactical commitment.
    j=d['j'];active=d['a'][:,2]!=0
    k=j[active]
    end=np.minimum(j+36,len(d['r']))
    if len(k):
        nxt=np.r_[k,len(d['r'])][np.searchsorted(k,j,side='right')]
        end=np.minimum(end,nxt)
    cs=np.r_[0,np.cumsum(d['r'],dtype=np.float64)]
    delta=cs[end]-cs[j]
    # Do not reward 'wait' on a 1-frame snippet with no observed outcome.
    # A commitment's short-term consequence is contrasted with comparable
    # legal opportunities in OTHER games, not with a fictional response.
    d['segment']=np.where(active,.68*delta+.32*d['local'],d['local'])
    return d['segment']
def weight_split(ds,recipe):
    motion,long,h,history,span=RECIPES[recipe]
    # Preserve the original local weights. Downweight repeated exposures 
    # in a single match without privileging any one action, attack or result.
    for d in ds:
        if d['side']!='host': continue
        w=d.setdefault('orig_w',d['group_w'].copy())
        d['group_w']=w
        if recipe in ('spread','context','diverse','follow','anchor','legacy'):
            keys=np.column_stack((d['tokens'], np.packbits(d['m'][:,12:].astype(bool),axis=1)))
            _,idx,cnt=np.unique(keys,axis=0,return_inverse=True,return_counts=True)
            d['group_w']=w/np.maximum(cnt[idx.ravel()]/4.,1.)**.25
    weights(ds,history)
    host=[d for d in ds if d['side']=='host']
    if recipe not in ('old','motion','mild','forward','archive','spread'):relative_credit(host)
    for d in host:
        if recipe in ('interval','cover','diverse','recent','follow','anchor','legacy'): until_next_commit(d)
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
        if recipe not in ('old','motion','mild','forward','archive','spread'):
            d['wt']=.2*term('A')+.25*term('local')+.55*term('relative')
        if recipe in ('interval','cover','diverse','recent','follow','anchor','legacy'):
            share=.35 if recipe=='interval' else .50
            d['wt']=(1-share)*d['wt']+share*term('segment')
        d['wm']=motion*d['weight']
    for v in (2237,2238,2239,2240,2241,2242,2243,2244,2245,2246,2247,2248):
        sub=[d for d in host if d['version']==v]
        total=sum(np.abs(d['wt']).sum()for d in sub)
        for d in sub:
            mass=(.5/3 if v>=2246 else .5/9) if recipe=='recent' else (1/12)
            d['wt']*=mass*(1.-motion)*(1.-h)/total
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
    # Isolate the old attack core while retaining current movement/roll heads,
    # current eligibility, and the same training data as diverse.
    if recipe in ('anchor','legacy'):
        path=T.parent/'human_feedback2241/trial01/state.pt'
        assert sha(path)==read(path.parent/'fit.json')['state']=='5c5de7b96c579842288aa4ff23cf07d51d59d9f9a7a423e4e0ba84a61eefd8a0'
        old=torch.load(path,map_location='cpu',weights_only=True)['policy']
        with torch.no_grad():
            for k,p in trained.items():
                assert old[k].shape==p.shape and torch.isfinite(old[k]).all()
                p.lerp_(old[k],.18 if recipe=='anchor' else 1.)

    for k,p in net.named_parameters():p.requires_grad_(k in trained)
    rate=RATE if RECIPES[recipe][-1]=='all' else RATE*3
    rate*={'mild':.55,'forward':1.5,'tempo':1.2,'cover':1.4,'recent':1.4}.get(recipe,1.)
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
        if recipe=='follow' and i+1==steps:
            from continuation49 import correct
            evidence[-1]['continuation']=correct(net,ds)
            print('continuation', evidence[-1]['continuation'],flush=True)
        if callback:callback(i+1)
    return trained,optim,evidence
