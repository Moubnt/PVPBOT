"""Train the existing 32-unit spacing readout against grouped empirical losses.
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
    assert proof['data']==sha(source) and proof['code']==sha(T/'space37.py') and proof['source']==sha(T/'pool.json')
    z=dict(np.load(source,allow_pickle=False))
    return z
def blockmask(z,block):
    return (z['version']==2236)&np.isin(z['game'],[[1,3,5,8,10,11],[2,4,6,7,9,12],[]][block])
def target(z,train,kind):
    # Group on current opponent animation and availability of the neutral timing prior.
    # No hand-selected moves, frame lists or hard action targets.
    tok=z['tok'][:,1]; pressed=z['stop']&(z['off']>3.)
    cond=(z['act'][:,2]==2)&(z['pre']>.7)&train
    utility=np.clip(z['value'].astype('float64')*2612/160,-1,1)
    out=np.zeros(len(tok)); assign=np.zeros_like(out); audit=[]
    for t,b in sorted(set(zip(tok[cond],pressed[cond]))):
        same=(tok==t)&(pressed==b); ix=cond&same
        n=int(ix.sum()); groups=np.unique(z['version'][ix]*100+z['game'][ix])
        if n<6 or len(groups)<3:continue
        r=utility[ix]; downside=max(0.,-float(r.mean())-.85*float(r.std())/n**.5)
        gap=float(z['pre'][ix].mean())
        # Harder to undo an excessively high log-odds with one small policy step.
        risk=downside*max(gap,1)**.67
        if risk<.72:continue
        strength=min(1.,risk/.90)*(1 if kind!='mild' else .72)
        keys=np.flatnonzero(ix)
        # For untrusted old priors recenter the historical logit towards the
        # empirical outcome; retain more confidence when local outcomes are good.
        weights=np.exp(-np.square((z['features'][keys,2,None]-z['features'][keys,2][None,:])/.16))
        y=(weights@r+2.*r.mean())/(weights.sum(axis=1)+2.)
        outcome=2.8*y
        shift=(z['pre'][keys]-outcome).clip(min=0.,max=29.)
        out[keys]=-strength*shift*z['temp'][keys]
        assign[keys]=1.
        audit.append(dict(token=int(t),prior=bool(b),n=n,episodes=len(groups),return_mean=float(r.mean()),risk=risk,shift=float(out[keys].mean())))
    return out,assign,audit
def make_net():
    p=T.parent/'human_feedback2236/trial01'
    assert sha(p/'state.pt')==read(p/'fit.json')['state']
    src=torch.load(p/'state.pt',weights_only=True,map_location='cpu')['policy']
    m=nn.Sequential(nn.Linear(71,32),nn.Tanh(),nn.Linear(32,1))
    root='spacing_light_readout.net.'
    m.load_state_dict({k[len(root):]:v for k,v in src.items()if k.startswith(root)})
    return m
def diagnostics(z,logits,hold):
    p=z['pre'].astype(float)
    out={};seq=z['seq']
    Y=read(T/'defense/early_stop_summary.json')['2236']
    sets={'run':Y['27032200']['hurt']['seq'],'run_good':Y['27032200']['safe']['seq'],'ordinary':Y['27032000']['safe']['seq'],
          'jump':[r['seq']for r in read(T/'saturation.json') if r['threat']==10202000]}
    def mean(x):return float(x.mean())if len(x)else None
    change=logits/z['temp']
    prob=lambda q: 1/(1+np.exp(-q.clip(-80.,80.)))
    for name,cases in sets.items():
        i=hold&np.isin(seq,cases)
        out[name]=[int(i.sum()),mean(prob(p[i])),mean(prob(p[i]+change[i])),mean(change[i])]
    adj=np.abs(prob(p+change)-prob(p))
    out['drift']=[mean(adj[hold]),float(np.quantile(adj[hold],.95)),float(np.quantile(adj[hold],.99)),int((adj[hold]>.4).sum())]
    return out
def fit(z,net,block,kind,epochs,callback=None):
    torch.manual_seed(2237)
    held=blockmask(z,block); train=~held
    offset,w,audit=target(z,train,kind)
    x=torch.from_numpy(z['features'])
    y=torch.from_numpy(z['base'])
    assert (net(x).detach()[:,0]-y).abs().max()<.001
    for p in net.parameters():p.requires_grad_(True)
    # Preserve old behavior across all competing historical situations.
    opt=torch.optim.Adam(net.parameters(),lr=.015)
    target_tensor=y+torch.from_numpy(offset).float()
    focus=torch.from_numpy(np.flatnonzero(w>0))
    other=torch.from_numpy(np.flatnonzero(train&(w==0)))
    assert not held[focus.numpy()].any()
    weight=.015 if kind=='broad' else .004
    for step in range(1,epochs+1):
        idx=other[torch.randint(len(other),(3072,))]
        ids=torch.cat([focus,idx])
        pred=net(x[ids])[:,0]; err=(pred-target_tensor[ids]).square()
        loss=weight*err[:len(focus)].mean()+err[len(focus):].mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if callback and step in (100,300,600,1200,epochs):
            with torch.no_grad():
                callback(step,diagnostics(z,(net(x)[:,0]-y).numpy(),held if block!=2 else (z['version']==2236)))
    return opt,audit
if __name__=='__main__':
    import psutil
    block=int(sys.argv[1]);psutil.Process().cpu_affinity([12+block*2,13+block*2]);torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    z=inputs()
    for kind in ('base','broad'):
        net=make_net()
        def log(step,row):print(kind,step,row,flush=True)
        opt,audit=fit(z,net,block,kind,1200,log)
        print(audit,flush=True)

