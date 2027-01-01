"""Optional spacing-head contrast on the 216 archived full duels. Reserve all latest matches.
No change to masks or execution. No distance threshold in training or inference.
"""
import numpy as np, torch, json, hashlib, os, sys
from pathlib import Path
from collections import defaultdict
from copy import deepcopy
T=Path(__file__).resolve().parent
Y=T.parent/'human_feedback2249'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def save(p,z):p.write_text(json.dumps(z,allow_nan=False,indent=2))
def data():
    d=read(Y/'space.json');short=read(Y/'window.json')
    assert d['data']==sha(Y/'space.npz') and d['code']==sha(Y/'space49.py')
    assert short['src']==sha(Y/'space.json') and short['data']==sha(Y/'window.npy')
    z=dict(np.load(Y/'space.npz'))
    # No trainable embedding changed in V2249. Reuse only observed input features and returns.
    assert all('embedding' not in k for k in read(Y/'trial01/fit.json')['parameters'])
    assert np.isfinite(z['features']).all() and (z['temp']==2).all()
    z['cash']=np.clip(.74*z['value']*2612+.26*np.load(Y/'window.npy'),-425,425)
    z['id']=z['version']*100+z['game']
    z['rolling']=np.isin(z['tok'][:,0],[456,457,458,459])
    z['open']=np.r_[True,(np.diff(z['id'])!=0)|(np.diff(z['seq'])>2)|(np.diff(z['rolling'].astype(int))!=0)]
    z['first']=z['open'] & z['rolling'] & z['legal'][:,2] & ~z['legal'][:,1] & np.isin(z['act'][:,2],[0,2])
    z['take']=z['act'][:,2]==2
    return z
def network():
    f=Y/'trial01/state.pt'
    assert sha(f)==read(Y/'trial01/fit.json')['state']
    state=torch.load(f,weights_only=True,map_location='cpu')['policy']
    net=torch.nn.Sequential(torch.nn.Linear(71,32),torch.nn.Tanh(),torch.nn.Linear(32,1))
    k='spacing_light_readout.net.'
    net.load_state_dict({a[len(k):]:v for a,v in state.items() if a.startswith(k)},strict=True)
    return net
def contrast(z,train,smooth):
    # Compare first choices only. Require support on BOTH sides from other games.
    idx=np.flatnonzero(train&z['first']); f=z['features'][idx][:,[2,6,7,10,11,15]]
    group=z['id'][idx]
    token=z['tok'][idx,1]
    a=z['take'][idx]
    v=z['cash'][idx]
    f=f/np.array([.16,.97,1.25,1.6,1.6,.15])[None,:]/smooth
    diff=((f[:,None]-f[None,:])**2).sum(2)
    kernel=np.exp(-diff*.5)*(.18+.82*(token[:,None]==token[None,:]))
    kernel[group[:,None]==group[None,:]]=0.
    out=[]
    for b in (True,False):
        w=kernel[:,a==b]; kinds=group[a==b]
        # Prevent long single-duel streaks from counting as many independent witnesses.
        _,gi=np.unique(kinds,return_inverse=True)
        mass=np.zeros((len(w),np.max(gi)+1))
        for j,g in enumerate(gi):mass[:,g]+=w[:,j]
        w/=np.maximum(1.,mass[:,gi])
        n=w.sum(1)
        eff=n**2/np.maximum(1.e-8,(w*w).sum(1))
        mean=w@v[a==b]/np.maximum(n,1.e-8)
        out.append((mean,n,eff))
    margin=out[0][0]-out[1][0]
    share=np.minimum(out[0][1],out[1][1])
    eff=np.minimum(out[0][2],out[1][2])
    shrink=(share/(share+2.5))*(eff/(eff+5.))
    target=np.clip(margin/78.,-1.6,1.6)*shrink
    return idx,target
def learn(z,train,scale,smooth,steps=620):
    torch.manual_seed(2250)
    net=network()
    x=torch.from_numpy(z['features'])
    y=net(x).detach().flatten()
    idx,target=contrast(z,train,smooth)
    assert np.isfinite(target).all() and len(idx)>200
    # Preserve existing logits on all other contexts, including rolling when no credible contrast exists.
    delta=torch.from_numpy(target*scale).float()
    other=torch.from_numpy(np.flatnonzero(train & ~z['first']))
    opt=torch.optim.Adam(net.parameters(),lr=.003)
    sel=torch.from_numpy(idx)
    for j in range(steps):
        if j in (int(.7*steps),int(.9*steps)):opt.param_groups[0]['lr']*=.2
        rest=other[torch.randint(len(other),(1450,))]
        take=torch.cat([sel,rest])
        change=net(x[take])[:,0]-y[take]
        err=(change[:len(idx)]-delta).square().mean()
        loss=err+2.5*change[len(idx):].square().mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    with torch.no_grad():shift=(net(x)[:,0]-y).numpy()
    audit=dict(train=len(idx),targets=float(abs(target*scale).mean()),error=float(err.detach()),
               other=float(abs(shift[train&~z['rolling']]).mean()))
    return net,opt,audit,shift
def experiment():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    z=data();allrows=[]
    for fold,ids in enumerate(([1,3,5,8,10,11],[2,4,6,7,9,12])):
        test=(z['version']>=2237)&np.isin(z['game'],ids)
        for name,scale,smooth in [('local',.85,.9),('shared',.85,1.4),('slight',.44,1.4)]:
            net,opt,audit,d=learn(z,~test,scale,smooth)
            take=z['take']
            # Evaluation uses the relative light-vs-wait logit change, with 2.0 temperature.
            # All initial probabilities are from V2248 in this feature cache. Final evaluation
            # for V2249 vs V2250 is separate using both actual policies.
            prob=z['p'][:,0].clip(.00001,.99999)
            diff=(1/(1+np.exp(-d/2)*(1-prob)/prob))-prob
            for u in np.unique(z['id'][test]):
                m=test&(z['id']==u)&z['first']
                if not m.any():continue
                score=((take[m]-prob[m])*d[m]*.5*z['cash'][m]).mean()
                allrows.append(dict(fold=fold,name=name,game=int(u),n=int(m.sum()),gain=float(score),
                                    mean=float(diff[m].mean()),elsewhere=float(abs(diff[test & ~z['rolling'] & (z['id']==u)]).mean())))
            print(fold,name,audit,flush=True)
    for name in ['local','shared','slight']:
        a=[r for r in allrows if r['name']==name]
        print(name,len(a),[np.mean([r['gain'] for r in a if r['fold']==f])for f in (0,1)],np.mean([r['mean']for r in a]),np.mean([r['elsewhere']for r in a]))
    save(T/'spacing_cv.json',dict(source=sha(__file__),dataset=sha(Y/'space.json'),window=sha(Y/'window.json'),rows=allrows))
if __name__=='__main__':experiment()
