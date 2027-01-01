"""Balanced first-opportunity calibrator. Preserve historically successful actions.
No extra action or action constraint, train on the existing spacing layer only.
"""
from precision48 import inputs,sha,make_net,blockmask,opportunity,T,outcomes
import sys, numpy as np, torch
def fit(z,net,block,kind,epochs):
    torch.manual_seed(2247)
    train=~blockmask(z,block)
    delta,audit=opportunity(z,block,'smooth')
    act=z['act'][:,2]
    o=outcomes(z)
    longer=np.clip(2612.*z['value'].astype(float),-400,400)
    achieved=.67*o+.33*longer
    p0=z['p'][:,0]
    # Forecast suitability by comparing outcomes across games. When the
    # chosen attack actually paid off, use that observation to stabilize the
    # local policy. Costs in the same encounter are already in the returns.
    positive=train & (act==2) & (achieved>15)
    support=train & (act==2) & (achieved<-40)
    use=train & (abs(delta)>.04)
    pos,tilt,guide={'protect':(.2,.57,0.),'dual':(.5,.91,.23),'tempo':(.75,1.10,.42)}[kind]
    tmp=np.where(positive,np.maximum(0,delta),delta)*tilt
    # Consolidate evidence for repeated, costly commitments. Only at
    # matched opportunities with a same-sign estimate in other matches.
    excess=np.clip(np.log(p0.clip(1e-8,1-1e-8)/(1.-p0.clip(1e-8,1-1e-8)))+.8,0.,5.)
    pressure=use & support & (tmp<0)
    tmp[pressure]-=guide*np.minimum(abs(delta[pressure])*3,1.)*excess[pressure]*z['temp'][pressure]*np.clip(-achieved[pressure]/270,0,1.)
    tmp[~train]=0
    x=torch.from_numpy(z['features']);y=torch.from_numpy(z['base'])
    assert (net(x).detach().flatten()-y).abs().max()<.001
    for param in net.parameters():param.requires_grad_(True)
    p=torch.from_numpy(p0).float().clamp(1e-7,1.-1e-7).logit()
    temp=torch.from_numpy(z['temp']).float()
    index=lambda a:torch.from_numpy(np.flatnonzero(a))
    focus=index(use & (abs(tmp)>.03))
    neutral=index(train&~use)
    uncertain=index(train&~use&z['legal'][:,2]&(abs(p.numpy())<4.))
    converted=index(positive)
    danger=index(pressure)
    goal=torch.from_numpy(tmp).float()
    assert min(map(len,(focus,neutral,uncertain,converted,danger)))>0
    audit.append(dict(token=-1,n=len(focus),pivotal=len(uncertain),positive=len(converted),costly=len(danger),fold=block))
    opt=torch.optim.Adam(net.parameters(),lr=.007)
    def sample(ix,n):return ix[torch.randint(len(ix),(n,))]
    for step in range(epochs):
        if step in (epochs*3//4,epochs*9//10):opt.param_groups[0]['lr']*=.24
        sub=torch.cat([sample(focus,512),sample(danger,168)])
        idx=torch.cat([sample(neutral,1200),sample(uncertain,256)])
        anchors=sample(converted,256)
        q=torch.cat([sub,idx,anchors]);k=len(sub);l=k+len(idx)
        d=net(x[q]).flatten()-y[q]
        actual=torch.sigmoid(p[q]+d/temp[q])
        desired=torch.sigmoid(p[q]+goal[q]/temp[q])
        prob=(actual-desired).square()
        penalty=torch.relu(torch.sigmoid(p[anchors])-actual[l:]).square()
        loss=.35*(d[:k]-goal[sub]).square().mean()+d[k:l].square().mean()+36*prob[:k].mean()+100*prob[k:l].mean()
        loss=loss+(.3*pos)*d[l:].square().mean()+(145.-90*pos)*penalty.mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    return opt,audit
if __name__=='__main__':
    import psutil
    block=int(sys.argv[1]);psutil.Process().cpu_affinity([12+block]);torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    z=inputs()
    for kind in ('protect','dual','tempo'):
        net=make_net()
        opt,audit=fit(z,net,block,kind,2300)
        print(kind,audit[-1],flush=True)
        torch.save(dict(head=net.state_dict(),opt=opt.state_dict(),audit=audit,source=sha(T/'reserve48.py'),opportunity=sha(T/'precision48.py')),T/'development'/f'local_{block}_{kind}.pt')
