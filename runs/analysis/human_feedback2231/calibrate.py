"""Game-held-out calibration of P(physical opponent follows the roll with a roll attack)."""
from contexts import *
from roll_estimate import features,score
import torch
torch.set_num_threads(1)
def sequence():
    games=read(A/'batch.json')['episodes']+read(T/'batch.json')['episodes']
    groups=defaultdict(list)
    for ep in games:groups[ep['group']].append(ep['episode'])
    rr=[];observations={}
    for name,ids in groups.items():
        run=ROOT/'runs/live'/('human_restart_'+name.split('_')[1]+'_'+name)
        key={}
        for t in rows(run/'transitions.jsonl'):
            if t['event']!='transition':continue
            before=t['before']
            if before['episode_id']in ids:
                key[int(before['sample_id'].split(':')[-1])]=before['episode_id']
        for side in ['host','human']:
            segment=[];last=None;last_code=None
            for row in rows(run/('learner'if side=='host'else'human_partner')/'samples.jsonl'):
                s=row['sequence'];z=features(row)
                if side=='human':
                    observations[(name,side,s)]=z
                    continue
                if s not in key:continue
                code=row['slots'][1].get('animation_internal_id')
                observations[(name,side,s)]=z
                if (s-1 not in key or key[s-1]!=key[s] or z is None or not code or last!=s-1):
                    segment=[]
                last=s
                if z is None or not code:continue
                if code in (27110,27111,27112,27113):
                    if segment and (last_code!=code or z[3]<segment[-1][1][3]-.01):segment=[]
                    segment.append([s,z])
                elif segment:
                    if len(segment)>=2:
                        rr.append(dict(name=name,episode=key[s],seq=s,frames=segment,post=code,target=int(code==27032300)))
                    segment=[]
                last_code=code
    assert len(set(x['episode']for x in rr))==24
    return rr,observations
def fit(rr):
    # Equal mass per roll. Standardization and fitting use only the training fold.
    x=[];y=[];w=[]
    for r in rr:
        for k,z in r['frames']:
            x.append(z);y.append(r['target']);w.append(1/len(r['frames']))
    x=torch.tensor(x,dtype=torch.float64);y=torch.tensor(y,dtype=x.dtype);w=torch.tensor(w,dtype=x.dtype)
    mu=w@x/w.sum();sd=torch.sqrt(w@(x-mu).square()/w.sum()).clamp_min(.1)
    X=torch.cat([torch.ones_like(x[:,:1]),(x-mu)/sd],1)
    b=torch.zeros(X.shape[1],dtype=x.dtype,requires_grad=True)
    opt=torch.optim.LBFGS([b],max_iter=35,line_search_fn='strong_wolfe')
    def step():
        opt.zero_grad()
        loss=torch.nn.functional.binary_cross_entropy_with_logits(X@b,y,weight=w,reduction='sum')+4.*b[1:].square().sum()
        loss.backward()
        return loss
    opt.step(step)
    assert torch.isfinite(b).all()
    return dict(mean=mu.tolist(),sd=sd.tolist(),intercept=b.item()if b.numel()==1 else b.detach()[0].item(),coef=b.detach()[1:].tolist(),prior=float(w@y/w.sum()))
def evaluate(rr,obs,ref):
    record=[];folds={}
    for episode in sorted(set(x['episode']for x in rr)):
        g=fit([x for x in rr if x['episode']!=episode]);folds[episode]=g
        for x in rr:
            if x['episode']!=episode:continue
            probs=[score(g,z) for _,z in x['frames']]
            record.append(dict(episode=episode,end=x['seq'],label=x['target'],probability=float(np.mean(probs)),prior=g['prior'],
              brier=float(np.mean([(p-x['target'])**2 for p in probs])),null_brier=(g['prior']-x['target'])**2))
    m=fit(rr);opps=[]
    for w in ref['windows']:
        gname=w['group'];i=w['local'];side=w['side']
        gm=next(ep['episode']for parent in (A,T)for ep in read(parent/'batch.json')['episodes']if ep['group']==gname and ep['local']==i)
        rx=[r for r in ref['checks']if r['side']==side and r['group']==gname and w['start']<=r['seq']<=w['end']and r['mode']==12]
        pp=lambda fitter:1-math.prod(1-score(fitter,obs[(gname,side,r['seq'])])*r['after'] for r in rx)
        opps.append(dict(**w,fit=pp(m),left_out=pp(folds[gm])))
    q=dict(rolls=len(rr),hits=sum(x['target']for x in rr),mean_brier=float(np.mean([x['brier']for x in record])),prior_brier=float(np.mean([x['null_brier']for x in record])))
    print(q)
    for w in opps:
        if w['side']=='host':print(w['start'],w['following'],*[round(w[x],3)for x in ('p','fit','left_out')])
    save(D/'calibration.json',dict(summary=q,fitted=m,opportunities=opps,leave_one_game_out=record))
if __name__=='__main__':
    rr,obs=sequence()
    ref=read(D/'initial_preflight.json')
    evaluate(rr,obs,ref)
