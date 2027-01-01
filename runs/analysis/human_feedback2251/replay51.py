"""Evaluate the preselected direction on the twelve latest duels before the full refit.
Reuse exact, calibrated policy distributions. The V2250 set is not a final test.
"""
from train51 import *
from check49 import with_fixed_jump

import csv

@torch.no_grad()
def vector(net,d):
    out=[]
    for ix,x,a,m in chunks(d):
        p=with_fixed_jump(joint(net,x,m,a),d['parent_mass'][ix])
        out.append(p.sum((1,2)).numpy())
    return np.concatenate(out)
def stats(ds,pre,post):
    rows=[]
    for d,p,q in zip(ds,pre,post):
        t=d['a'][:,2]
        valid=d['free_tactic']
        used=np.arange(len(p))
        score=np.clip((q[used,t]-p[used,t])/np.maximum(p[used,t],1.e-10),-.2,.2)
        a=d['A'];b=d['near']
        def metric(z):return float(np.mean((((z-z.mean())/max(.001,z.std())).clip(-3,3)*score)[valid])*1000)
        roll=d['m'][:,13]&valid;g=d['idx']
        rows.append(dict(game=g,version=d['version'],advantage=metric(a),exchange=metric(b),
            light_change=float((q-p)[:,2][d['m'][:,14]&valid].mean()),roll_change=float((q-p)[:,1][roll].mean()),
            tv=float(.5*np.abs(q-p).sum(1).mean())))
    out={}
    for typ,sub in [('all',rows),('early',rows[:6]),('late',rows[6:])]:
        out[typ]={k:float(np.mean([r[k]for r in sub]))for k in ('advantage','exchange','light_change','roll_change','tv')}
        values=np.array([.5*(r['advantage']+r['exchange'])for r in sub])
        out[typ].update(proxy=float(values.mean()),median=float(np.median(values)),positive=int((values>0).sum()),without_two_best=float(np.sort(values)[:-2].mean()))
    return dict(rows=rows,summary=out)
def experiment():
    runtime()
    obj,meta,_=src.get(BASE);net=obj.policy
    ds=[d for d in newdata()if d['side']=='host']
    assert len(ds)==12 and [d['idx'] for d in ds]==list(range(1,13))
    seed=deepcopy(net.state_dict())
    print('checking prefit',flush=True)
    before=[vector(net,d)for d in ds]
    deadline=time.monotonic()+900
    while not (T/'cross.ready').is_file():
        assert time.monotonic()<deadline
        time.sleep(1)
    assert (T/'cross.ready').read_text()==sha(T/'cross.json')
    cross=read(T/'cross.json')
    assert cross['dataset']==sha(T/'batch.json') and cross['code']==sha(T/'train51.py')
    name=cross['mode']
    paths=[T/f'cv{fold}_{name}.pt' for fold in (0,1)]
    assert cross['candidate_weights']==[sha(f) for f in paths]
    candidates=[torch.load(f,map_location='cpu',weights_only=True)for f in paths]
    center={k:(candidates[0][k]+candidates[1][k])*.5 for k in candidates[0]}
    ev={}
    for label,weights in [('core',center),('fold0',candidates[0]),('fold1',candidates[1])]:
        net.load_state_dict({**seed,**weights})
        after=[vector(net,d)for d in ds]
        ev[label]=stats(ds,before,after)
        print(label,ev[label]['summary'],flush=True)
    write(T/'latest.json',dict(source=sha(__file__),cross_sha=sha(T/'cross.json'),results=ev,
        models=cross['candidate_weights'],dataset=sha(N/'pool.json')))
if __name__=='__main__':experiment()
