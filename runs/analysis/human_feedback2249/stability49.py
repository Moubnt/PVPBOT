"""Duel-block variation and first-half checks for development only.
Never select on a fabricated win-rate or a frame-count p-value.
"""
from pathlib import Path
import json, hashlib, sys
from collections import defaultdict
import numpy as np
T=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256((T/p).read_bytes()).hexdigest()
def read(p):return json.loads((T/p).read_bytes())
def summarize(stage):
    files=[f'{stage}_{i}.json' for i in (0,1)]
    packs=[read(k) for k in files]
    if not stage.endswith('_progress'):assert all(p['pool']==sha('pool.json') for p in packs)
    labels=sorted(set.intersection(*[{r['mode'] for r in p['rows']} for p in packs]))
    ctrl='diverse' if stage.startswith('robust') else 'timed_guarded'
    if ctrl not in labels:ctrl=labels[0]
    scores={}
    for mode in labels:
        data=[r for p in packs for r in p['rows']if r['mode']==mode and r['step']==3 and r['role']=='host']
        data.sort(key=lambda r:(r['version'],r['game']))
        assert [(r['version'],r['game'])for r in data]==[(v,n) for v in range(2237,2249)for n in range(1,13)]
        scores[mode]=np.array([[r['A']*1000,r['near']*1000,500*(r['A']+r['near']),r['drift']*1000,r['fold']] for r in data])
    rng=np.random.default_rng(2249)
    ix=rng.integers(0,12,size=(6000,12))
    out={}
    for mode,v in scores.items():
        a,b,q,drift,fold=v.T
        z=q.reshape(12,12)
        versions=z.mean(1)
        paired=(q-scores[ctrl][:,2]).reshape(12,12).mean(1)
        def ci(series):
            return np.quantile(series[ix].mean(1),[.025,.975]).tolist()
        changes={}
        for k in ['rush_roll','run_can','jump_roll','hit','roll_catch','good_rolling','bad_rolling','recovery','caught','good_interrupt','windup','damaging_heavy','rush_light_loss','running_light','reset_good','reset_bad']:
            part=defaultdict(list)
            for d in packs:
                x=d['diagnostic']
                for old,new in zip(x['parent'].get(k,[]),x[mode+':3'].get(k,[]),strict=True):
                    assert old[:2]+old[5:]==new[:2]+new[5:]
                    idx=4 if k in ('run_can','jump_roll') else 2
                    part[tuple(old[5:])].append((new[idx]-old[idx])*100)
            if part:changes[k]=float(np.mean([np.mean(u)for u in part.values()]))
        out[mode]=dict(gae=a.mean(),near=b.mean(),mean=q.mean(),ci_by_version=ci(versions),
                paired_to_reference=paired.mean(),paired_ci=ci(paired),versions=versions.tolist(),
                good_versions=int((versions>0).sum()),worst_drop_one=float((versions.sum()-versions.max())/11),
                first=z[:,:6].mean(),last=z[:,6:].mean(),recent=z[-3:].mean(),latest=z[-1].mean(),
                folds=[q[fold==i].mean()for i in (0,1)],drift=drift.mean(),diagnostic=changes)
    for key in sorted(out,key=lambda k:out[k]['mean'],reverse=True):
        u=out[key]
        print(key,*[round(u[c],3) for c in ('mean','near','first','last','recent','latest','drift')],*[round(u['diagnostic'].get(c,0),2)for c in ('rush_roll','good_rolling','bad_rolling','caught','hit')])
    dest=T/('stability_'+stage+'.json')
    dest.write_text(json.dumps(dict(reference=ctrl,scope='development comparison only; resample sets of 12 games from whole versions',inputs={k:sha(k)for k in files},code=sha(Path(__file__)),results=out),indent=2,allow_nan=False))
if __name__=='__main__':summarize(sys.argv[1])
