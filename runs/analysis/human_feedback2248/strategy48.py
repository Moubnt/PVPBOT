"""Separate the actual running-light openings from other retained behavior in each split."""
from pathlib import Path
import json, numpy as np
from collections import defaultdict
T=Path(__file__).resolve().parent
read=lambda path:json.loads((T/path).read_bytes())
sp=dict(np.load(T/'space.npz'))
origin={(int(v),int(n)):int(t) for v,n,t in zip(sp['version'],sp['seq'],sp['tok'][:,1]) if v>=2237}
assert len(origin)==int((sp['version']>=2237).sum())
actual=read('post_probe.json')
assert all(actual['state'][k]==v for k,v in read('predecessors.json')['state'].items())
assert actual['state']['2248']==read('trial01/fit.json')['state']
sel=read('selection.json')['comparison']
rng=np.random.default_rng(2243)
def summarize(data):
    by=defaultdict(list)
    for v,g,x,y in data:by[v,g].append([100*x,100*y])
    games=np.array([np.mean(d,axis=0)for d in by.values()])
    change=games[:,1]-games[:,0]
    rep=rng.choice(change,(4000,len(change))).mean(axis=1)
    allq=np.array([xy for items in by.values() for xy in items])
    return dict(n=len(allq),games=len(by),mean=allq.mean(0).tolist(),per_game=games.mean(0).tolist(),delta_game_interval=np.quantile(rep,[.025,.975]).tolist())
out={}
for stage in ('joint',):
    folds=[read(f'{stage}_{i}.json')['diagnostic']for i in [0,1]]
    for mode in folds[0]:
        if mode=='parent':continue
        groups={}
        for tag in ['hit','caught','roll_catch','run_light','run_good','chosen_roll','running_light','running_heavy','windup','rush_roll','rush_wait','jump_roll','reset_good','jump_attack','bad_rolling','good_rolling','windup','good_interrupt','damaging_heavy','running_light','late_sword','dash_chase','dash_chase_paid','other_chase','other_chase_paid','other_heavy','heavy_chase','chain_hurt','chain_won']:
            subset=defaultdict(list)
            for part in folds:
                for a,b in zip(part['parent'].get(tag,[]),part[mode].get(tag,[]),strict=True):
                    assert a[:2]+a[5:]==b[:2]+b[5:]
                    ver,game=a[5:]
                    token=origin.get((ver,a[0]))
                    rec=(ver,game,a[2],b[2])
                    subset['total'].append(rec)
                    if token is not None:subset['running_light'if token==5206 else 'other'].append(rec)
                    if ver==2247:subset['newest'].append(rec)
            if subset:groups[tag]={k:summarize(v) for k,v in subset.items()}
        out[mode]=groups
z=dict(np.load(T/'trial01/host_pairs.npz'))
t=np.array([origin.get((v,n),-1) for v,n in zip(z['version'],z['seq'])])
full={}
for key,ix in [('visible',t==5206),('other',(t!=-1)&(t!=5206)),('unmapped',t==-1)]:
    if not ix.any():continue
    full[key]=dict(n=int(ix.sum()),avg_tv=float(z['tv'][ix].mean()),tail=int((z['tv'][ix]>.3).sum()),means=z['ta'][ix].mean(0).tolist())
    print(key,full[key]['n'],full[key]['avg_tv'],full[key]['tail'])
model=out[sel+':3']
for k in ['hit','caught','roll_catch','chosen_roll','run_light','run_good']:
    if k not in model: continue
    obj=model[k].get('other',model[k]['total'])
    print(k,obj['n'],np.round(obj['mean'],2),np.round(obj['delta_game_interval'],2))
doc=dict(selected=sel,models=out,refit=full,warning='Post-selection historical development diagnostics only. Interval resamples historical games, not models or independent test games. Offense indicators can overlap. No inferred future HP.')
(T/'strategy_review.json').write_text(json.dumps(doc,indent=2,allow_nan=False),encoding='utf8')

