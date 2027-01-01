"""Descriptive paired replay. Do not infer match outcomes from the frozen states."""
import json,csv
from collections import defaultdict
from pathlib import Path
import numpy as np
T=Path(__file__).resolve().parent
Y=T.parent/'human_feedback2249'
def read(path):return json.loads(path.read_text(encoding='utf8'))
z=np.load(T/'trial01/host_pairs.npz',allow_pickle=False)
ta=z['ta'];seq=z['seq'];games=z['game'];vs=z['version'];gr=z['group']
idx={(str(k) if str(k).startswith('cmp')else int(v),int(g),int(n)):i for i,(k,v,g,n) in enumerate(zip(gr,vs,games,seq))}
assert len(idx)==len(ta)
allstats={}
def report(name,rows):
    pool=defaultdict(list)
    data=[]
    for v,g,n,t,p in rows:
        if (v,g,n) not in idx:
            # Physical timelines include observations outside the paired ground cache.
            assert p is None and name!='first_three'
            continue
        i=idx[v,g,n]
        assert (p is None or abs(ta[i,0,t]-p)<.0002),(v,g,n,t,p,ta[i,0,t])
        pair=ta[i,:,t].astype('float64')*100
        pool[v,g].append(pair)
        data.append([v,g,n,t,*pair])
    assert len(pool)
    arr=np.stack([np.mean(x,axis=0) for x in pool.values()])
    means=arr.mean(0)
    allstats[name]=dict(n=len(data),duels=len(pool),per_duel=means.tolist(),change=float(means[1]-means[0]),per_row=np.mean([r[4:] for r in data],0).tolist(),data=data)
    allstats[name]['unmatched']=len(rows)-len(data)
    print(name,len(data),len(pool),means.round(3),round(means[1]-means[0],4),'unmatched',len(rows)-len(data))
for key,part in read(Y/'opener_review.json')['summary'].items():
    report(key+'_roll',[(v,g,n,1,p)for v,g,n,*_,p in part['rows']])
for key,part in read(Y/'tradeoff.json')['events'].items():
    if key.startswith('latest_'):continue
    report(key,[(v,g,n,t,p/100)for v,g,n,t,*_,p in part])
history=read(T/'roll_history.json')
for name,lambda_ in [('close',lambda r:r['d']<3),('mid_apart',lambda r:3<=r['d']<4 and r['away']>0),('mid_other',lambda r:3<=r['d']<4 and r['away']<=0),('far',lambda r:r['d']>=4)]:
    report(name,[(r['version'],r['game'],r['first'],2,None) for r in history if lambda_(r)])
report('first_three',[('cmp2249_block1',1,n,2,None)for n in (1180,1235,1293)])
report('first_heavy',[('cmp2249_block1',1,n,3,None)for n in (644,927)])
for k in ('first_heavy','first_three'):assert not allstats[k]['unmatched']
latest=read(T/'latest.json')['results']
for k,entry in latest.items():
    proxy=np.array([.5*(r['advantage']+r['exchange']) for r in entry['rows']])
    assert [r['game'] for r in entry['rows']]==list(range(1,13))
    assert abs(np.mean(proxy)-entry['summary']['all']['proxy'])<1e-8
    stats=dict(n=len(proxy),positive=int(sum(proxy>0)),exclude_first=float(proxy[1:].mean()),
        exclude_best_two=float(np.sort(proxy)[:-2].mean()),median=float(np.median(proxy)),
        first_half=float(proxy[:6].mean()),second_half=float(proxy[6:].mean()))
    allstats['prefit_'+k]=stats
    print('prefit',k,stats)
ch=list(csv.DictReader((T/'first/roll_choices.csv').open(encoding='utf-8-sig')))
for group,filter_ in [('six',lambda r:True),('six_close',lambda r:float(r['d'])<3),('six_apart',lambda r:3<=float(r['d'])<4 and float(r['d_delta'])>0)]:
    rows=[]
    for r in ch:
        if not filter_(r):continue
        g=int(r['game'])
        rows.append(('cmp2249_block1' if g<4 else 'cmp2249_block4',(g-1)%3+1,int(r['first']),2,None))
    report(group,rows)
(T/'comparison.json').write_text(json.dumps(dict(groups=allstats,unit='percent, action probability in frozen replay, 2249 vs 2250, per duel then macro mean. Training set only.'),ensure_ascii=False,allow_nan=False),encoding='utf8')

