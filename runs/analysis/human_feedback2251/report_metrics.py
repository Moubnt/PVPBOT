"""Descriptive paired replay. Do not infer match outcomes from the frozen states."""
import json,csv
from collections import defaultdict
from pathlib import Path
import numpy as np
T=Path(__file__).resolve().parent
Y=T.parent/'human_feedback2250'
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
history=read(Y/'comparison.json')['groups']
for name,value in history.items():
    if not value.get('data'):continue
    report(name,[(v,g,n,t,updated/100) for v,g,n,t,old,updated in value['data']])

def table(n):return list(csv.DictReader((T/'review'/(n+'.csv')).open(encoding='utf-8-sig')))
all_attacks=table('attacks')
for name,n,t,lo,hi in [('latest_heavy','跑重',3,0,30),('latest_heavy_far','跑重',3,7,30),('latest_heavy_typical','跑重',3,0,7),('latest_roll_close','滚攻',2,0,3),('latest_roll_mid','滚攻',2,3,30),('latest_light','轻一',2,0,30)]:
    use=[(2250,int(a['game']),int(a['decision']),t,None) for a in all_attacks if a['attack']==n and a['decision'] and lo<=float(a['distance'])<hi]
    report(name,use)
    win=[r for r in use if any(a['decision']==str(r[2]) and int(a['game'])==r[1] and int(a['hp'])>0 for a in all_attacks)]
    if win and any(r[:3] in idx for r in win):report(name+'_dealt',win)
report('latest_tail',[(2250,i,k,2,None) for i,k in [(2,3415),(9,18101),(11,22203)]])
for name,attack in [('latest_defend_light','轻一'),('latest_defend_running_light','跑轻'),('latest_defend_air_heavy','跳重')]:
    use=[(2250,int(a['game']),int(a['eligible'].split()[0]),1,None) for a in table('threats') if a['attack']==attack and a['eligible']]
    if use and any(r[:3] in idx for r in use):report(name,use)
(T/'comparison.json').write_text(json.dumps(dict(groups=allstats,unit='Ground action probability percent, computed per duel and then averaged. Descriptive replay; includes fitted samples.'),ensure_ascii=False,allow_nan=False),encoding='utf8')
