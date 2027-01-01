"""Pair every recorded legal observation; report equal-duel timing/attack changes separately."""
import json, hashlib
import numpy as np
from collections import defaultdict
from pathlib import Path
D=Path(__file__).resolve().parent
def read(f):return json.loads((D/f).read_bytes())
def sha(f):return hashlib.sha256((D/f).read_bytes()).hexdigest()
if __name__=='__main__':
    sel=read('selection.json')['comparison']
    z=np.load(D/'trial01/host_pairs.npz')
    saved=z['ta']
    lookup={(v,s):i for i,(v,s) in enumerate(zip(z['version'],z['seq']))}
    assert len(lookup)==len(saved)
    groups=defaultdict(list)
    streams=['joint_0.json','joint_1.json']
    for i,f in enumerate(streams):
        result=read(f)['diagnostic']
        for key in ('chain_reset_selected_lost','chain_direct_light_after_third','chain_reset_skipped','chain_roll_again_vs_third','both_first','both_window','both_light','both_avoid','rush_light_loss','rush_light_win',
                    'return_rush_close_chose','return_rush_mid_chose','return_regular_close_chose',
                    'good_rolling','bad_rolling','good_interrupt','windup','caught','recovery','hit','roll_catch',
                    'jump_attack','run_can','chosen_roll','damaging_heavy','jump_roll','running_light'):
            for a,b in zip(result['parent'].get(key,[]),result[sel+':3'].get(key,[]),strict=True):
                assert a[:2]+a[5:]==b[:2]+b[5:]
                n,t,_,_,_,v,g=a
                assert (g in (1,3,5,8,10,11))==(i==0)
                q=lookup[v,n]
                assert z['game'][q]==g and z['a'][q,2]==t
                wanted=1 if key in ('jump_roll','run_can') else 0 if key in ('both_window','both_first') else t
                col=4 if wanted==1 else 3 if wanted==0 else 2
                assert abs(a[col]-saved[q,0,wanted])<.0002
                row=[v,g,n,wanted,100*a[col],100*b[col],100*float(saved[q,1,wanted])]
                groups[key].append(row)
                if v==2247:groups['latest_'+key].append(row)
    rng=np.random.default_rng(2248)
    stats={}
    for key,rows in groups.items():
        by=defaultdict(list)
        for v,g,n,t,*p in rows:by[v,g].append(p)
        mean=np.stack([np.mean(x,axis=0) for x in by.values()])
        delta=mean[:,1]-mean[:,0]
        ci=np.quantile(rng.choice(delta,(4000,len(delta))).mean(1),[.025,.975])
        stats[key]=dict(n=len(rows),duels=len(mean),per_duel=mean.mean(0).tolist(),per_decision=np.mean([r[4:] for r in rows],0).tolist(),interval=ci.tolist())
    files=streams+['tradeoff48.py','selection.json','trial01/host_pairs.npz','defense/cross_fire.json']
    out=dict(inputs={f:sha(f) for f in files},stats=stats,events=groups,
        units='percent, baseline / grouped development / full fit. First and window = waiting, run_can and jump_roll = roll, else logged action. Bootstrap resamples games. Descriptive only.')
    (D/'tradeoff.json').write_text(json.dumps(out,allow_nan=False),encoding='utf8')
    for name in ('chain_reset_selected_lost','chain_direct_light_after_third','chain_reset_skipped','chain_roll_again_vs_third','both_first','both_light','rush_light_loss','rush_light_win','roll_catch','caught','hit','recovery','latest_run_can'):
        a=stats[name]
        print(name,a['duels'],a['n'],np.round(a['per_duel'],3),np.round(a['interval'],2))
