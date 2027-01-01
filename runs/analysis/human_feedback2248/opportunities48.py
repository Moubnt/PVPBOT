"""Replay diagnostic only. Exact last legal choices, no future consequence used to compute logits."""
from pathlib import Path
import hashlib, json,numpy as np
from collections import defaultdict
T=Path(__file__).resolve().parent
read=lambda f:json.loads((T/f).read_bytes())
digest=lambda f:hashlib.sha256((T/f).read_bytes()).hexdigest()
def run():
    z=dict(np.load(T/'trial01/host_pairs.npz'))
    lookup={(int(v),int(s)):i for i,(v,s)in enumerate(zip(z['version'],z['seq']))}
    assert len(lookup)==len(z['seq'])
    targets=defaultdict(set)
    def add(k,v,s,t):
        if s is None:return
        r=(v,s,t)
        targets[k].add(r)
        if v==2247:targets['latest_'+k].add(r)
    for n in read('defense/branches_by_threat.json'):
        v=n['version'];t=n['first_seen'];h=n['received']
        if t==27032000 and n['commit'] and n['commit']<n['start'] and n['action'][2]==2:
            add('pre_light_hurt' if h else 'pre_light_safe',v,n['commit'],2)
            if h and not n['eligible']:add('pre_light_lock',v,n['commit'],2)
        if n['eligible']:
            key={27032000:'normal',27032200:'run_light',27032210:'run_heavy',27032300:'rolling'}.get(t)
            if key:
                add('last_'+key+'_roll',v,n['eligible'][-1],1)
                if h:add('last_'+key+'_lost',v,n['eligible'][-1],1)
    rows=read('defense/roll_recovery.json')['rows']
    for r in rows:
        v=r['version']
        if r['cue'] not in (27032200,27032210):continue
        for start in [True,False]:
            if not start and not r['choice']: continue
            point=r['first']if start else r['detail']
            tag=('first_'if start else 'at_choice_')+('close' if point['d']<2.5 else 'mid' if point['d']<3.5 else 'far')
            add(tag,v,point['s'],2)
            add(tag+('_lost' if r['net']<0 else '_paid' if r['net']>0 else '_even'),v,point['s'],2)
    summary={}
    for name,keys in targets.items():
        by_game=defaultdict(list)
        missing=[]
        for v,s,t in sorted(keys):
            j=lookup.get((v,s))
            if j is None:missing.append((v,s));continue
            assert z['m'][j,12+t]
            by_game[v,int(z['game'][j])].append(z['ta'][j,:,t]*100.)
        if not by_game:continue
        a=np.array([np.mean(r,0) for r in by_game.values()])
        x=np.array([p for r in by_game.values() for p in r])
        summary[name]=dict(n=len(x),games=len(a),per_decision=x.mean(0).tolist(),per_game=a.mean(0).tolist(),missing=missing)
    data={'version':[2247,2248],'summary':summary,'rows':{k:sorted(v)for k,v in targets.items()},'digests':{k:digest(k)for k in ('trial01/host_pairs.npz','defense/branches_by_threat.json','defense/roll_recovery.json','opportunities48.py')}}
    (T/'opportunities.json').write_text(json.dumps(data,indent=2,allow_nan=False))
    for k in ('pre_light_lock','latest_pre_light_lock','first_close','first_mid','at_choice_close','at_choice_mid','latest_last_run_light_roll','latest_last_run_heavy_roll'):
        if k in summary: print(k,summary[k]['n'],np.round(summary[k]['per_decision'],2))
if __name__=='__main__':run()
