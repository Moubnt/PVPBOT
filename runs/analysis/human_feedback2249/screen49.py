"""Episode-stratified comparison. All post-choice slices are diagnostic only."""
import numpy as np,json,hashlib
from collections import defaultdict
from pathlib import Path
T=Path(__file__).resolve().parent
def read(p):return json.loads((T/p).read_bytes())
def sha(p):return hashlib.sha256((T/p).read_bytes()).hexdigest()
def interval(x):
    # Resample within version. Both sides of a duel stay together.
    x=np.array(x).reshape(12,12)
    rng=np.random.default_rng(4420)
    ix=rng.integers(0,12,(4000,12,12))
    rep=x[np.arange(12)[:,None],ix].mean((1,2))
    return dict(mean=float(x.mean()),positive=int((x>0).sum()),by_version=x.mean(1).tolist(),ci=np.quantile(rep,[.025,.975]).tolist(),without_2248=float(x[:-1].mean()),last12=x[-1].tolist())
def eval_choice():
    files={};report={};vote={}
    for stage in ('robust','joint'):
        arr=[read(f'{stage}_{j}.json')for j in (0,1)]
        for j,pack in enumerate(arr):
            files[f'{stage}_{j}.json']=sha(f'{stage}_{j}.json')
            assert pack['pool']==sha('pool.json') and pack['code']==sha(f'{stage}49.py')
        for mode in arr[0]['diagnostic']:
            if not mode.endswith(':3'): continue
            label=mode[:-2]
            rows=sorted([u for p in arr for u in p['rows']if u['mode']==label and u['step']==3 and u['role']=='host'],key=lambda r:(r['version'],r['game']))
            assert len(rows)==len(set((u['version'],u['game'])for u in rows))==144
            A=interval([1000*u['A'] for u in rows]); near=interval([1000*u['near']for u in rows])
            daily=interval([500*(u['near']+u['A'])for u in rows])
            diag={}
            for tag in set.union(*[set(r['diagnostic']['parent'])for r in arr]):
                vals=defaultdict(list)
                for p in arr:
                    d=p['diagnostic']
                    for r,s in zip(d['parent'].get(tag,[]),d[mode].get(tag,[]),strict=True):
                        assert r[:2]+r[5:]==s[:2]+s[5:]
                        k=4 if tag in ('run_can','jump_roll') else 3 if tag in ('chain_reset_rolling_vs_third','chain_last_two_reset','chain_reset_other_rolling_control') else 2
                        vals[tuple(r[5:])].append([100*r[k],100*s[k]])
                x=np.array(sum(vals.values(),[]))
                if not len(x):continue
                delta=x[:,1]-x[:,0]
                gs=np.array([np.mean(z,axis=0) for z in vals.values()])
                diag[tag]=dict(n=len(x),duels=len(gs),old=float(x[:,0].mean()),new=float(x[:,1].mean()),delta=float(delta.mean()),per_game=float((gs[:,1]-gs[:,0]).mean()))
            drift=np.mean([u['drift'] for u in rows])
            report[label]=dict(stage=stage,short=near,gae=A,combined=daily,drift=float(drift),diagnostics=diag)
            print(label,*['%.2f'%x for x in (daily['mean'],daily['by_version'][-1],min(near['mean'],A['mean']),drift*1000)],*['%.2f'%diag[t]['delta']for t in ['hit','caught','roll_catch','damaging_heavy','good_rolling','bad_rolling','jump_attack','rush_roll','windup','good_interrupt','dash_chase','other_chase','other_chase_paid']])
    assert len(report)==22
    (T/'screen.json').write_text(json.dumps(dict(inputs=files,code=sha('screen49.py'),models=report),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
if __name__=='__main__':eval_choice()