"""Read-only policy comparison on frozen decision contexts. Never reports new gameplay."""
from pathlib import Path
from collections import defaultdict
import hashlib
import json
import time
import numpy as np
T=Path(__file__).resolve().parent
Y=T.parent/'human_feedback2254'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run():
    files = [T/'cross.json',T/'latest.json',T/'cases.json',T/'reference_views.json',T/'trial01/fit.json',
             T/'trial01/drift.json',T/'trial01/host_pairs.npz',Y/'trial01/host_pairs.npz']
    cross, latest, cases, prior, fit, drift=map(read,files[:6])
    assert fit['actor_start']==cross['start'] and fit['setting']==cross['mode']
    assert drift['fit']==sha(files[4]) and fit['latest']==sha(files[1])
    assert prior['cases']==latest['cases']==sha(files[2])
    assert all(sha(T.parent/path)==value for path,value in cases['digests'].items())
    method=cross['mode']
    probe=latest['results'][method]['specific']
    with np.load(files[6],allow_pickle=False) as z:
        seq,version,group,game,ta,tv,a,m=(z[k] for k in ('seq','version','group','game','ta','tv','a','m'))
    assert np.max(np.abs(ta.sum(2)-1.))<1.e-5
    assert np.all(ta[:,0,12]==ta[:,1,12])
    assert np.array_equal(ta[:,0]>0,ta[:,1]>0)
    with np.load(files[7],allow_pickle=False) as z:
        n=len(z['seq'])
        for k,v in [('seq',seq),('version',version),('group',group),('game',game),('a',a),('m',m)]:
            assert np.array_equal(z[k],v[:n]),k
        diff=np.abs(z['ta'][:,1,:]-ta[:n,0,:])
        prior_drift=dict(n=n,max=float(diff.max()),mean=float(diff.mean()))
        assert prior_drift['max']<1.e-5
    take=np.flatnonzero(version>=2253)
    key={(str(group[i]),int(game[i]),int(seq[i])):int(i) for i in take}
    assert len(key)==len(take)
    assert len({x[:2] for x in key})==18
    summaries={}
    for name,rows in cases['sets'].items():
        out={}
        for label,v in [('all',None),('2253',2253),('2254',2254)]:
            ix=[key[tuple(x)] for x in rows if tuple(x) in key and (v is None or version[key[tuple(x)]]==v)]
            if not ix:continue
            old=prior['detail'][name][label]
            dev=probe[name][label]
            assert old['n']==dev['n']==len(ix)
            values={
                'attack':ta[ix,:,2:4].sum(2),
                'roll':ta[ix,:,1],
                'chosen':ta[ix,:,a[ix,2]],
            }
            det={}
            for k,measures in values.items():
                pre,post=map(float,measures.mean(0))
                assert abs(pre-dev[k][0])<1.e-5 and abs(pre-old[k][0])<1.e-5
                det[k]=dict(v2253=old[k][1],v2254=pre,v2255_post=post,v2255_oof=dev[k][1])
            det['n']=len(ix)
            det['unique_games']=len({(str(group[i]),int(game[i])) for i in ix})
            out[label]=det
        summaries[name]=out
    summary={
       'schema':1,'method':method,'actor_start':fit['actor_start'],'source_games':18,'unique_recent_rows':len(key),
       'interpretation':'All comparisons use the same recorded host states. Post is a replay after fitting. OOF is a two-fold development replay using the chosen recipe, not an independent test. The older games may already be present in the starting models. Means are probabilities on matched decision rows, not new combat outcomes or counterfactual damage.',
       'diagnostic_scope':'Running and rolling choices occur while the threat is visible. Air attack choices use the interval between jump and visible airborne heavy. Roll first is the first recorded legal opportunity. Punished and benefit use aligned host decision rows. Chosen means original recorded tactic, not its specific animation.',
       'repeatability':prior_drift,
       'files':{f.relative_to(T.parent).as_posix():sha(f)for f in files+[Path(__file__).resolve()]},
       'total_rows':len(seq),'support_fixed':True,'jump_mass_fixed':True,
       'by_case':summaries,
    }
    print('same-state comparison',prior_drift,len(key),flush=True)
    for cond in summaries:
        if 'all' not in summaries[cond]:continue
        d=summaries[cond]['all']
        k='roll' if 'roll_first' in cond or 'roll_good' in cond else 'chosen' if cond.startswith(('punished','roll_contact','benefit','landed')) else 'attack'
        print(cond,d['n'],d['unique_games'],k,' '.join(f'{100*x:.3f}' for x in d[k].values()))
    dest=T/'comparison.json'
    if dest.exists():assert read(dest)==summary
    else:dest.write_text(json.dumps(summary,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':
    assert __debug__
    stop=time.monotonic()+2700
    while not (T/'trial01/drift.json').is_file():
        if any((T/f'{stage}.err').is_file() and 'Traceback' in (T/f'{stage}.err').read_text(encoding='utf8',errors='ignore')for stage in ['pipeline','fit','check']):raise RuntimeError('training pipeline stopped')
        assert time.monotonic()<stop
        time.sleep(2)
    run()
