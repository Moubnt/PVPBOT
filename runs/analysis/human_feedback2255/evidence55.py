"""Duel and version resampling of offline development scores. No game outcomes inferred."""
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import numpy as np
T=Path(__file__).resolve().parent
def read(path):return json.loads(path.read_bytes())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def key(row):return row['group'],row['groupid']
def summarize(vals, blocks, seed):
    # Use sessions of the same historical version together. In the recent
    # strata retain the number of games at each starting policy.
    g=np.random.default_rng(seed)
    est=np.zeros(10000,dtype=float)
    weight=np.zeros_like(est)
    for part in blocks:
        count=np.array([len(grp) for grp in part])
        total=np.array([sum(vals[k] for k in grp) for grp in part])
        ix=g.integers(0,len(total),size=(len(est),len(total)))
        est+=total[ix].sum(1)
        weight+=count[ix].sum(1)
    dist=est/weight
    x=np.array([vals[k] for part in blocks for grp in part for k in grp])
    return dict(n=len(x),clusters=sum(map(len,blocks)),mean=float(x.mean()),
                positive=int((x>0).sum()),min=float(x.min()),max=float(x.max()),
                q025=float(np.quantile(dist,.025)),q975=float(np.quantile(dist,.975)))
def run():
    cross=read(T/'cross.json')
    arch=read(T/'batch.json')
    expected={(x['group'],x['local'],role):x['episode'] for x in arch['episodes'] for role in ('host','human') if role in x}
    assert len(expected)==469 and len(set(expected.values()))==275
    assert cross['dataset']==sha(T/'batch.json') and cross['offset']==sha(T/'offset.json')
    offsets={(r['group'],r['local']):r for r in read(T/'offset.json')['rows']}
    selected=cross['mode']
    methods=list(cross['table'])
    use={}
    assignment={}
    for method in methods:
        rows=[x for x in cross['rows']if x['mode']==method]
        assert len(rows)==len(expected)==len({(*key(x),x['role']) for x in rows})
        rec={}
        for x in rows:
            episode=expected[(*key(x),x['role'])]
            fold=x['fold']
            assert assignment.setdefault(episode,fold)==fold
            if x['role']!='host':continue
            score=x['score']
            if method.endswith('53') and x['version']<2254:score-=offsets[key(x)]['score']
            rec[key(x)]=score
        use[method]=rec
        assert len(rec)==204 and abs(np.mean(list(rec.values()))-cross['table'][method]['host'])<1.e-10
    assert len(assignment)==275
    hist=defaultdict(list)
    recent=defaultdict(list)
    for x in arch['episodes']:
        if 'host' not in x:continue
        k=x['group'],x['local']
        if x['version']<=2252:hist[x['version']].append(k)
        else:recent[x['version']].append([k])
    strata={'history':[list(hist.values())],'latest':list(recent.values()),'v2253':[recent[2253]],'v2254':[recent[2254]]}
    candidates={m:dict(use[m]) for m in methods}
    for m in methods:
        if m==selected:continue
        candidates[selected+'_minus_'+m]={k:use[selected][k]-use[m][k] for k in use[selected]}
    results={}
    for name,vals in candidates.items():
        results[name]={grp:summarize(vals,data,2255+i) for i,(grp,data) in enumerate(strata.items())}
    result=dict(
        score_meaning='Mean signed near return and standardized advantage contrast, per recorded host episode. Scores are arbitrary units of association with recorded decisions, not damage, win rates or unbiased policy values.',
        limitations='The recipes were selected on these same folds. Resampled ranges describe variation across these recorded games conditional on fitted policies. They do not include random seed, prior training, selection, player adaptation or the effects of changing decisions on subsequent states.',
        sampling='10000 draws. Sample older policy versions as clusters. For the last 18 duels resample games separately at each policy version.',
        source_sha=sha(T/'cross.json'),actor_start=cross['start'],recipe=selected,
        distinct_episodes=len(assignment),complete_host=len(use[selected]),partitions_verified=True,
        history_n=sum(map(len,hist.values())),recent_n=sum(map(len,recent.values())),
        results=results,code=sha(Path(__file__)))
    for k,v in results[selected].items():print(k,v)
    dest=T/'resampling.json'
    if dest.exists():assert result==read(dest)
    else:dest.write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':run()
