"""Summarize all alternatives, keeping repeated decisions together in each duel."""
from pathlib import Path
from statistics import mean
import json,hashlib
T=Path(__file__).resolve().parent
read=lambda name:json.loads((T/name).read_bytes())
sha=lambda name:hashlib.sha256((T/name).read_bytes()).hexdigest()
sel=read('selection.json')
assert sha('cross.json')==sel['cross_sha']
c=read('cross.json')
out={}
for stage in ('robust','joint'):
    aa=[read(f'{stage}_{i}.json')['diagnostic'] for i in range(2)]
    for summary in c['summary']:
        if summary['stage']!=stage or summary['side']!='host' or summary['step']!=3:continue
        k=summary['mode']
        arr=[r for r in c['rows'] if r['mode']==k and r['step']==3 and r['role']=='host' and r['stage']==stage]
        assert len(arr)==len({(x['version'],x['game']) for x in arr})==144
        def aggregate(rows):
            return dict(n=len(rows),positive=sum(r['near']>0 for r in rows),**{metric:mean(x[metric]for x in rows)for metric in ['near','A','drift']})
        groups={str(v):aggregate([r for r in arr if r['version']==v]) for v in range(2237,2249)}
        groups.update({key:aggregate([r for r in arr if test(r)])for key,test in [
            ('front',lambda r:r['game']<=6),('back',lambda r:r['game']>6),('old',lambda r:r['version']<2248),('a',lambda r:r['fold']==0),('b',lambda r:r['fold']==1)]})
        stats={}
        for name in set.union(*(set(r['parent'])for r in aa)):
            i=4 if name in ('run_can','jump_roll')else 2
            rows=[]
            for d in aa:
                for f,g in zip(d['parent'].get(name,[]),d[k+':3'].get(name,[]),strict=True):
                    assert f[:2]+f[5:]==g[:2]+g[5:]
                    rows.append((f[i],g[i],f[5],f[6]))
            def metric(rows):
                first=100*mean(x[0]for x in rows); after=100*mean(x[1]for x in rows)
                pairs=set(x[2:]for x in rows)
                return dict(n=len(rows),games=len(pairs),before=first,after=after,delta=after-first,game_mean_delta=100*mean(mean(x[1]-x[0]for x in rows if x[2:]==pair)for pair in pairs))
            if rows:
                latest=[x for x in rows if x[2]==2248]
                stats[name]=dict(all=metric(rows),latest=metric(latest) if latest else None)
        out[k]=dict(host=summary,human=next(s for s in c['summary']if s['stage']==stage and s['side']=='human' and s['mode']==k and s['step']==3),groups=groups,diagnostic=stats)
assert len(out)==22
report=dict(selected=sel['comparison'],source=sha('cross.json'),script=sha('comparisons49.py'),models=out,
    scope='OOF development diagnostics. Repeated decisions averaged within games for game_mean_delta. Roll columns for run_can and jump_roll, recorded tactic elsewhere. No match simulations.')
(T/'comparison.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf8')
print(len(out),sel['comparison'],out[sel['comparison']]['host'])
