"""Within-version duel bootstrap. Auxiliary and actor evidence kept separate."""
from pathlib import Path
import json,hashlib
import numpy as np
t=Path(__file__).resolve().parent
load=lambda p:json.loads((t/p).read_bytes())
sha=lambda p:hashlib.sha256((t/p).read_bytes()).hexdigest()
def study():
    sel=load('selection.json')
    assert sha('cross.json')==sel['cross_sha']
    rows=load('cross.json')['rows']
    pick=sel['comparison']
    out=dict()
    for source in ['host','human']:
        def group(mode):
            return {(q['version'],q['game']):q for q in rows if q['step']==3 and q['role']==source and q['mode']==mode}
        ref=group(pick);idx=sorted(ref)
        assert len(ref)==(144 if source=='host' else sum(q["version"]>=2237 and "human" in q for q in load("pool.json")["episodes"]))
        ver=np.array([v for v,g in idx]);ep=np.array([g for v,g in idx]);n=np.array([ref[m]['n'] for m in idx])
        def value(mode):
            obj=group(mode)
            assert obj.keys()==ref.keys()
            return np.array([500*(obj[k]['A']+obj[k]['near']) for k in idx])
        g=value(pick)
        rng=np.random.default_rng(2249)
        draws=np.hstack([rng.choice(np.flatnonzero(ver==v),size=(10000,sum(ver==v)))for v in np.unique(ver)])
        def stats(v):
            return dict(mean=v.mean(),by_count=np.average(v,weights=n),median=np.median(v),ci=np.quantile(v[draws].mean(1),[.025,.975]).tolist(),
                        by_version={str(i):float(v[ver==i].mean())for i in sorted(set(ver))},
                        latest_weighted=np.average(v[ver==2248],weights=n[ver==2248]),
                        first_half=v[ep<=6].mean(),second_half=v[ep>6].mean(),
                        min_removed=min(v[ver!=i].mean()for i in set(ver)),positive=int(sum(v>0)))
        out[source]=dict(current=stats(g),vs={k:stats(g-value(k))for k in tuple(dict.fromkeys((sel['mode'],'cover','anchor','legacy','soft_guarded','steady_guarded','retain_guarded','gentle_guarded','timed_guarded','paired_guarded','patient_guarded')))})
        print(source,len(g),out[source]['current'])
    out.update(code=sha('paired49.py'),selection=sha('selection.json'),cross=sha('cross.json'),development_only=True)
    (t/'paired_review.json').write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf8')
if __name__=='__main__':study()
