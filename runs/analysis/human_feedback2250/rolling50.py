"""Historical corroboration only. Never referenced by the training objective."""
from pathlib import Path
import numpy as np,json,hashlib
T=Path(__file__).resolve().parent
Y=T.parent/'human_feedback2249/day'
idx=json.loads((Y/'index.json').read_bytes())
rows=[]
for v in range(2237,2249):
 for g in range(1,13):
    path=Y/f'{v}_{g}.npz'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==idx['outputs'][path.name]
    with np.load(path) as z:
        seq,x,clock,act,mask,hp=[z[k]for k in ('seq','state','clock','actions','mask','damage')]
    roll=np.isin(x[:,0],np.arange(27110,27114))
    for i in np.flatnonzero(roll&~np.r_[False,roll[:-1]]):
        j=i+1
        while j<len(x) and roll[j]:j+=1
        allow=np.flatnonzero(((mask[i:j]&5)==5))+i
        if not len(allow):continue
        k=allow[0];chosen=allow[act[allow,2]==2]
        if clock[-1]<clock[k]+1 and not hp[k:].any():continue
        p=clock[k]
        def result(delta):
            return list(map(int,hp[k:clock.searchsorted(p+delta)].sum(0)))
        rows.append(dict(version=v,game=g,first=int(seq[k]),chosen=int(seq[chosen[0]]) if len(chosen) else None,
                    d=x[k,4],away=float(x[k,4]-x[max(0,k-3),4]),enemy=int(x[k,2])if np.isfinite(x[k,2])else None,
                    first_action=int(act[k,2]),hp075=result(.75),hp=result(1),hp125=result(1.25)))
def review(lo,hi,dr):
    select=[e for e in rows if lo<=e['d']<hi and (dr is None or dr==(e['away']>0))]
    for option in (True,False):
        sub=[e for e in select if bool(e['chosen'])==option]
        stats=[round(np.mean([e[c][0]-e[c][1] for e in sub]),1) for c in ('hp075','hp','hp125')] if sub else []
        print(lo,hi,dr,option,len(sub),stats)
for lo,hi in [(0,3),(3,4),(4,10)]:
    for direct in (True,False):review(lo,hi,direct)
(T/'roll_history.json').write_text(json.dumps(rows,indent=2))

