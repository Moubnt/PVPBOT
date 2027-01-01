"""High tactical shifts on the 144-duel model sample. Diagnostics only."""
import numpy as np, json, hashlib
from collections import Counter
from pathlib import Path
T=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256((T/p).read_bytes()).hexdigest()
z=dict(np.load(T/'trial01/host_pairs.npz'))
s=dict(np.load(T/'space.npz'))
ix={(v,n):j for j,(v,n) in enumerate(zip(s['version'],s['seq']))}
p=z['ta']
dv=np.abs(p[:,1]-p[:,0]).sum(1)/2
items=[]
for i in np.flatnonzero(dv>.2):
    v=int(z['version'][i])
    g=int(z['game'][i])
    n=int(z['seq'][i])
    k=ix[(v,n)]
    assert g==s['game'][k]
    items.append(dict(v=v,game=g,n=n,tag=s['tok'][k].tolist(),a=z['a'][i].tolist(),old=p[i,0].tolist(),new=p[i,1].tolist(),change=float(dv[i]),local_discounted_score=float(2612*s['value'][k])))
out=dict(rows=items,max=float(dv.max()),games=len(set((r['v'],r['game'])for r in items)),inputs={p:sha(p)for p in ['large_changes49.py','trial01/host_pairs.npz','space.npz']})
(T/'large_changes.json').write_text(json.dumps(out,allow_nan=False),encoding='utf8')
print(out['games'],Counter((r['a'][2],r['local_discounted_score']>0,r['new'][2]<r['old'][2])for r in items))
