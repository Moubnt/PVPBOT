"""Native rewards realized over the next 15 decisions on actually eligible rows.
Each contiguous threat is weighted as a single encounter in calibration."""
from pathlib import Path
import numpy as np,json,hashlib
T=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def build():
    src=read(T/'space.json')
    assert sha(T/'space.npz')==src['data']
    z=dict(np.load(T/'space.npz',allow_pickle=False))
    money=np.full(len(z['seq']),np.nan)
    for tag,origin in read(T/'pool.json')['sources'].items():
        c=T.parent/origin['batch']
        assert sha(c)==origin['batch_sha']
        for ep in read(c)['episodes']:
            if tag!=ep['group']:continue
            p=c.parent/'batches'/ep['host']['name']
            assert sha(p)==src['inputs'][ep['episode']]
            g=(z['game']==ep['local'])&(z['version']==ep['version'])
            with np.load(p,allow_pickle=False)as b:
                seq=b['seq']
                j=np.searchsorted(seq,z['seq'][g])
                assert np.array_equal(seq[j],z['seq'][g]) and np.isnan(money[g]).all()
                prefix=np.r_[0.,np.cumsum(b['r'],dtype=np.float64)]
                money[g]=(prefix[np.minimum(j+15,len(seq))]-prefix[j])*2612.
    assert np.isfinite(money).all()
    np.save(T/'window.npy',money)
    (T/'window.json').write_text(json.dumps(dict(src=sha(T/'space.json'),program=sha(Path(__file__)),data=sha(T/'window.npy'))))
    for t in np.unique(z['tok'][:,1][z['legal'][:,1]]):
        avail=(z['tok'][:,1]==t)&z['legal'][:,1]
        a=z['act'][:,2]==1
        if min((avail&a).sum(),(avail&~a).sum())<3:continue
        print(t,[(int(k.sum()),round(money[k].mean(),1),round(np.clip(money[k],-260,260).mean(),1))for k in (avail&a,avail&~a)])
if __name__=='__main__':build()
