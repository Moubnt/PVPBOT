"""Offline bindings for the continuation of V2250. Use the verified historical archive."""
from pathlib import Path
import os,sys,json,time,math
T=Path(__file__).resolve().parent
Y=T.parent/'human_feedback2250'
ROOT=T.parents[2]
sys.path[:0]=[str(ROOT),str(Y)]
import inputs50 as archive
import train49 as old
import credit49 as cr
from train49 import (read,write,sha,bind,OLD,H,ROLES,torch,np,params,chunks,score,
    optimizer_state_hashes,standardize,evaluate,attestation,estimate,LOCAL_GAMMA)
from runs.analysis.human_feedback2250 import source50 as src,registry50 as reg
from copy import deepcopy
from collections import Counter,defaultdict
BASE,V,SEED,GAMES=2250,2251,2251,168
TRAIN=T/'trial01'
VERSIONS=tuple(range(2237,2251))
parent_check=reg.verified_model
def runtime():
    old.runtime()
    from offline49 import offline_only
    offline_only()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(int(os.environ.get('THREADS51','3')))
def lineage():
    spec=bind.identity(BASE,True)
    assert spec['branch']=='V2250' and not spec['learning'] and spec['checkpoint_sha256']==reg.EXPECTED
    assert spec['components_sha256']==reg.COMPONENT_SHA
    for name in ['turn','guard','jump']:
        assert spec[name+'_sha256' if name!='jump' else 'jump_weights_sha256']==sha(reg.FOLDER/(name+'.json'))
    return spec
def load_history():
    assert sha(Y/'batch.json')==read(Y/'reference.json')['dataset']
    ds=archive.dataset()
    for d in ds:
        # The prior four blocks form a single 12-game trial in chronological order.
        d['fresh']=False
        if d['group'] in reg.BLOCKS:
            assert d['idx']==d['round_id'] and d['block']==2249
    assert sum(d['side']=='host' for d in ds)==156
    return ds
def assign(d):
    j=d['j']
    d['group_w']=1./np.sqrt(np.searchsorted(j,j+8)-np.searchsorted(j,j-7))
    if d['side']=='human':
        a=d['a']
        cuts=(np.diff(j)!=1)|(a[1:]!=a[:-1]).any(axis=1)|(a[1:,2]!=0)
        ids=np.cumsum(np.r_[0,cuts])
        d['group_w']=1./np.bincount(ids)[ids]
def pilot():
    runtime()
    print(lineage()['branch'],flush=True)
    base,meta,_=src.get(BASE)
    assert parent_check(base,meta['manifest'])
    print('model',list(cr.trainable(base.policy,'residual')),flush=True)
    hist=load_history()
    print('history',len(hist),sum(len(d['a'])for d in hist),flush=True)
    # Reuse earlier behavior-policy audits only for unchanged, hashed arrays.
    ref=read(Y/'reference.json')
    print('previous audit',len(ref['rows']),list(ref['rows'][0]),flush=True)
    rows=[]
    for d in hist:
        q=evaluate(base.policy,d)
        rows.append(dict(group=d['group'],game=d['game'],side=d['side'],values=q.tolist()))
    write(T/'archive_ref.json',dict(code=sha(__file__),parent=reg.EXPECTED,batch=sha(Y/'batch.json'),rows=rows))
    print('done',flush=True)
if __name__=='__main__':pilot()
