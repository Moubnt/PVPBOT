"""Offline bindings for the continuation of V2249. Reuse the verified V2249 snapshots."""
from pathlib import Path
import os,sys,json,time,math
T=Path(__file__).resolve().parent
Y=T.parent/'human_feedback2249'
ROOT=T.parents[2]
sys.path[:0]=[str(ROOT),str(Y)]
import train49 as old
import credit49 as cr
from train49 import (read,write,sha,bind,OLD,H,ROLES,torch,np,params,chunks,score,
    optimizer_state_hashes,standardize,evaluate,attestation,estimate,LOCAL_GAMMA)
from runs.analysis.human_feedback2249 import source49 as src,registry49 as reg
from copy import deepcopy
from collections import Counter,defaultdict
BASE,V,SEED,GAMES=2249,2250,2250,156
TRAIN=T/'trial01'
VERSIONS=tuple(range(2237,2250))
parent_check=reg.verified_model
def runtime():
    old.runtime()
    from offline49 import offline_only
    offline_only()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(int(os.environ.get('THREADS50','3')))
def lineage():
    spec=bind.identity(BASE,True)
    assert spec['branch']=='V2249' and not spec['learning'] and spec['checkpoint_sha256']==reg.EXPECTED
    assert spec['components_sha256']==reg.COMPONENT_SHA
    for name in ['turn','guard','jump']:
        assert spec[name+'_sha256' if name!='jump' else 'jump_weights_sha256']==sha(reg.FOLDER/(name+'.json'))
    return spec
def load_history():
    # The V2249 parent is trained on this archive. Held-out scores only measure changes relative to it.
    ds=old.add_returns(old.dataset('batch.json'))
    for d in ds:
        d.update(fresh=False,block=d['version'],local=d['local'],idx=d['game'])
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
    print('previous audit',len(ref['result']),list(ref['result'][0]),flush=True)
    rows=[]
    for d in hist:
        q=evaluate(base.policy,d)
        rows.append(dict(group=d['group'],game=d['game'],side=d['side'],values=q.tolist()))
    write(T/'archive_ref.json',dict(code=sha(__file__),parent=reg.EXPECTED,batch=sha(Y/'batch.json'),rows=rows))
    print('done',flush=True)
if __name__=='__main__':pilot()
