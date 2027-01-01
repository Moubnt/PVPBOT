"""Offline bindings for the continuation of V2251. Use the verified historical archive."""
from pathlib import Path
import os,sys,json,time,math
T=Path(__file__).resolve().parent
Y=T.parent/'human_feedback2252'
ROOT=T.parents[2]
sys.path[:0]=[str(ROOT),str(Y)]
import inputs52 as archive
import train49 as old
import credit49 as cr
from train49 import (read,write,sha,bind,OLD,H,ROLES,torch,np,params,chunks,score,
    optimizer_state_hashes,standardize,evaluate,attestation,estimate,LOCAL_GAMMA)
from runs.analysis.human_feedback2251 import source51 as src,registry51 as reg
from copy import deepcopy
from collections import Counter,defaultdict
BASE,V,SEED,GAMES=2251,2253,2253,186
TRAIN=T/'trial01'
VERSIONS=tuple(range(2237,2253))
parent_check=reg.verified_model
def runtime():
    old.runtime()
    from offline49 import offline_only
    offline_only()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(int(os.environ.get('THREADS53','3')))
def lineage():
    spec=bind.identity(BASE,True)
    assert spec['branch']=='V2251' and not spec['learning'] and spec['checkpoint_sha256']==reg.EXPECTED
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
            assert d['idx']==d['round_id'] and d['block']==2250
    assert sum(d['side']=='host' for d in ds)==180
    return ds
def assign(d):
    j=d['j']
    d['group_w']=1./np.sqrt(np.searchsorted(j,j+8)-np.searchsorted(j,j-7))
    if d['side']=='human':
        a=d['a']
        cuts=(np.diff(j)!=1)|(a[1:]!=a[:-1]).any(axis=1)|(a[1:,2]!=0)
        ids=np.cumsum(np.r_[0,cuts])
        d['group_w']=1./np.bincount(ids)[ids]
