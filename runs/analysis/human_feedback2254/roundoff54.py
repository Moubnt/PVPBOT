"""Verify historical reference values under both CPU thread counts on identical batches."""
from replay54 import *
import fit31
def run():
    runtime()
    oldrun=Y/'trial01/host_pairs.npz'
    now=TRAIN/'host_pairs.npz'
    oldp=np.load(oldrun)
    newp=np.load(now)
    n=len(oldp['seq'])
    x=oldp['ta'][:,1];y=newp['ta'][:n,0]
    error=np.max(abs(x-y),axis=1)
    warn=error>1e-5
    print(n,warn.sum(),error.max(),flush=True)
    keys=list(zip(oldp['group'].tolist(),oldp['game'].tolist()))
    spots=defaultdict(list)
    for i,k in enumerate(keys):spots[k].append(i)
    data=read(Y/'batch.json')
    parent=src.get(BASE)[0].policy
    saved=torch.load(Y/'trial01/state.pt',map_location='cpu',weights_only=True)
    assert all(torch.equal(v,saved['policy'][k]) for k,v in parent.state_dict().items())
    seen=[]
    for item in data['episodes']:
        if 'host' not in item:continue
        k=(item['group'],item['local']);ids=np.array(spots[k])
        if not warn[ids].any():continue
        proof=item['host'];path=reg.batch_folder(k[0])/proof['name']
        assert sha(path)==proof['sha']
        with np.load(path,allow_pickle=False) as z:
            assert np.array_equal(z['seq'][z['j']],oldp['seq'][ids])
            d={f:z[f]for f in ('a','x','m','parent_mass')}
            d['m'][:,24]=False
            assert np.array_equal(d['m'],oldp['m'][ids])
        for pos in range(0,len(ids),fit31.BATCH):
            s=slice(pos,pos+fit31.BATCH);il=ids[s]
            if not warn[il].any():continue
            out={}
            for threads in (3,4,2,1):
                torch.set_num_threads(threads)
                result=vector(parent,{p:v[s] for p,v in d.items()})
                out[threads]=[float(abs(result-x[il]).max()),float(abs(result-y[il]).max())]
            seen.append(dict(game=k,start=pos,off=int(warn[il].sum()),errors=out))
    assert sum(r['off']for r in seen)==int(warn.sum())
    err={i:[max(r['errors'][i][k]for r in seen)for k in [0,1]]for i in [1,2,3,4]}
    print(err,flush=True)
    write(T/'roundoff.json',dict(model_state_equal=True,old_sha=sha(oldrun),new_sha=sha(now),script=sha(__file__),
        max_delta=float(error.max()),affected=int(warn.sum()),n=n,by_threads=err,rows=seen))
if __name__=='__main__':run()
