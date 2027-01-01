"""Practice test of the delayed update using the parent via logged damage. Does not persist any weights."""
from train49 import *
from delayed49 import apply
from check31 import joint
@torch.no_grad()
def demo():
    runtime()
    torch.set_num_threads(1)
    net=src.get(BASE)[0].policy
    tok=net.spacing_light_readout.token_indices.detach().cpu().numpy()
    A=[]; keys=[]; index={}
    for e in read(T/'pool.json')['episodes']:
        if 'host' not in e:continue
        d=load_sample(e,'host')
        ix=np.flatnonzero(d['m'][:,22]&d['m'][:,12])
        if not len(ix): continue
        for k in ('x','a','m','j'):d[k]=d[k][ix]
        v=d['version'];j=d['j'];s=d['seq'][j]
        d['tokens']=d['x'][:,tok].astype('int64')
        d['seq_id']=s
        with np.load(T/'day'/f"{v}_{d['game']}.npz") as z:
            assert np.array_equal(z['seq'],d['seq'])
            amt=z['damage'];c=np.r_[0.,np.cumsum(amt[:,0]-amt[:,1],dtype=float)]
        d['follow_net']=c[np.minimum(j+38,len(d['r']))]-c[np.minimum(j+12,len(d['r']))]
        A.append(d)
    for fold in (0,1,2):
        held={1,3,5,8,10,11}if fold==0 else {2,4,6,7,9,12}if fold==1 else set()
        old=deepcopy(net.state_dict());train=[d for d in A if d['game'] not in held]
        test=[d for d in A if not held or d['game'] in held]
        def prob():
            x,m,a=[np.concatenate([d[k]for d in test])for k in ('x','m','a')]
            return np.concatenate([joint(net,torch.from_numpy(x[i:i+128]),m[i:i+128],torch.from_numpy(a[i:i+128])).sum((1,2)).numpy()[:,10]for i in range(0,len(x),128)])
        before=prob()
        report=apply(net,train)
        write(T/f'gate_{fold}.json',report)
        now=prob()
        ids=np.concatenate([d['tokens']for d in test]);ij=(ids[:,0]==5208)&(ids[:,1]==5202)
        print(fold,report,ij.sum(),before[ij].mean(),now[ij].mean(),(now-before)[~ij].std(),flush=True)
        net.load_state_dict(old); del net._guard_mix_prior
if __name__=='__main__':demo()
