"""Compare attribution windows and history balancing, generalization by whole duel.
No second pass over the fold gradients. Both sides assigned to the same fold.
"""
import credit49 as c
from credit49 import *
CAND={'motion':.8,'interval':.8,'diverse':.8,'cover':.8,'recent':.8,'follow':.8,'anchor':.8,'legacy':.8}
def config(mode):
    c.RECIPES[mode]=(.12,.30,.045,CAND[mode],'residual')
def validate_opportunities(net,test,base=False):
    from check31 import joint
    from slices49 import groups as events

    groups=defaultdict(list)
    for d in test:
        if d['side']!='host':continue
        tags=events(d['version'])
        ix=np.flatnonzero(np.isin(d['seq_id'],sum(tags.values(),[]))|(d['a'][:,2]==1))
        if len(ix)==0:continue
        x,m,a=map(lambda k:d[k][ix],('x','m','a'))
        with torch.no_grad():
            probs=joint(net,torch.from_numpy(x),m,torch.from_numpy(a)).sum((1,2)).numpy()
        for j,w in enumerate(ix):
            seq=int(d['seq_id'][w]);t=int(a[j,2])
            for name,keys in tags.items():
                if seq in keys:groups[name].append([seq,t,float(probs[j,t]),float(probs[j,0]),float(probs[j,1]),d['version'],d['game']])
            if t==1:groups['chosen_roll'].append([seq,t,float(probs[j,t]),float(probs[j,0]),float(probs[j,1]),d['version'],d['game']])
    return groups

def experiment2(block):
    base,meta,ds,_,spec=init()
    setup(base.policy,ds)
    seed=deepcopy(base.policy.state_dict())
    held={1,3,5,8,10,11} if block==0 else {2,4,6,7,9,12}
    test=[d for d in ds if d['version'] in (2237,2238,2239,2240,2241,2242,2243,2244,2245,2246,2247,2248) and d['game']in held]
    train=[d for d in ds if not(d['version'] in (2237,2238,2239,2240,2241,2242,2243,2244,2245,2246,2247,2248) and d['game']in held)]
    assert not {(d['version'],d['game'])for d in test}&{(d['version'],d['game'])for d in train}
    out=[]
    diag={'parent':validate_opportunities(base.policy,test)}
    original=c.weight_split
    for mode,hist in CAND.items():
        config(mode)
        base.policy.load_state_dict(seed)
        group=pick(train,hist)
        def balanced(ds,recipe):
            original(ds,recipe)
            if recipe=='no_aux':
                for d in ds:
                    if d['side']=='human':d['weight']*=0.
        c.weight_split=balanced
        def after(i):
            if i!=3:return
            scores=validate(base.policy,group,test)
            dest=T/'development';dest.mkdir(exist_ok=True)
            torch.save({k:v for k,v in base.policy.state_dict().items() if k in c.trainable(base.policy,mode)},dest/f'{block}_{mode}_{i}.pt')
            out.extend(dict(fold=block,mode=mode,step=i,**row)for row in scores)
            diag[f'{mode}:{i}']=validate_opportunities(base.policy,test)
            print(block,mode,i,np.mean([r['near']for r in scores if r['role']=='host']),flush=True)
            write(T/f'robust_progress_{block}.json',dict(rows=out,diagnostic=diag))
        _,_,evidence=split_update(base.policy,group,mode,3,after)
        if mode=='follow':write(T/f'continuation_{block}.json',evidence[-1]['continuation'])
        c.weight_split=original
    write(T/f'robust_{block}.json',dict(code=sha(__file__),base=sha(T/'base49.py'),pool=sha(T/'pool.json'),rows=out,diagnostic=diag))
if __name__=='__main__':experiment2(int(sys.argv[1]))

