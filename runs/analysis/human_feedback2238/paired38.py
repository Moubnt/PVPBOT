from robust38 import *
def experiment(block):
    base,meta,ds,_,spec=init()
    net=base.policy
    setup(net,ds)
    seed=deepcopy(net.state_dict())
    held={1,3,5,8,10,11} if block==0 else {2,4,6,7,9,12}
    test=[d for d in ds if d['version']==2237 and d['game']in held]
    train=[d for d in ds if not(d['version']==2237 and d['game']in held)]
    assert not {(d['version'],d['game'])for d in test}&{(d['version'],d['game'])for d in train}
    variants=sys.argv[2:] or ('local','pooled','sequence')
    group=pick(train,.8)
    config('more_history')
    c.weight_split(group,'more_history')
    out=[]
    diag={'parent':validate_opportunities(net,test)}
    paths={}
    for step in [3]:
        path=T/'development'/f'{block}_more_history_{step}.pt'
        paths[path.name]=sha(path)
        patch=torch.load(path,map_location='cpu',weights_only=True)
        for mode in variants:
            net.load_state_dict(seed)
            net.load_state_dict({**seed,**patch},strict=True)
            if mode!='core':
                p=T/'development'/f'local_{block}_{mode}.pt'
                paths[p.name]=sha(p)
                candidate=torch.load(p,map_location='cpu',weights_only=True)
                assert candidate['source']==sha(T/'local38.py')
                net.spacing_light_readout.net.load_state_dict(candidate['head'])
            scores=validate(net,group,test)
            out.extend(dict(fold=block,mode=mode,step=step,**row) for row in scores)
            diag[f'{mode}:{step}']=validate_opportunities(net,test)
            print(block,mode,step,np.mean([r['near']for r in scores if r['role']=='host']),flush=True)
    write(T/f'group_{block}.json',dict(code=sha(__file__),base=sha(T/'base38.py'),pool=sha(T/'pool.json'),rows=out,diagnostic=diag,states=paths))
if __name__=='__main__':experiment(int(sys.argv[1]))
