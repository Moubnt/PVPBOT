from robust48 import *
def experiment(block):
    base,meta,ds,_,spec=init()
    net=base.policy
    setup(net,ds)
    seed=deepcopy(net.state_dict())
    held={1,3,5,8,10,11} if block==0 else {2,4,6,7,9,12}
    test=[d for d in ds if d['version'] in (2237,2238,2239,2240,2241,2242,2243,2244,2245,2246,2247) and d['game']in held]
    train=[d for d in ds if not(d['version'] in (2237,2238,2239,2240,2241,2242,2243,2244,2245,2246,2247) and d['game']in held)]
    assert not {(d['version'],d['game'])for d in test}&{(d['version'],d['game'])for d in train}
    variants=[a+'_'+b for a in ('gentle','steady','soft','paired','retain','timed','patient') for b in ('slight','guarded')]
    group=pick(train,0.8)
    from delayed48 import learn,attach
    payload,contrasts=learn(net,group)
    assert payload==read(T/f'gate_{block}.json')['payload']
    write(T/f'held_odds_{block}.json',dict(payload=payload,contrasts=contrasts))
    variants=['unchanged_guarded']+variants
    backbone=sys.argv[2]
    if backbone=='selected':
        import time
        until=time.monotonic()+300
        while not (T/'backbone.json').exists() and time.monotonic()<until: time.sleep(1)
        plan=read(T/'backbone.json')
        for i in [0,1]:assert sha(T/f'robust_{i}.json')==plan['files'][i]
        backbone=plan['name']
    assert backbone in CAND
    config(backbone)
    c.weight_split(group,backbone)
    out=[]
    diag={'parent':validate_opportunities(net,test)}
    paths={}
    for step in [3]:
        path=T/'development'/f'{block}_{backbone}_{step}.pt'
        paths[path.name]=sha(path)
        patch=torch.load(path,map_location='cpu',weights_only=True)
        for mode in variants:
            net.load_state_dict(seed)
            net.load_state_dict({**seed,**patch},strict=True)
            if mode!='core':
                light,roll=mode.split('_')
                if light=='unchanged':light='timed'
                else:attach(net,payload)
                source=T/'development'/f'roll_{block}_{roll}.pt'
                paths[source.name]=sha(source)
                rollhead=torch.load(source,map_location='cpu',weights_only=True)
                assert rollhead['source']==sha(T/'roll48.py')
                from roll48 import make_roll
                check=make_roll().state_dict()
                assert all(torch.equal(x,check[k])for k,x in net.defense_roll_readout.net.state_dict().items())
                assert torch.equal(net.defense_roll_readout.feature_indices,net.spacing_light_readout.indices[:32])
                assert torch.equal(net.defense_roll_readout.feature_multipliers,net.spacing_light_readout.scales[:32])
                net.defense_roll_readout.net.load_state_dict(rollhead['head'])
                p=T/'development'/f'local_{block}_{light}.pt'
                paths[p.name]=sha(p)
                candidate=torch.load(p,map_location='cpu',weights_only=True)
                if light in ('retain','patient'):assert candidate['parent']==sha(T/'focused48.py')
                assert candidate['source']==sha(T/('selective48.py' if light=='retain' else 'patient48.py' if light=='patient' else 'focused48.py')) and candidate['opportunity']==sha(T/'precision48.py')
                net.spacing_light_readout.net.load_state_dict(candidate['head'])
            scores=validate(net,group,test)
            out.extend(dict(fold=block,mode=mode,step=step,**row) for row in scores)
            diag[f'{mode}:{step}']=validate_opportunities(net,test)
            print(block,mode,step,np.mean([r['near']for r in scores if r['role']=='host']),flush=True)
            write(T/f'joint_progress_{block}.json',dict(rows=out,diagnostic=diag))
    write(T/f'joint_{block}.json',dict(code=sha(__file__),base=sha(T/'base48.py'),pool=sha(T/'pool.json'),rows=out,diagnostic=diag,states=paths,backbone=backbone))
if __name__=='__main__':experiment(int(sys.argv[1]))
