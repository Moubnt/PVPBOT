from robust37 import *
def validate_opportunities(net,test,base=False):
    from check31 import joint
    episodes=read(T/'offense/exchanges.json')
    # Development diagnostics only. Do not use selected contacts for losses.
    attacks=[a for e in episodes for a in e['attacks']if a['side']==0 and a.get('choice_seq') and not a.get('guard')]
    ids={r['key']:r['choice_seq']for r in attacks}
    tags={'jump_roll':[q['seq']for q in read(T/'saturation.json')if q['threat']==10202000],'run_light':read(T/'defense/early_stop_summary.json')['2236']['27032200']['hurt']['seq']}
    e=read(T/'defense/early_stop_summary.json')['2236']
    tags.update(run_good=e['27032200']['safe']['seq'],ordinary=e['27032000']['safe']['seq'],roll_catch=[9072])
    tags.update({k:[ids[r]for r in x['records']if r in ids]for k,x in read(T/'offense/contrast.json')['V2236']['slices'].items() if k in ('l2_vs_jumpheavy','l3_vs_rolling','ordinary_vs_light1_early','vs_late_roll')})
    tags.update({k:[a['choice_seq']for a in attacks if cond(a)]for k,cond in [
        ('hit',lambda a:a['result']=='hit'),('recovery',lambda a:a['result']=='recovery'),('windup',lambda a:a['result']=='windup'),
        ('caught',lambda a:'recovery'in a['counter']),('rolling',lambda a:a['name']=='rolling')]})
    groups=defaultdict(list)
    for d in test:
        if d['side']!='host':continue
        ix=np.flatnonzero(np.isin(d['seq_id'],sum(tags.values(),[]))|(d['a'][:,2]==1))
        x,m,a=map(lambda k:d[k][ix],('x','m','a'))
        with torch.no_grad():
            probs=joint(net,torch.from_numpy(x),m,torch.from_numpy(a)).sum((1,2)).numpy()
        for j,w in enumerate(ix):
            seq=int(d['seq_id'][w]);t=int(a[j,2])
            for name,keys in tags.items():
                if seq in keys:groups[name].append([seq,t,float(probs[j,t]),float(probs[j,0]),float(probs[j,1])])
            if t==1:groups['chosen_roll'].append([seq,t,float(probs[j,t]),float(probs[j,0]),float(probs[j,1])])
    return groups

def experiment(block):
    base,meta,ds,_,spec=init()
    net=base.policy
    setup(net,ds)
    seed=deepcopy(net.state_dict())
    held={1,3,5,8,10,11} if block==0 else {2,4,6,7,9,12}
    test=[d for d in ds if d['version']==2236 and d['game']in held]
    train=[d for d in ds if not(d['version']==2236 and d['game']in held)]
    assert not {(d['version'],d['game'])for d in test}&{(d['version'],d['game'])for d in train}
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
        for mode in ('steady','focused','compact'):
            net.load_state_dict(seed)
            net.load_state_dict({**seed,**patch},strict=True)
            if mode!='core':
                p=T/'development'/f'local_{block}_{mode}.pt'
                paths[p.name]=sha(p)
                net.spacing_light_readout.net.load_state_dict(torch.load(p,map_location='cpu',weights_only=True)['head'])
            scores=validate(net,group,test)
            out.extend(dict(fold=block,mode=mode,step=step,**row) for row in scores)
            diag[f'{mode}:{step}']=validate_opportunities(net,test)
            print(block,mode,step,np.mean([r['near']for r in scores if r['role']=='host']),flush=True)
    write(T/f'group_{block}.json',dict(code=sha(__file__),base=sha(T/'base37.py'),pool=sha(T/'pool.json'),rows=out,diagnostic=diag,states=paths))
if __name__=='__main__':experiment(int(sys.argv[1]))
