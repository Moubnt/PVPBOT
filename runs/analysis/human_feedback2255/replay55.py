"""Compare each withheld duel in the three latest sessions under identical observations."""
from train55 import *
from check49 import with_fixed_jump
def samples():
    card=read(T/'batch.json')
    recent=[e for e in card['episodes'] if e['version']>=2253 and 'host' in e]
    assert len(recent)==18
    out=[]
    for e in recent:
        q=e['host']
        p=(N/'batches' if e['version']==2254 else reg.batch_folder(e['group']))/q['name']
        assert sha(p)==q['sha']
        with np.load(p,allow_pickle=False)as z:
            d={k:z[k]for k in ('x','a','m','parent_mass')}
            d.update(group=e['group'],game=e['local'],version=e['version'],idx=e['round_id'],seq_id=z['seq'][z['j']])
        d['m'][:,24]=False
        out.append(d)
    return out
@torch.no_grad()
def vector(net,d):
    out=[]
    for ix,x,a,m in chunks(d):
        p=with_fixed_jump(joint(net,x,m,a),d['parent_mass'][ix])
        out.append(p.sum((1,2)).numpy())
    return np.concatenate(out)
def flatten(ds):
    return [(str(d['group']),int(d['game']),int(k)) for d in ds for k in d['seq_id']]
def report(index,base,post,baseline_action):
    assert len(base)==len(post)==len(index)==len(baseline_action) and len(set(index))==len(index)
    where={k:i for i,k in enumerate(index)}
    case=read(T/'cases.json')
    assert all(sha(T.parent/k)==s for k,s in case['digests'].items())
    out={}
    for name,samples in case['sets'].items():
        ids=[tuple(x) for x in samples]
        out[name]={}
        for label,v in [('all',None),('2253','2253'),('2254','2254')]:
            sel=[k for k in ids if v is None or v in k[0]]
            x=[where[k] for k in sel if k in where]
            if not x:continue
            z=baseline_action[x].astype(int)
            out[name][label]=dict(n=len(x),available=len(sel),
              attack=[float(arr[x,2:4].sum(1).mean())for arr in (base,post)],
              roll=[float(arr[x,1].mean())for arr in (base,post)],
              chosen=[float(arr[x,z].mean())for arr in (base,post)])
    return out
def wait(f):
    deadline=time.monotonic()+2700
    while not f.is_file():
        assert time.monotonic()<deadline
        if any((T/(k+'.err')).is_file() and 'Traceback' in (T/(k+'.err')).read_text(encoding='utf8',errors='ignore') for k in ('cv','choose')):raise ValueError('Worker failed')
        time.sleep(2)
def run():
    runtime()
    net=src.get(BASE)[0].policy
    ds=samples()
    anchors=anchor_parameters(net)
    seed=anchors[2254]
    before=[vector(net,d)for d in ds]
    idx=flatten(ds);a=np.concatenate([d['a'][:,2] for d in ds])
    net.load_state_dict(anchors[2253])
    head53=np.concatenate([vector(net,d)for d in ds])
    pre=np.concatenate(before)
    references=report(idx,pre,head53,a)
    write(T/'reference_views.json',dict(detail=references,cases=sha(T/'cases.json')))
    print('initial replay',references['punished'],flush=True)
    outputs={}
    cache={}
    for fold in (0,1):
        for name in ('full53','elastic53','full54','elastic54'):
            path=T/f'cv{fold}_{name}.pt'
            wait(path.with_suffix('.json'))
            log=read(path.with_suffix('.json'))
            assert log['weights']==sha(path) and log['tag']['code']==sha(T/'train55.py') and log['tag']['parent']==reg.EXPECTED
            assert log['tag']['start']==STARTS[name]
            weights=torch.load(path,map_location='cpu',weights_only=True)
            assert set(weights)==set(reg.CORE_PARAMETERS)
            net.load_state_dict({**seed,**weights})
            hold=cache.setdefault(name,[None]*len(ds))
            for i,d in enumerate(ds):
                if fold_for(d)==fold:hold[i]=vector(net,d)
            if fold==0:continue
            post=np.concatenate(hold)
            assert np.array_equal(pre>0,post>0) and np.array_equal(pre[:,12],post[:,12])
            out=report(idx,pre,post,a)
            outputs[name]=dict(models=[sha(T/f'cv{n}_{name}.pt') for n in (0,1)],specific=out,
                               mean_tv=float(.5*np.abs(pre-post).sum(1).mean()))
            write(T/f'held_{name}.json',dict(**outputs[name],script=sha(__file__),data=sha(T/'batch.json'),situations=sha(T/'cases.json')))
            print(name,out['punished']['all'],flush=True)
    wait(T/'cross.ready')
    assert (T/'cross.ready').read_text()==sha(T/'cross.json')
    comp=read(T/'cross.json')
    chosen=outputs[comp['mode']]
    assert chosen['models']==comp['candidate_weights']
    write(T/'latest.json',dict(source=sha(__file__),cross_sha=sha(T/'cross.json'),results=outputs,
        models=chosen['models'],dataset=sha(N/'pool.json'),cases=sha(T/'cases.json')))
    (T/'latest.ready').write_text(sha(T/'latest.json'))
if __name__=='__main__':run()
