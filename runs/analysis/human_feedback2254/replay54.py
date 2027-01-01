"""Frozen V2253 vs out-of-fold V2254 tendencies on V2253 state histories.
Not a combat simulator. No future information is exposed to a policy.
"""
from train54 import *
from check49 import with_fixed_jump
import csv
D=T.parent/'v2253_trial02_recap/diagnose'
def csvrows(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def links():
    out=defaultdict(set)
    for row in csvrows(D/'incoming.csv'):
        b=int(row['batch']);n=int(row['game']);kind=row['attack']
        def keep(label,field):
            for s in row[field].split():
                out[kind+label].add((f'next_v2253_0{b}',n,int(s)))
        keep('_first_roll','first_roll_eligible')
        if int(row['damage'])>0:
            keep('_attack_before_hit','host_attack_decision')
            keep('_hit_roll','first_roll_eligible')
        if kind=='跳重':
            keep('_jump_attack','active_attack_approach')
            if row['approach_distance'] and float(row['approach_distance'])>=6:
                keep('_far_jump_attack','active_attack_approach')
        if kind=='跑轻':keep('_early','active_attack_first250')
    for b in (1,2):
        folder=T.parent/f'v2253_trial0{b}_recap/diagnose'
        for r in csvrows(folder/'attacks.csv'):
            if not r['decision'] or not float(r['hp']):continue
            stamp=(f'next_v2253_0{b}',int(r['game']),int(r['decision']))
            out['won_'+r['attack']].add(stamp)
            out['all_landed'].add(stamp)
            if r['enemy_on_choice']=='翻滚' and r['attack'] in ('轻一','跑重'):
                out['roll_contact'].add(stamp)
    return out

def flatten(ds):
    return [(str(d['group']),int(d['game']),int(k)) for d in ds for k in d['seq_id']]
def sample_report(index,base,post,baseline_action):
    assert len(base)==len(post)==len(index)==len(baseline_action) and len(set(index))==len(index)
    where={k:i for i,k in enumerate(index)}
    out={}
    for name,samples in links().items():
        x=[where[k]for k in sorted(samples) if k in where]
        if not x:continue
        z=baseline_action[x].astype(int)
        out[name]=dict(n=len(x),available=len(samples),
             attack=[float(arr[x,2:4].sum(1).mean())for arr in (base,post)],
             roll=[float(arr[x,1].mean())for arr in (base,post)],
             chosen=[float(arr[x,z].mean())for arr in (base,post)])
    return out

@torch.no_grad()
def vector(net,d):
    out=[]
    for ix,x,a,m in chunks(d):
        p=with_fixed_jump(joint(net,x,m,a),d['parent_mass'][ix])
        out.append(p.sum((1,2)).numpy())
    return np.concatenate(out)
def stats(ds,pre,post):
    rows=[]
    for d,p,q in zip(ds,pre,post,strict=True):
        t=d['a'][:,2]
        valid=d['free_tactic'];used=np.arange(len(p))
        chosen=p[used,t]
        ratio=np.clip((q[used,t]-chosen)/np.maximum(chosen,1.e-10),-.2,.2)
        def metric(z):return float(np.mean((((z-z.mean())/max(.001,z.std())).clip(-3,3)*ratio)[valid])*1000)
        act=metric(d['A']);hp=metric(d['near'])
        rows.append(dict(game=d['idx'],advantage=act,exchange=hp,proxy=.5*(act+hp),
             tv=float(.5*np.abs(q-p).sum(1).mean())))
    out={}
    for typ,sub in [('all',rows),('first',rows[:6]),('second',rows[6:]),('final3',rows[9:])]:
        out[typ]={k:float(np.mean([r[k]for r in sub]))for k in ('advantage','exchange','proxy','tv')}
    out['specific']=sample_report(flatten(ds),np.concatenate(pre),np.concatenate(post),np.concatenate([d['a'][:,2]for d in ds]))
    return dict(rows=rows,summary=out)
def wait(f):
    deadline=time.monotonic()+2400
    while not f.is_file():
        assert time.monotonic()<deadline
        time.sleep(2)
def run():
    runtime()
    net=src.get(BASE)[0].policy
    ds=sorted([d for d in newdata()if d['side']=='host'],key=lambda d:d['idx'])
    assert len(ds)==12 and [d['idx']for d in ds]==list(range(1,13))
    before=[vector(net,d)for d in ds]
    seed=deepcopy(net.state_dict())
    outputs={}
    for name in METHODS:
        paths=[T/f'cv{i}_{name}.pt' for i in range(2)]
        after=[None]*len(ds)
        for fold,path in enumerate(paths):
            wait(path.with_suffix('.json'))
            log=read(path.with_suffix('.json'))
            assert log['weights']==sha(path) and log['tag']['code']==sha(T/'train54.py') and log['tag']['parent']==reg.EXPECTED
            weights=torch.load(path,map_location='cpu',weights_only=True)
            net.load_state_dict({**seed,**weights})
            for i,d in enumerate(ds):
                if fold_for(d)==fold:after[i]=vector(net,d)
            idx=[i for i,d in enumerate(ds) if fold_for(d)==fold]
            v=[ds[i] for i in idx]
            changes=sample_report(flatten(v),np.concatenate([before[i]for i in idx]),
                np.concatenate([after[i]for i in idx]),np.concatenate([d['a'][:,2]for d in v]))
            write(T/f'profile{fold}_{name}.json',changes)
        out=stats(ds,before,after)
        outputs[name]=dict(models=[sha(p) for p in paths],**out)
        write(T/f'held_{name}.json',dict(**outputs[name],script=sha(__file__),data=sha(T/'batch.json'),situations=sha(D/'incoming.csv')))
        print(name,out['summary']['all'],flush=True)
    wait(T/'cross.ready')
    assert (T/'cross.ready').read_text()==sha(T/'cross.json')
    comp=read(T/'cross.json')
    chosen=outputs[comp['mode']]
    assert chosen['models']==comp['candidate_weights']
    write(T/'latest.json',dict(source=sha(__file__),cross_sha=sha(T/'cross.json'),results=outputs,
        models=chosen['models'],dataset=sha(N/'pool.json')))
    (T/'latest.ready').write_text(sha(T/'latest.json'))
if __name__=='__main__':run()
