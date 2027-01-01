"""Episode-level pairing, checks and caches. Among the last 12, use the real version and unique trial tag."""
from base50 import *
from runs.analysis.human_feedback2241 import registry41 as old41
N=T/'newdata'
def key(d):return (d['group'],d['game'],d['side'])
def validate_card(c):
    arch=read(Y/'batch.json')
    old.validate_card(arch)
    aux=read(N/'pool.json')
    assert c['archive']==sha(Y/'batch.json') and c['pool']==sha(N/'pool.json')
    assert c['code']==sha(__file__) and c['base_version']==BASE
    assert c['episodes']==arch['episodes']+aux['episodes']
    assert len(set(e['episode'] for e in c['episodes']))==len(c['episodes'])
    assert sum('host' in e for e in c['episodes'])==GAMES
    assert c['sources']=={**arch['sources'],**fresh_sources(aux)}
    assert all(not c[k] for k in ['training','old_ppo_replays','projection','manual_examples'])
    return attestation()
def fresh_sources(card):
    result={}
    for b in read(Y/'review/trial_plan.json')['blocks']:
        tag=b['tag'];v=b['version']
        r=H/'human'/tag
        trial=read(r/'result.json')
        assert trial['updates']==0 and trial['source']['weights_version']==v
        assert trial['source']['checkpoint_sha256']==b['manifest']==(reg.EXPECTED if v==2249 else old41.EXPECTED)
        assert len(trial['outcomes'])==3
        eps=sorted([e for e in card['episodes'] if e['group']==tag],key=lambda x:x['local'])
        assert [e['episode'] for e in eps]==[f"{trial['run_id']}:D_pvp:{i}" for i in (1,2,3)]
        assert all(e['version']==v for e in eps)
        result[tag]=dict(batch=str((N/'pool.json').relative_to(T.parent)),batch_sha=sha(N/'pool.json'),
                         profile=b['manifest'],result=sha(r/'result.json'),release=sha(r/'release.json'))
    return result
def card():
    archive=read(Y/'batch.json')
    new=read(N/'pool.json')
    obj=dict(archive,base_version=BASE,archive=sha(Y/'batch.json'),pool=sha(N/'pool.json'),
        episodes=archive['episodes']+new['episodes'],sources={**archive['sources'],**fresh_sources(new)},
        code=sha(__file__),processor=sha(__file__),builder=sha(N/'cache50.py'),provenance='V2249 signed archive and ABBA pair trials')
    validate_card(obj)
    return obj
def newdata():
    from newdata import cache50
    roster={(e['group'],e['local']):e for e in read(N/'pool.json')['episodes']}
    ds=cache50.dataset()
    for d in ds:
        ep=roster[d['group'],d['game']]
        seq=d['seq']
        net=np.array(d['net_hp'],dtype=np.float64)
        assert net.shape==seq.shape and net.sum()==(ep['dealt']-ep['taken'])*(1 if d['side']=='host' else -1)
        est=estimate(ep,[dict(reward=v/2612,action=dict(value_estimate=0.))for v in net],dict(gamma=LOCAL_GAMMA,gae_lambda=1.))
        j=d['j']
        cs=np.r_[0.,np.cumsum(net)]/2612.
        def span(n):return cs[np.minimum(j+n,len(net))]-cs[j]
        d.update(local=np.asarray(est.returns[j,0],np.float64),near=span(45),fast=span(18),
            free_tactic=d['m'][:,12:].sum(1)>1,seq_id=seq[j],fresh=True,block=2249,idx=d['round_id'])
        assert np.all(d['m'][np.arange(len(j))[:,None], d['a']+[0,9,12]])
        assert not d['partial'].any() and not d['m'][:,24].any()
        assert np.all(np.isfinite(d['x'])) and np.all(np.isfinite(d['A']))
    assert sorted(d['idx'] for d in ds if d['side']=='host')==list(range(1,13))
    return ds
def dataset():
    validate_card(read(T/'batch.json'))
    return load_history()+newdata()

def build():
    runtime()
    lineage()
    obj,meta,_=src.get(BASE)
    assert parent_check(obj,meta['manifest'])
    ar=read(T/'archive_ref.json')
    assert ar['parent']==reg.EXPECTED and ar['code']==sha(T/'base50.py') and ar['batch']==sha(Y/'batch.json')
    ori={(x['group'],x['game'],x['side']):np.array(x['values']) for x in ar['rows']}
    audit={(r['group'],r['game'],r['role']):r for r in read(Y/'reference.json')['result']}
    assert set(audit)==set(ori)
    hist=load_history()
    print('historical reference OK',len(hist),flush=True)
    cr.setup(obj.policy,[]) # Import the same conditional distribution used during fitting.
    for d in hist:d['ref']=ori[key(d)]
    cr.setup(obj.policy,hist)
    print('conditionals OK',flush=True)
    prior=src.get(2241)[0].policy
    until=time.monotonic()+1200
    while not (N/'READY50').is_file():
        assert time.monotonic()<until
        time.sleep(2)
    doc=card()
    fresh=newdata()
    for d in fresh:d['ref']=evaluate(obj.policy,d)
    cr.setup(obj.policy,fresh)
    rows=[]
    for d in hist+fresh:
        assert len(d['ref'])==len(d['a'])
        info=dict(group=d['group'],game=d['game'],role=d['side'],version=d['version'],observations=len(d['a']))
        if d['side']=='host':
            if d['fresh']:
                orig=d['ref'] if d['version']==BASE else evaluate(prior,d)
                err=float(abs(np.expm1(orig-d['logged_lp'])).max())
            else:err=audit[key(d)]['max_behavior_error']
            assert err<.0013,(info,err)
            w=np.exp(d['ref']-d['logged_lp'])
            info.update(max_behavior_error=err,ess=float(w.sum()**2/(w@w)),clipped=int((abs(w-1)>.2).sum()))
        rows.append(dict(info,**{name:d[name].tolist() for name in ['ref','tokens','ct','cm'] if name in d}))
    write(T/'batch.json',doc)
    write(T/'reference.json',dict(program=sha(__file__),base=sha(T/'base50.py'),archive_ref=sha(T/'archive_ref.json'),
        parent=reg.EXPECTED,dataset=sha(T/'batch.json'),rows=rows))
    print('ready',len(rows),flush=True)
def init():
    runtime()
    spec=lineage()
    obj,meta,_=src.get(BASE)
    assert parent_check(obj,meta['manifest'])
    ds=dataset()
    ref=read(T/'reference.json')
    assert ref['dataset']==sha(T/'batch.json') and ref['parent']==reg.EXPECTED
    assert ref['program']==sha(__file__) and ref['base']==sha(T/'base50.py')
    info=[]
    assert len(ref['rows'])==len(ds)
    for row,d in zip(ref['rows'],ds):
        assert key(d)==(row['group'],row['game'],row['role']) and row['observations']==len(d['a'])
        info.append({k:v for k,v in row.items() if k not in ['ref','tokens','ct','cm']})
        for field in ['ref','tokens','ct','cm']:
            if field in row:d[field]=np.array(row[field])
        assign(d)
    return obj,meta,ds,info,spec

if __name__=='__main__':build()
