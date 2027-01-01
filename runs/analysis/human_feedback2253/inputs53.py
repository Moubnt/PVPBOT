"""Episode-level pairing, checks and caches. Among the last 6, use the real version and unique trial tag."""
from base53 import *
from runs.analysis.human_feedback2252 import registry52 as history

N=T/'newdata'
def key(d):return (d['group'],d['game'],d['side'])
def validate_card(c):
    arch=read(Y/'batch.json')
    archive.validate_card(arch)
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
    out={}
    for tag in ('next_v2252_01',):
        r=H/'human'/tag
        trial=read(r/'result.json')
        assert trial['updates']==0 and trial['source']['weights_version']==2252
        assert trial['source']['checkpoint_sha256']==history.EXPECTED and len(trial['outcomes'])==6
        eps=sorted([x for x in card['episodes'] if x['group']==tag],key=lambda x:x['local'])
        assert [e['episode'] for e in eps]==[f"{trial['run_id']}:D_pvp:{i}" for i in range(1,7)]
        assert all(e['version']==2252 and e['group']==tag for e in eps)
        assert [e['result'] for e in eps]==trial['outcomes']
        ack=read(r/'release.json')
        assert ack['returncode']==0 and ack['peer_verified'] and not ack['abort'] and not ack['errors']
        out[tag]=dict(batch=str((N/'pool.json').relative_to(T.parent)),batch_sha=sha(N/'pool.json'),
                         profile=history.EXPECTED,result=sha(r/'result.json'),release=sha(r/'release.json'))
    return out
def card():
    archive=read(Y/'batch.json')
    new=read(N/'pool.json')
    obj=dict(archive,base_version=BASE,archive=sha(Y/'batch.json'),pool=sha(N/'pool.json'),
        episodes=archive['episodes']+new['episodes'],sources={**archive['sources'],**fresh_sources(new)},
        code=sha(__file__),processor=sha(__file__),builder=sha(N/'cache53.py'),provenance='V2251 starting policy, 180 historical plus 6 complete frozen V2252 duels')
    validate_card(obj)
    return obj
def newdata():
    from runs.analysis.human_feedback2253.newdata import cache53
    roster={(e['group'],e['local']):e for e in read(N/'pool.json')['episodes']}
    ds=cache53.dataset()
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
            free_tactic=d['m'][:,12:].sum(1)>1,seq_id=seq[j],fresh=True,block=2252,idx=d['round_id'])
        assert np.all(d['m'][np.arange(len(j))[:,None], d['a']+[0,9,12]])
        assert not d['partial'].any() and not d['m'][:,24].any()
        assert np.all(np.isfinite(d['x'])) and np.all(np.isfinite(d['A']))
    assert sorted(d['idx'] for d in ds if d['side']=='host')==list(range(1,7))
    return ds
def dataset():
    validate_card(read(T/'batch.json'))
    return load_history()+newdata()

def build():
    runtime()
    lineage()
    obj,meta,_=src.get(BASE)
    assert parent_check(obj,meta['manifest'])
    ar=read(Y/'reference.json')
    assert ar['parent']==reg.EXPECTED and ar['program']==sha(Y/'inputs52.py') and ar['base']==sha(Y/'base52.py') and ar['dataset']==sha(Y/'batch.json')
    assert len(ar['rows'])==len({(r['group'],r['game'],r['role'])for r in ar['rows']})
    assert sum(r['role']=='host' for r in ar['rows'])==180
    cr.setup(obj.policy,[])
    until=time.monotonic()+1200
    while not (N/'READY53').is_file():
        assert time.monotonic()<until
        time.sleep(2)
    doc=card()
    fresh=newdata()
    for d in fresh:d['ref']=evaluate(obj.policy,d)
    cr.setup(obj.policy,fresh)
    rows=list(ar['rows'])
    for d in fresh:
        assert len(d['ref'])==len(d['a'])
        info=dict(group=d['group'],game=d['game'],role=d['side'],version=d['version'],observations=len(d['a']))
        if d['side']=='host':
            assert d['version']==2252
            replay=N/'replay'/d['group']/f"g{d['game']}.json"
            rep=read(replay)
            matched={row['n']:row for row in rep['rows'] if row['ok']}
            err=max(abs(math.expm1(matched[i]['lp']-lp)) for i,lp in zip(d['seq_id'],d['logged_lp'],strict=True))
            assert err<.0013,(info,err)
            w=np.exp(d['ref']-d['logged_lp'])
            info.update(max_behavior_error=err,ess=float(w.sum()**2/(w@w)),clipped=int((abs(w-1)>.2).sum()))
        rows.append(dict(info,**{name:d[name].tolist() for name in ['ref','tokens','ct','cm'] if name in d}))
    write(T/'batch.json',doc)
    write(T/'reference.json',dict(program=sha(__file__),base=sha(T/'base53.py'),archive_ref=sha(Y/'reference.json'),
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
    assert ref['program']==sha(__file__) and ref['base']==sha(T/'base53.py')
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
