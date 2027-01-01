"""Fit the selected V2255 policy on the full verified archive, including 6 frozen V2254 games."""
from train55 import *

def select():
    cross=read(T/'cross.json');last=read(T/'latest.json')
    assert cross['code']==sha(T/'train55.py') and cross['choose']==sha(T/'choose55.py')
    assert cross['dataset']==sha(T/'batch.json')
    assert last['cross_sha']==sha(T/'cross.json') and last['source']==sha(T/'replay55.py')
    assert last['dataset']==sha(N/'pool.json')
    method=cross['mode']
    assert cross['rate']==rate(method) and METHODS[method][1]>0
    assert cross['candidate_weights']==last['models']
    assert cross['spacing'] is None
    sel=dict(mode=method,steps=cross['steps'],rate=rate(method),dataset=sha(T/'batch.json'),cross_sha=last['cross_sha'],
        latest=sha(T/'latest.json'),spacing=None,spacing_fit=False,
        spacing_sha=None,spacing_code=None,
        driver=sha(T/'train55.py'),archive=sha(Y/'batch.json'),reference=sha(T/'reference.json'))
    write(T/'selection.json',sel)
    print('selected',sel['mode'],sel['spacing'],flush=True)
    return sel

def run():
    assert not (TRAIN/'state.pt').exists() and not (TRAIN/'sealed').exists()
    obj,meta,ds,info,spec=init()
    net=obj.policy
    orig=deepcopy(net.state_dict())
    native=optimizer_state_hashes(obj)
    geometry(net,ds)
    print('paired',len(ds),'episodes incl mirrors',flush=True)
    limit=time.monotonic()+2700
    while not (T/'latest.ready').exists():
        assert time.monotonic()<limit
        time.sleep(1)
    assert (T/'latest.ready').read_text()==sha(T/'latest.json')
    sel=select()
    anchors=anchor_parameters(net)
    start=STARTS[sel['mode']]
    assert start==read(T/'cross.json')['start']
    anchor_refs(net,ds,anchors)
    reset(net,ds,anchors,start)
    assert all(torch.equal(v,anchors[start][k])for k,v in net.state_dict().items())
    prepare(ds)
    print('warm start',start,flush=True)
    arch=read(T/'batch.json')
    assert sha(T/'batch.json')==sel['dataset']
    trained,opt,history=train(net,ds,sel['mode'],sel['steps'])
    assert native==optimizer_state_hashes(obj)
    assert sel['spacing_fit'] is False
    changed=[k for k,v in net.state_dict().items()if not torch.equal(v,orig[k])]
    assert changed and all(k in trained and torch.isfinite(net.state_dict()[k]).all()for k in changed)
    assert parent_check(obj,meta['manifest']) and native==optimizer_state_hashes(obj)
    assert not any('defense_roll_readout' in k for k in changed)
    TRAIN.mkdir(exist_ok=True)
    cal=reg.FOLDER/'checkpoint/calibration48.json'
    (TRAIN/'calibration48.json').write_bytes(cal.read_bytes())
    state=TRAIN/'state.pt'
    with state.open('xb') as f:
        torch.save(dict(policy=net.state_dict(),names=list(trained),adam=opt.state_dict(),
             cpu_rng=torch.get_rng_state(),step=sel['steps']),f)
    result=dict(policy=V,parent=BASE,actor_start=start,actor_source=(reg.prev.EXPECTED if start==2253 else reg.EXPECTED),parent_branch=spec,seed=SEED,source=spec['checkpoint_sha256'],
        dataset=sel['dataset'],fit=sha(__file__),driver=sha(T/'train55.py'),inputs=sha(T/'inputs55.py'),
        cross_sha=sel['cross_sha'],selection_sha=sha(T/'selection.json'),latest=sel['latest'],setting=sel['mode'],
        spacing_fit=sel['spacing_fit'],spacing_code=sel['spacing_code'],spacing_kind=sel['spacing'],
        spacing_refit_equal=sel['spacing_fit'],spacing_games=0,
        local_gamma=LOCAL_GAMMA,host_lambda=obj.gae_lambda,human_lambda=1.,gamma=obj.gamma,
        calibration48_sha=sha(cal),calibration48_code=sha(reg.CALIBRATION_CODE),calibration48=read(cal),
        physical_mapper=attestation(),jump_branch_frozen=True,jump_weights_sha256=spec['jump_weights_sha256'],
        source_stats=info,physical_only=True,extra_labels=0,extra_rules=0,ppo_updates=0,full_game_count=GAMES,
        steps=sel['steps'],rate=sel['rate'],parameters=changed,optimizer='separate offline Adam, original optimizer unchanged',
        method='Offline paired policy refinement with historical signed returns, temporal exposure correction and screened human motion contrasts',
        human_mass=METHODS[sel['mode']][1],human_latest_fraction=HUMAN_LATEST,motion_fraction=.12,
        timing_contrast=sel['mode'].startswith('elastic'),exposure_mix=EXCHANGE[sel["mode"]],context_mix=METHODS[sel['mode']][0],state=sha(state),history=history,
        samples={r:sum(len(d['a'])for d in ds if d['side']==r)for r in ROLES},
        effective_train_counts={r:sum(int(np.count_nonzero(d['weight']))for d in ds if d['side']==r)for r in ROLES})
    assert all(result['samples'][k]==sum(e[k]['n'] for e in arch['episodes'] if k in e)for k in ROLES)
    write(TRAIN/'fit.json',result)
    print('updated',result['samples'],changed,flush=True)
if __name__=='__main__':run()
