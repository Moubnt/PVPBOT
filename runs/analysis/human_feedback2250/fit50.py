"""Fit the selected V2250 policy on the full verified archive, including today's mixed trial."""
from train50 import *
import spacing50 as sp
def select():
    cross=read(T/'cross.json');last=read(T/'latest.json')
    assert cross['code']==sha(T/'train50.py') and cross['choose']==sha(T/'choose50.py')
    assert cross['dataset']==sha(T/'batch.json') and cross['spacing_digest']==sha(T/'spacing_cv.json')
    assert last['cross_sha']==sha(T/'cross.json') and last['source']==sha(T/'replay50.py')
    assert last['dataset']==sha(N/'pool.json')
    method=cross['mode']
    assert cross['rate']==rate(method) and METHODS[method][1]>0
    # The auxiliary update is optional. Use it only when both archive folds agree,
    # the fresh player replay does not lose its broad advantage and roll response holds.
    check=last['results']
    kind=cross['spacing']
    delta=check['head']['summary']
    allow=(min(cross['heads'][kind]['gain'])>0 and delta['all']['proxy']>0 and
        delta['parent']['proxy']>0 and delta['all']['roll_change']>=-.002 and
        check['together']['summary']['all']['proxy']>=check['core']['summary']['all']['proxy']-.05)
    sel=dict(mode=method,steps=cross['steps'],rate=rate(method),dataset=sha(T/'batch.json'),cross_sha=last['cross_sha'],
        latest=sha(T/'latest.json'),spacing=kind if allow else None,spacing_fit=allow,
        spacing_sha=last['heads'][kind] if allow else None,spacing_code=sha(T/'spacing50.py'),
        driver=sha(T/'train50.py'),archive=sha(Y/'batch.json'),reference=sha(T/'reference.json'))
    write(T/'selection.json',sel)
    print('selected',sel['mode'],sel['spacing'],flush=True)
    return sel

def run():
    assert not (TRAIN/'state.pt').exists() and not (TRAIN/'sealed').exists()
    obj,meta,ds,info,spec=init()
    net=obj.policy
    orig=deepcopy(net.state_dict())
    native=optimizer_state_hashes(obj)
    prepare(ds)
    print('paired',len(ds),'episodes incl mirrors',flush=True)
    while not (T/'latest.json').exists():time.sleep(2)
    sel=select()
    arch=read(T/'batch.json')
    assert sha(T/'batch.json')==sel['dataset']
    trained,opt,history=train(net,ds,sel['mode'],sel['steps'])
    assert native==optimizer_state_hashes(obj)
    aux={}
    if sel['spacing_fit']:
        path=T/('head_'+sel['spacing']+'.pt')
        assert sha(path)==sel['spacing_sha']
        src_head=torch.load(path,map_location='cpu',weights_only=True)
        assert sel['spacing_code']==src_head['source']
        torch.set_num_threads(1)
        z=sp.data()
        head,op,audit,_=sp.learn(z,np.ones(len(z['id']),bool),src_head['scale'],src_head['smooth'])
        assert all(torch.equal(v,src_head['head'][k])for k,v in head.state_dict().items())
        net.spacing_light_readout.net.load_state_dict(head.state_dict(),strict=True)
        aux=dict(spacing_adam=op.state_dict(),spacing_audit=audit)
        torch.set_num_threads(3)
    changed=[k for k,v in net.state_dict().items()if not torch.equal(v,orig[k])]
    assert changed and all((k in trained or (sel['spacing_fit'] and k.startswith('spacing_light_readout.net.')))and torch.isfinite(net.state_dict()[k]).all()for k in changed)
    assert parent_check(obj,meta['manifest']) and native==optimizer_state_hashes(obj)
    assert not any('defense_roll_readout' in k for k in changed)
    TRAIN.mkdir(exist_ok=True)
    cal=reg.FOLDER/'checkpoint/calibration48.json'
    (TRAIN/'calibration48.json').write_bytes(cal.read_bytes())
    state=TRAIN/'state.pt'
    with state.open('xb') as f:
        torch.save(dict(policy=net.state_dict(),names=list(trained),adam=opt.state_dict(),
             cpu_rng=torch.get_rng_state(),step=sel['steps'],**aux),f)
    result=dict(policy=V,parent=BASE,parent_branch=spec,seed=SEED,source=spec['checkpoint_sha256'],
        dataset=sel['dataset'],fit=sha(__file__),driver=sha(T/'train50.py'),inputs=sha(T/'inputs50.py'),
        cross_sha=sel['cross_sha'],selection_sha=sha(T/'selection.json'),latest=sel['latest'],setting=sel['mode'],
        spacing_fit=sel['spacing_fit'],spacing_code=sel['spacing_code'],spacing_kind=sel['spacing'],
        spacing_refit_equal=sel['spacing_fit'],spacing_games=216 if sel['spacing_fit'] else 0,
        local_gamma=LOCAL_GAMMA,host_lambda=obj.gae_lambda,human_lambda=1.,gamma=obj.gamma,
        calibration48_sha=sha(cal),calibration48_code=sha(reg.CALIBRATION_CODE),calibration48=read(cal),
        physical_mapper=attestation(),jump_branch_frozen=True,jump_weights_sha256=spec['jump_weights_sha256'],
        source_stats=info,physical_only=True,extra_labels=0,extra_rules=0,ppo_updates=0,full_game_count=GAMES,
        steps=sel['steps'],rate=sel['rate'],parameters=changed,optimizer='separate offline Adam, original optimizer unchanged',
        method='Offline paired policy refinement with historical signed returns, temporal exposure correction and screened human motion contrasts'+(' plus cross-game light timing calibration' if sel['spacing_fit'] else ''),
        human_mass=METHODS[sel['mode']][1],human_latest_fraction=.1,motion_fraction=.12,
        context_mix=METHODS[sel['mode']][0],state=sha(state),history=history,
        samples={r:sum(len(d['a'])for d in ds if d['side']==r)for r in ROLES},
        effective_train_counts={r:sum(int(np.count_nonzero(d['weight']))for d in ds if d['side']==r)for r in ROLES})
    assert all(result['samples'][k]==sum(e[k]['n'] for e in arch['episodes'] if k in e)for k in ROLES)
    write(TRAIN/'fit.json',result)
    print('updated',result['samples'],changed,flush=True)
if __name__=='__main__':run()
