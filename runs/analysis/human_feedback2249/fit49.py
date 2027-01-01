"""V2249 single full fit, after grouped development comparisons."""
from robust49 import *

def run(train=False,wait=False):
    if train:
        assert not any((TRAIN / f).exists() for f in ('state.pt', 'fit.json', 'drift.json', 'sealed'))
    batch_digest=sha(T/'batch.json')
    base,meta,stream,info,spec=init(True)
    if wait:
        import time
        until=time.monotonic()+600
        while not (T/'selection.json').exists() and time.monotonic()<until:
            time.sleep(1)
    assert batch_digest==sha(T/'batch.json')
    sel=read(T/'selection.json')
    cross=read(T/'cross.json')
    steps,fraction=sel['steps'],sel['fraction']
    assert sha(T/'cross.json')==sel['cross_sha'] and cross['code']==sha(T/'train49.py')
    assert cross['dataset']==sha(T/'batch.json') and sha(T/'base49.py')==sel['base_code']
    assert cross['credit_sha']==sha(T/'credit49.py') and cross['robust_sha']==sha(T/'robust49.py')
    assert sel['mode'] in CAND and sel['mode']!='no_aux' and 1<=steps<=3
    config(sel['mode'])
    assert CAND[sel['mode']]==read(T/'batch.json')['history']
    net=base.policy
    setup(net,stream)
    sizes={role:sum(len(d['a']) for d in stream if d['side']==role) for role in ROLES}
    if not train:
        return
    originals={k:p.detach().clone() for k,p in net.state_dict().items()}
    native=optimizer_state_hashes(base)
    trained,opt,evidence=split_update(net,stream,sel['mode'],steps)
    assert native == optimizer_state_hashes(base)
    import importlib
    assert all(sha(T/k)==v for k,v in sel['helpers'].items())
    cal=importlib.import_module(sel['trainer'][:-3])
    assert sha(T/sel['trainer'])==sel['calibration_code'] and sha(T/'space.json')==sel['evidence']
    torch.set_num_threads(1)
    local,audit=cal.fit(cal.inputs(),net.spacing_light_readout.net,2,sel['calibration'],sel['epochs'])
    source=T/'development'/f"local_2_{sel['calibration']}.pt"
    assert sha(source)==sel['reproduction']
    cached=torch.load(source,map_location='cpu',weights_only=True)
    assert all(torch.equal(v,cached['head'][k])for k,v in net.spacing_light_readout.net.state_dict().items())
    import roll49
    assert sel['roll_code']==sha(T/'roll49.py') and sel['roll_evidence']==sha(T/'window.json')
    source_roll=T/'development'/f"roll_2_{sel['roll']}.pt"
    assert sha(source_roll)==sel['roll_reproduction']
    pre_roll=torch.load(source_roll,map_location='cpu',weights_only=True)
    assert pre_roll['source']==sel['roll_code'] and cached['source']==sel['calibration_code']
    assert torch.equal(net.defense_roll_readout.feature_indices,net.spacing_light_readout.indices[:32])
    assert torch.equal(net.defense_roll_readout.feature_multipliers,net.spacing_light_readout.scales[:32])
    roller,roll_audit=roll49.learn(cal.inputs(),net.defense_roll_readout.net,2,sel['roll'],sel['roll_steps'])
    assert all(torch.equal(v,pre_roll['head'][k])for k,v in net.defense_roll_readout.net.state_dict().items())
    roll_names=[k for k,_ in net.named_parameters()if k.startswith('defense_roll_readout.net.')]
    assert len(roll_names)==4 and not set(roll_names).intersection(trained)
    local_names=[k for k,_ in net.named_parameters()if k.startswith('spacing_light_readout.net.')]
    assert len(local_names)==4 and not set(local_names).intersection(trained)
    torch.set_num_threads(3)
    from runs.analysis.human_feedback2248.calibration48 import attach
    final=read(H/'v2248/checkpoint/calibration48.json')
    assert final==read(T.parent/'human_feedback2248/trial01/calibration48.json')
    attach(net,final)
    metrics = diagnostics(net, stream)
    assert parent_check(base, meta['manifest'])
    changed = [k for k, x in net.state_dict().items() if not torch.equal(x, originals[k])]
    assert changed and all((k in trained or k in local_names or k in roll_names) and torch.isfinite(net.state_dict()[k]).all() for k in changed)
    assert lineage() == spec and len(info)==len(stream) and sum(r['role']=='host'for r in info)==GAMES
    TRAIN.mkdir(exist_ok=True)
    write(TRAIN/'calibration48.json', final)
    state = TRAIN / 'state.pt'
    with state.open('xb') as f:
        torch.save(dict(policy=net.state_dict(), names=list(trained), adam=opt.state_dict(),local_names=local_names,local_adam=local.state_dict(),roll_names=roll_names,roll_adam=roller.state_dict(),
                        cpu_rng=torch.get_rng_state(), step=steps), f)
    result = dict(policy=V, calibration48_code=sha(T/'../human_feedback2248/calibration48.py'), calibration48_sha=sha(TRAIN/'calibration48.json'),
        calibration48_inherited=2248, calibration48=final, parent=BASE, parent_branch=spec, source=spec['checkpoint_sha256'],
        dataset=sha(T / 'batch.json'), fit=sha(__file__), seed=SEED, driver=cross['code'], base_code=sel['base_code'],
        cross_sha=sel['cross_sha'],selection_sha=sha(T/'selection.json'),local_fraction=fraction,filter_sha=sha(T/'mirror/whitelist.json'),credit_sha=sha(T/'credit49.py'),robust_sha=sha(T/'robust49.py'),history_share=CAND[sel['mode']], within_episode=True, setting=sel['mode'],
        local_gamma=LOCAL_GAMMA,local_estimator='SB3 GAE lambda 1, net HP on both sides, tactical rows and conditional movement, no duplicated rewards', source_stats=info,
        local_trainer=sel['trainer'],local_kind=sel['calibration'],local_steps=sel['epochs'],local_audit=audit,local_code=sel['calibration_code'],local_games=216,local_evidence=sel['evidence'],local_refit_equal=True,
        roll_kind=sel['roll'],roll_code=sel['roll_code'],roll_steps=sel['roll_steps'],roll_evidence=sel['roll_evidence'],roll_refit_equal=True,roll_audit=roll_audit,
        method='unchanged V2248 reset calibration, return-based adjustment of existing light and roll heads plus paired offline update with conditional tactical credit and a screened human contrastive auxiliary',
        actor_per_step_ratio=[.8, 1.2], local_clip=[.9, 1.1], gamma=base.gamma,
        host_lambda=base.gae_lambda, human_lambda=1., rate=float(opt.param_groups[0]['lr']), steps=steps,
        human_reward='POV health deltas / 2612 plus result. No imputed automaton costs or human sampling probabilities.',
        human_fit='Motion-only pre-roll base direction and sprint contrast within the same action. Actual attacks/rolls have verified trajectory witnesses. No cloned wait tactic.',
        host_fit='Logged costs and rewards, SB3 GAE. Actual likelihood verified against all twelve behavior policies. Importance corrected to V2248, separate tactic credit given movement and sprint.',
        original_method=sha(OLD / 'fit31.py'), physical_mapper=attestation(),
        jump_weights_sha256=spec['jump_weights_sha256'], jump_branch_frozen=True,
        full_game_count=GAMES, physical_only=True, extra_labels=0, extra_rules=0, ppo_updates=0,
        motion_fraction=.12,weights='Host 95.5%, equal motion mass across V2237–2248 and time-cluster correction. '+('Tactical weight split 50/50 between the last three and earlier nine.' if sel['mode']=='recent' else 'Equal tactical mass by version.')+' Matched human samples 4.5%, one mass per movement streak before return contrast.',
        parameters=changed, optimizer='offline torch.optim.Adam with separate state, native optimizer untouched',
        effective_train_counts={r:sum(int(np.count_nonzero(d['weight']))for d in stream if d['side']==r)for r in ROLES},history=evidence, metrics=metrics, state=sha(state), samples=sizes)
    write(TRAIN / 'fit.json', result)
    print('in-sample only', metrics['summary'], flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--train', action='store_true', help='perform the offline candidate update')
    cli.add_argument('--wait-selection',action='store_true',help='Read verified data first, require the completed selection before fitting')
    args=cli.parse_args()
    run(args.train,args.wait_selection)
