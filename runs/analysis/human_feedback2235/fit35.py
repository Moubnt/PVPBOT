"""V2235 single full fit, after grouped development comparisons."""
from train35 import *

def run(train=False,wait=False):
    if train:
        assert not any((TRAIN / f).exists() for f in ('state.pt', 'fit.json', 'drift.json', 'sealed'))
    batch_digest=sha(T/'batch.json')
    base,meta,stream,info,spec=init()
    if wait:
        import time
        until=time.monotonic()+600
        while not (T/'selection.json').exists() and time.monotonic()<until:
            time.sleep(1)
    assert batch_digest==sha(T/'batch.json')
    sel=read(T/'selection.json')
    cross=read(T/'cross.json')
    steps,fraction=sel['steps'],sel['fraction']
    assert sha(T/'cross.json')==sel['cross_sha'] and cross['code']==sha(T/'train35.py')
    assert cross['dataset']==sha(T/'batch.json') and sha(T/'base35.py')==sel['base_code']
    assert len(cross['rows'])==72 and steps==1 and sel['mode'] in SETTINGS
    assert (fraction,sel['center'])==SETTINGS[sel['mode']]
    net=base.policy
    sizes={role: sum(len(d['a']) for d in stream if d['side']==role) for role in ROLES}
    weights(stream,fraction,sel['center'])
    if not train:
        return
    originals={k:p.detach().clone() for k,p in net.state_dict().items()}
    native=optimizer_state_hashes(base)
    trained,opt,evidence=update(net,stream,steps)
    assert native == optimizer_state_hashes(base)
    metrics = diagnostics(net, stream)
    assert parent_check(base, meta['manifest'])
    changed = [k for k, x in net.state_dict().items() if not torch.equal(x, originals[k])]
    assert changed and all(k in trained and torch.isfinite(trained[k]).all() for k in changed)
    assert lineage() == spec and len(info) == GAMES * len(ROLES)
    TRAIN.mkdir(exist_ok=True)
    state = TRAIN / 'state.pt'
    with state.open('xb') as f:
        torch.save(dict(policy=net.state_dict(), names=list(trained), adam=opt.state_dict(),
                        cpu_rng=torch.get_rng_state(), step=steps), f)
    result = dict(policy=V, parent=BASE, parent_branch=spec, source=spec['checkpoint_sha256'],
        dataset=sha(T / 'batch.json'), fit=sha(__file__), seed=SEED, driver=cross['code'], base_code=sel['base_code'],
        cross_sha=sel['cross_sha'],selection_sha=sha(T/'selection.json'),local_fraction=fraction, within_episode=sel['center'], setting=sel['mode'],
        local_gamma=LOCAL_GAMMA,local_estimator='SB3 GAE lambda 1, net HP on both sides, tactical rows, no duplicated rewards', source_stats=info,
        method='full-game paired offline update, bounded importance actor gradient and return-weighted human regression',
        actor_per_step_ratio=[.8, 1.2], local_clip=[.9, 1.1], gamma=base.gamma,
        host_lambda=base.gae_lambda, human_lambda=1., rate=RATE, steps=steps,
        human_reward='POV health deltas / 2612 plus result. No imputed automaton costs or human sampling probabilities.',
        human_fit='exp(clip(standardized full return minus fixed value,-2,2)), V2231 physical labels only, plus configured local component.',
        host_fit='Logged costs and rewards, SB3 GAE. Verify likelihood against V2234. Clipped ratio plus configured local component.',
        original_method=sha(OLD / 'fit31.py'), physical_mapper=attestation(),
        jump_weights_sha256=spec['jump_weights_sha256'], jump_branch_frozen=True,
        full_game_count=GAMES, physical_only=True, extra_labels=0, extra_rules=0, ppo_updates=0,
        weights='Same game and side factors before reward weighting. Absolute mass 1/2 per role.',
        parameters=changed, optimizer='offline torch.optim.Adam with separate state, native optimizer untouched',
        history=evidence, metrics=metrics, state=sha(state), samples=sizes)
    write(TRAIN / 'fit.json', result)
    print('in-sample only', metrics['summary'], flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--train', action='store_true', help='perform the offline candidate update')
    run(cli.parse_args().train)
