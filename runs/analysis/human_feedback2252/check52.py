"""Compare frozen ground policies on the same legal choices. No weight updates."""
from fit52 import (
    BASE, V, TRAIN, T, OLD, ROLES, GAMES, VERSIONS, src, params, optimizer_state_hashes,
    attestation, lineage, dataset, chunks, parent_check, runtime, read, write, sha, torch, np,
)
from check31 import joint


def load_update():
    fit = read(TRAIN / 'fit.json')
    assert fit['fit'] == sha(T / 'fit52.py') and fit['dataset'] == sha(T / 'batch.json')
    assert fit['parent_branch'] == lineage() and fit['source'] == fit['parent_branch']['checkpoint_sha256']
    assert fit['policy'] == V and fit['parent'] == BASE and fit['full_game_count'] == GAMES
    assert fit['physical_mapper'] == attestation() and fit['jump_branch_frozen']
    assert fit['state'] == sha(TRAIN / 'state.pt')
    state = torch.load(TRAIN / 'state.pt', map_location='cpu', weights_only=True)
    assert state['step'] == fit['steps']
    return state


def with_fixed_jump(joint_ground, mass):
    # Same V2231b stationary jump adapter on both sides of the comparison.
    # Human rows supply conditional ground masks, not a human jump likelihood.
    alpha = torch.from_numpy(mass).double()
    joint_ground *= 1. - alpha[:, None, None, None]
    joint_ground[:, 0, 0, 12] += alpha
    assert (joint_ground.sum((1, 2, 3)) - 1).abs().max() < 2e-5
    return joint_ground


@torch.no_grad()
def compare(pre, post, d):
    kls, tvs, tactics, directions = [], [], [], []
    for ind, x, a, m in chunks(d):
        p, q = [with_fixed_jump(joint(net, x, m, a), d['parent_mass'][ind]) for net in (pre, post)]
        assert torch.equal(pre.predict_values(x), post.predict_values(x))
        assert torch.equal(p > 0, q > 0)
        assert torch.equal(p[:, :, :, 12], q[:, :, :, 12])
        kls.append((p * (p.clamp_min(1e-40).log() - q.clamp_min(1e-40).log())).sum((1, 2, 3)))
        tvs.append(.5 * (q - p).abs().sum((1, 2, 3)))
        tactics.append(torch.stack([v.sum((1, 2)) for v in (p, q)], 1))
        directions.append(torch.stack([v.sum((2, 3)) for v in (p, q)], 1))
    return dict(kl=torch.cat(kls), tv=torch.cat(tvs), ta=torch.cat(tactics), dr=torch.cat(directions),
                m=torch.from_numpy(d['m']), version=d['version'], game=d['game'])


def summarize(groups):
    def cat(name):
        return torch.cat([g[name] for g in groups])
    kl, tv, ta, dr, m = map(cat, ('kl', 'tv', 'ta', 'dr', 'm'))
    assert all(torch.isfinite(z).all() for z in (kl, tv, ta, dr))
    assert torch.equal(ta[:, 0, 12], ta[:, 1, 12])
    def rates(mask, scores):
        p = scores[mask]
        return dict(rows=len(p), mean_prior=p[:, 0].mean().item() if len(p) else None,
                    mean_fitted=p[:, 1].mean().item() if len(p) else None)
    choices = m[:, 12:].sum(1) > 1
    move = m[:, :9].sum(1) > 1
    by = {key: rates(choices & m[:, 12 + i], ta[:, :, i])
          for key, i in [('roll', 1), ('light', 2), ('heavy', 3), ('guard_reset', 10)]}
    by['rear'] = rates(move, dr[:, :, [3, 6, 7]].sum(2))
    by['forward'] = rates(move, dr[:, :, 1])
    pp, qq = ta.sum(0)
    return dict(n=len(kl), mean_KL=float(kl.mean()), max_KL=float(kl.max()),
                mean_TV=float(tv.mean()), p95_TV=float(tv.quantile(.95)), max_TV=float(tv.max()),
                expected_baseline=pp.tolist(), expected_updated=qq.tolist(), rate_on_mask_rows=by,
                unchanged_support=True, same_values=True, fixed_jump=True)


@torch.no_grad()
def measure():
    runtime()
    dest = TRAIN / 'drift.json'
    assert not dest.exists()
    until=__import__('time').monotonic()+1200
    while not (TRAIN/'fit.json').exists():
        assert __import__('time').monotonic()<until
        __import__('time').sleep(2)
    saved = load_update()
    pre, meta, _ = src.get(BASE)
    post, _, _ = src.get(BASE)
    post.policy.load_state_dict(saved['policy'], strict=True)
    from runs.analysis.human_feedback2252.mix.calibration52 import attach
    assert sha(TRAIN/'calibration48.json')==read(TRAIN/'fit.json')['calibration48_sha']
    assert parent_check(pre, meta['manifest']) and parent_check(post, meta['manifest'])
    attached=attach(post.policy,read(TRAIN/'calibration48.json'))
    assert attached.effective['running_heavy_attack_mix']==read(TRAIN/'calibration48.json')['running_heavy_attack_mix']
    assert optimizer_state_hashes(pre) == optimizer_state_hashes(post)
    data = dataset()
    # Isolate the calibrated option from the fitted network, on the same 12 recent duels.
    from replay52 import stats as paired_stats,vector
    trusted=post.policy._guard_mix_prior
    fresh=[d for d in data if d['side']=='host' and d['version']==BASE]
    assert [d['idx']for d in fresh]==list(range(1,13))
    pri=[vector(pre.policy,d)for d in fresh]
    try:
        post.policy._guard_mix_prior=pre.policy._guard_mix_prior
        core=[vector(post.policy,d)for d in fresh]
    finally:
        post.policy._guard_mix_prior=trusted
    calibrated=[vector(post.policy,d)for d in fresh]
    source=[]
    for d,p0,p1,p2 in zip(fresh,pri,core,calibrated):
        for label,token in [('heavy',trusted.token),('rolling',trusted.roll_attack_token)]:
            pick=d['m'][:,22]&d['free_tactic']&(d['x'][:,trusted._self_idx]==token)
            if label=='rolling':assert np.allclose(p1[pick],p2[pick],atol=1e-6)
            for j in np.flatnonzero(pick):
                source.append(dict(source=label,game=int(d['idx']),seq=int(d['seq'][d['j'][j]]),base=float(p0[j,10]),updated=float(p1[j,10]),final=float(p2[j,10])))
        may_change=d['m'][:,22]&(d['x'][:,trusted._self_idx]==trusted.token)
        assert np.allclose(p1[~may_change],p2[~may_change],atol=1e-6)
    assert sum(e['source']=='heavy'for e in source)==30 and sum(e['source']=='rolling'for e in source)==54
    write(TRAIN/'ablation.json',dict(core=paired_stats(fresh,pri,core),final=paired_stats(fresh,pri,calibrated),
        source=source,scope='In-sample diagnostic, same observations, conditional actions only.'))
    out, by_version = {}, {}
    for role in ROLES:
        records = [compare(pre.policy, post.policy, d) for d in data if d['side'] == role]
        ds=[d for d in data if d['side']==role]
        np.savez_compressed(TRAIN/f'{role}_pairs.npz',
            seq=np.concatenate([d['seq'][d['j']] for d in ds]),
            version=np.concatenate([np.full(len(d['a']),d['version']) for d in ds]),
            group=np.concatenate([np.full(len(d['a']),d['group']) for d in ds]),
            game=np.concatenate([np.full(len(d['a']),d['game']) for d in ds]),
            ta=torch.cat([a['ta'] for a in records]).numpy(),
            tv=torch.cat([a['tv'] for a in records]).numpy(),
            a=np.concatenate([d['a'] for d in ds]), m=np.concatenate([d['m'] for d in ds]))
        out[role] = summarize(records)
        by_version[role] = {str(v): summarize([r for r in records if r['version'] == v]) for v in sorted({r['version']for r in records})}
        print(role, out[role]['n'], 'KL', out[role]['mean_KL'], 'TV', out[role]['mean_TV'], flush=True)
    fit = read(TRAIN / 'fit.json')
    assert all(out[role]['n'] == fit['samples'][role] for role in ROLES)
    write(dest, dict(result=out, by_version=by_version, fit=sha(TRAIN / 'fit.json'),
                     script=sha(__file__), joint=sha(OLD / 'check31.py'),
                     scope='In-sample ground decision replay. Host includes frozen V2231b adapter mass. '
                           'Human labels are conditional on the recorded ground mask. Adjacent observations '
                           'are not independent attacks. No new directional module or match outcomes measured.'))


if __name__ == '__main__':
    measure()
