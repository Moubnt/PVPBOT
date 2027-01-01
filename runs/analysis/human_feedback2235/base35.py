"""Offline paired update for the frozen V2234 core. No live I/O or publication.

By default verify inputs and the two behavior distributions without a weight
update. Only --train creates an offline candidate in trial01.
"""
from pathlib import Path
import argparse
import math
import sys

T = Path(__file__).resolve().parent
BUILD = T / 'build'
sys.path.insert(0, str(BUILD))
from data35 import src, bind, attestation, tag, trial, VERSIONS, sha, read, write, torch, np
from runs.analysis.human_feedback2231 import branch
from runs.analysis.human_feedback2234.registry34 import verified_model as parent_check
from fit31 import BATCH, RATE, STEPS, params, chunks
from pvpbot2.model_migration import optimizer_state_hashes

TRAIN = T / 'trial01'
H, C, OLD = src.H, src.C, src.T
BASE, V, SEED = 2234, 2235, 2235
ROLES = ('host', 'human')
GAMES = 12


def runtime():
    if not __debug__:
        raise RuntimeError('run with assertions enabled')
    src.psutil.Process().cpu_affinity(list(range(12, 20)))
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)


def lineage():
    spec = bind.identity(BASE, True)
    jump, _ = branch.checked()
    assert spec['branch'] == 'V2234' and spec['jump_weights_sha256'] == jump['weights']
    prev=H/'v2234'
    assert spec['checkpoint_sha256'] == sha(prev/'checkpoint/manifest.json') and not spec['learning']
    assert spec['guard_sha256']==sha(prev/'guard.json') and spec['turn_sha256']==sha(prev/'turn.json')
    assert spec['components_sha256']==sha(prev/'components.json')
    assert sha(OLD / 'fit31.py') == read(OLD / 'update/fit.json')['fit']
    assert (STEPS, RATE, BATCH) == (3, 0.000018, 192)
    return spec


def validate_card(card):
    assertions = attestation()
    assert card['builder'] == sha(BUILD / 'batch35.py')
    assert card['estimator'] == sha(C / 'returns26.py')
    assert card['source_check'] == sha(BUILD / 'data35.py')
    assert card['snapshot'] == {p.name: sha(p) for p in (BUILD / 'snapshot').glob('*.py')}
    assert card['physical_program'] == assertions and card['base_version'] == BASE
    assert card['projection'] is False and card['manual_examples'] is False
    assert not card['training'] and card['old_ppo_replays'] == 0
    assert not card.get('mapper') and not card.get('evidence')
    episodes = card['episodes']
    assert len(episodes) == len({e['episode'] for e in episodes}) == GAMES
    source = {}
    for v in VERSIONS:
        _, eps = trial(v)
        assert card['sources'][str(v)]['profile'] == bind.actor(v)[1]
        for local, ep in enumerate(eps, 1):
            source[tag(v), local] = ep
    assert { (e['group'], e['local']) for e in episodes } == set(source)
    for e in episodes:
        ep = source[e['group'], e['local']]
        assert e['episode'] == ep['episode_id'] and e['version'] == ep['policy_version']
        assert e['result'] == ep['outcome']
        assert (e['dealt'], e['taken']) == (ep['damage_dealt'], ep['damage_taken'])
        assert e['human']['legacy_verified_rows'] == e['human']['n']
    return assertions


def load_sample(e, side):
    audit = e[side]
    path = (T / 'batches' / audit['name']).resolve()
    assert path.parent == (T / 'batches').resolve() and sha(path) == audit['sha']
    assert audit['side'] == side
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in ('x', 'a', 'm', 'j', 'adv', 'r', 'seq', 'mass', 'parent_mass', 'partial')}
        if side == 'host':
            d['logged_lp'] = z['logged_lp']
        else:
            assert 'logged_lp' not in z and not d['parent_mass'].any()
    n = len(d['a'])
    assert n == audit['n'] and n > 0
    assert d['x'].shape == (n, 8822) and d['m'].shape == (n, 28)
    assert d['a'].shape == (n, 3) and d['a'].dtype == np.int64
    assert d['m'].dtype == bool and np.isfinite(d['x']).all()
    assert d['partial'].shape == (n,) and not d['partial'].any()
    assert not (d['a'][:, 2] == 12).any()
    assert ((d['a'] >= 0) & (d['a'] < [9, 3, 16])).all()
    assert d['m'][np.arange(n)[:, None], d['a'] + [0, 9, 12]].all()
    assert d['j'].shape == (n,) and np.all(np.diff(d['j']) > 0)
    assert 0 <= d['j'][0] and d['j'][-1] < len(d['seq'])
    assert d['adv'].shape == d['seq'].shape == d['r'].shape == (audit['steps'],)
    assert np.isfinite(d['adv']).all() and np.isfinite(d['r']).all()
    assert np.all(np.diff(d['seq']) > 0)
    assert abs(float(d['r'].sum(dtype=float)) - audit['total']) < 1e-5
    for mass in (d['mass'], d['parent_mass']):
        assert mass.shape == (n,) and ((mass >= 0) & (mass < 1)).all()
    assert np.array_equal(d['m'][:, 24], d['mass'] > 0)
    if side == 'host':
        assert d['logged_lp'].shape == (n,) and np.isfinite(d['logged_lp']).all()
        if e['version'] == BASE:
            assert np.array_equal(d['parent_mass'], d['mass'])
        assert np.all(d['parent_mass'] <= d['mass'] + 1e-8)
    else:
        assert not d['mass'].any() and not (d['a'][:, 2] == 10).any()
    # The parent adapter supplies jump mass separately from the ground core.
    # The source mask on disk is untouched.
    d['m'][:, 24] = False
    d.update(side=side, game=e['local'], group=e['group'], version=e['version'])
    d['A'] = d['adv'][d['j']].astype('float64')
    return d


def dataset():
    card = read(T / 'batch.json')
    validate_card(card)
    return [load_sample(e, k) for e in card['episodes'] for k in ROLES]


def score(net, x, a, m, mass):
    lp = net.get_distribution(x, action_masks=m).log_prob(a).double()
    return lp + torch.log1p(-torch.from_numpy(mass).double())


@torch.no_grad()
def evaluate(net, d, field='parent_mass'):
    result = []
    for ix, x, a, m in chunks(d):
        lp = score(net, x, a, m, d[field][ix])
        assert torch.isfinite(lp).all() and (lp > -1e5).all()
        result.append(lp.numpy().copy())
    return np.concatenate(result)


def configure(parent, stream):
    # Same weighting as fit31. As in fit30, behavior and target may differ.
    info = []
    for role in ROLES:
        data = [d for d in stream if d['side'] == role]
        assert len(data)*2 == len(stream)
        mu = np.mean([d['A'].mean() for d in data])
        sd = math.sqrt(np.mean([((d['A'] - mu) ** 2).mean() for d in data]))
        assert sd > 0
        for d in data:
            if 'ref' not in d: d['ref']=evaluate(parent,d)
            ref=d['ref']
            z = (d['A'] - mu) / sd
            rec = dict(role=role, version=d['version'], group=d['group'], game=d['game'],
                       observations=len(ref), mean_A=float(mu), std_A=sd)
            if role == 'host':
                assert d['version']==BASE
                behavior = ref
                error = abs(np.expm1(behavior - d['logged_lp'])).max()
                assert error < .0013, (d['group'], d['game'], error)
                ratio = np.exp(ref - d['logged_lp'])
                assert np.isfinite(ratio).all() and ratio.min() > 0
                rec.update(max_behavior_error=float(error), ratio_min=float(ratio.min()),
                           ratio_max=float(ratio.max()), ratio_clipped=int((abs(ratio-1) > .2).sum()),
                           ess=float(ratio.sum() ** 2 / (ratio ** 2).sum()),
                           behavior_mixture=int((d['mass'] > 0).sum()),
                           target_mixture=int((d['parent_mass'] > 0).sum()))
                d['weight'] = np.clip(z, -3., 3.) * np.clip(ratio, .8, 1.2)
            else:
                d['weight'] = np.exp(np.clip(z, -2., 2.))
            info.append(rec)
        scale = np.mean([np.mean(abs(d['weight'])) for d in data])
        assert scale > 0
        for d in data:
            d['weight'] /= scale * len(d['a']) * len(stream)
        assert abs(sum(np.abs(d['weight']).sum() for d in data) - .5) < 1e-10
    return info


def diagnostics(net, stream):
    games = []
    for d in stream:
        diff = evaluate(net, d) - d['ref']
        games.append(dict(side=d['side'], game=d['game'], group=d['group'], version=d['version'],
                          weighted_gain=float(diff @ d['weight']),
                          mean_absolute_change=float(np.abs(diff).mean()),
                          max_absolute_change=float(np.abs(diff).max())))
    summary = {}
    for role in ROLES:
        records = [g for g in games if g['side'] == role]
        summary[role] = dict(gain=sum(g['weighted_gain'] for g in records),
                             abs_log_change=float(np.mean([g['mean_absolute_change'] for g in records])),
                             max_log_change=max(g['max_absolute_change'] for g in records))
    return dict(summary=summary, games=games)


