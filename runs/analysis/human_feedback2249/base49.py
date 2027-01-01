"""Offline paired update for the frozen V2248 core. No live I/O or publication.

By default verify inputs and the twelve behavior distributions without a weight
update. Only --train creates an offline candidate in trial01.
"""
from pathlib import Path
import argparse
import math
import sys

T = Path(__file__).resolve().parent
BUILD = T / 'build'
sys.path.insert(0, str(BUILD))
from data49 import src, bind, attestation, tag, trial, VERSIONS, sha, read, write, torch, np
from runs.analysis.human_feedback2231 import branch
from runs.analysis.human_feedback2248.registry48 import verified_model as parent_check
from fit31 import BATCH, RATE, STEPS, params, chunks
from pvpbot2.model_migration import optimizer_state_hashes

TRAIN = T / 'trial01'
H, C, OLD = src.H, src.C, src.T
BASE, V, SEED = 2248, 2249, 2249
ROLES = ('host', 'human')
GAMES = 144


def runtime():
    if not __debug__:
        raise RuntimeError('run with assertions enabled')
    src.psutil.Process().cpu_affinity(list(map(int,__import__("os").environ.get("P49_CPU","0,1,2,3,4,5,6,7").split(","))))
    from offline49 import offline_only
    offline_only()
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)


def lineage():
    spec = bind.identity(BASE, True)
    jump, _ = branch.checked()
    assert spec['branch'] == 'V2248' and spec['jump_weights_sha256'] == jump['weights']
    prev=H/'v2248'
    assert spec['checkpoint_sha256'] == sha(prev/'checkpoint/manifest.json') and not spec['learning']
    assert spec['guard_sha256']==sha(prev/'guard.json') and spec['turn_sha256']==sha(prev/'turn.json')
    assert spec['components_sha256']==sha(prev/'components.json')
    assert sha(OLD / 'fit31.py') == read(OLD / 'update/fit.json')['fit']
    assert (STEPS, RATE, BATCH) == (3, 0.000018, 192)
    return spec


def validate_card(card):
    proof=attestation()
    assert card['builder']==sha(BUILD/'batch49.py') and card['source_check']==sha(BUILD/'data49.py')
    assert card['physical_program']==proof and card['base_version']==BASE
    assert not card['projection'] and not card['manual_examples'] and not card['old_ppo_replays'] and not card['training']
    assert card['snapshot']=={p.name:sha(p) for p in (BUILD/'snapshot').glob('*.py')}
    assert card['estimator']==sha(C/'returns26.py') and card['processor']==sha(T/'pool49.py')
    assert card['filter_sha']==sha(T/'mirror/whitelist.json')
    W=read(T/'mirror/whitelist.json')
    eps=card['episodes']
    assert len(eps)==len(set(e['episode']for e in eps))
    assert {(e['version'],e['local']) for e in eps if 'host' in e}=={(v,i)for v in [2237,2238,2239,2240,2241,2242,2243,2244,2245,2246,2247,2248]for i in range(1,13)}
    assert sum('host'in e for e in eps)==GAMES
    for v,f in card['sources'].items():
        assert sha(T.parent/f['batch'])==f['batch_sha']
    for e in eps:
        if 'human'in e:
            h=e['human']
            assert h['legacy_verified_rows']==h['n']==len(W[e['group']][str(e['local'])]) and not h['partial']
    return proof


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
    if side=='human':
        assert np.array_equal(d['seq'][d['j']], sorted(read(T/'mirror/whitelist.json')[e['group']][str(e['local'])]))
    d.update(side=side, game=e['local'], group=e['group'], version=e['version'])
    d['A'] = d['adv'][d['j']].astype('float64')
    return d


def dataset(file='batch.json'):
    card = read(T / file)
    validate_card(card)
    return [load_sample(e, k) for e in card['episodes'] for k in ROLES if k in e]


def score(net,x,a,m,mass,human=False):
    q=net.get_distribution(x,action_masks=m)
    if human and not (a[:,2]!=0).any():
        return (q.base.distributions[0].log_prob(a[:,0])+q.base.distributions[1].log_prob(a[:,1])).double()
    lp=q.log_prob(a).double()
    if human:
        move=(q.base.distributions[0].log_prob(a[:,0])+q.base.distributions[1].log_prob(a[:,1])).double()
        return torch.where(a[:,2]==0,move,lp)
    return lp+torch.log1p(-torch.from_numpy(mass).double())

@torch.no_grad()
def evaluate(net,d,field='parent_mass'):
    result=[]
    for ix,x,a,m in chunks(d):
        lp=score(net,x,a,m,d[field][ix],d['side']=='human')
        assert torch.isfinite(lp).all() and (lp > -1e5).all()
        result.append(lp.numpy().copy())
    return np.concatenate(result)

@torch.no_grad()
def configure(parent,stream):
    info=[]
    for d in stream:
        ref=evaluate(parent,d)
        d['ref']=ref
        rec=dict(role=d['side'],group=d['group'],version=d['version'],game=d['game'],observations=len(ref))
        if d['side']=='host':
            # For older policies, recompute log probabilities under that behavior policy
            # separately. The common training reference is always 2248.
            actual=ref if d['version']==BASE else evaluate(other[d['version']],d)
            diff=np.abs(np.expm1(actual-d['logged_lp']))
            assert diff.max()<.0013,(rec,float(diff.max()))
            q=np.exp(ref-d['logged_lp'])
            assert np.isfinite(q).all() and q.min()>0
            rec.update(max_behavior_error=float(diff.max()),min_ratio=float(q.min()),max_ratio=float(q.max()),
                       ess=float(q.sum()**2/(q**2).sum()),clipped=int((abs(q-1)>.2).sum()))
        info.append(rec)
    return info

def behavior():
    global other
    from runs.analysis.human_feedback2237.registry37 import verified_model as check37
    from runs.analysis.human_feedback2238.registry38 import verified_model as check38
    from runs.analysis.human_feedback2239.registry39 import verified_model as check39
    from runs.analysis.human_feedback2240.registry40 import verified_model as check40
    from runs.analysis.human_feedback2243.registry43 import verified_model as check43
    from runs.analysis.human_feedback2244.registry44 import verified_model as check44
    other={}
    from runs.analysis.human_feedback2247.registry47 import verified_model as check47
    from runs.analysis.human_feedback2242.registry42 import verified_model as check42
    from runs.analysis.human_feedback2241.registry41 import verified_model as check41
    from runs.analysis.human_feedback2245.registry45 import verified_model as check45
    from runs.analysis.human_feedback2246.registry46 import verified_model as check46
    for v,check in [(2237,check37),(2238,check38),(2239,check39),(2240,check40),(2241,check41),(2242,check42),(2243,check43),(2244,check44),(2245,check45),(2246,check46),(2247,check47)]:
        temp,meta,_=src.get(v)
        assert check(temp,meta['manifest'])
        other[v]=temp.policy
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


