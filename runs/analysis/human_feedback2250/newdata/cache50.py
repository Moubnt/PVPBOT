"""Read immutable paired combat caches. No CLI, model imports, control or training."""
from pathlib import Path
from hashlib import file_digest
import json
import numpy as np

T=Path(__file__).resolve().parent
ROOT=T.parents[3]
ROLES=('host','human')
VERSIONS=(2249,2241,2241,2249)
BASE=2249

def sha(path):
    with Path(path).open('rb') as f:
        return file_digest(f,'sha256').hexdigest()

def read(path):
    return json.loads(Path(path).read_bytes())

def validate_card(card):
    if not __debug__:
        raise RuntimeError('Cache verification requires assertions')
    assert card['base_version']==BASE and card['reader_sha']==sha(__file__)
    assert not any(card[k] for k in ('training','old_ppo_replays','manual_examples','projection'))
    assert card['player_lambda']==1. and card['builder']==sha(T/'batch50.py')
    assert card['processor']==sha(T/'assemble50.py') and card['source_check']==sha(T/'data50.py')
    assert card['filter_sha']==card['whitelist_sha']['human']==sha(T/'mirror/whitelist.json')
    assert card['whitelist_sha']['host']==sha(T/'mirror/host_whitelist.json')
    for path,digest in card['bindings'].items():
        assert sha(ROOT/path)==digest,path
    assert len(card['episodes'])==len({ep['episode']for ep in card['episodes']})==12
    summary=read(T.parents[1]/'human_feedback2249/match12/summary.json')
    plan=read(T.parents[1]/'human_feedback2249/review/trial_plan.json')
    for i,(ep,r) in enumerate(zip(card['episodes'],summary['rows'],strict=True)):
        b=i//3
        block=plan['blocks'][b]
        assert ep['version']==VERSIONS[b]==r['version']==block['version']
        assert ep['group']==block['tag']==f"cmp{ep['version']}_block{b+1}"
        assert ep['block']==r['block']==b+1 and ep['round_id']==r['game']==i+1 and ep['local']==i%3+1
        assert ep['episode']==r['episode_id'] and ep['result']==r['outcome']
        assert (ep['dealt'],ep['taken'])==(r['damage_dealt'],r['damage_taken'])
        source=card['sources'][ep['group']]
        assert source['version']==ep['version'] and source['profile']==block['manifest']
        h=ep['human']
        assert h['n']==h['legacy_verified_rows']<=h['physical_candidates']
        for side in ROLES:
            rec=ep[side]
            assert rec['whitelist_sha']==card['whitelist_sha'][side]
            assert not rec['partial'] and rec['side']==side
            dealt,taken=(ep['dealt'],ep['taken']) if side=='host' else (ep['taken'],ep['dealt'])
            assert rec['net_hp']==dealt-taken
            assert sum(x for _,k,x,_ in rec['damage'] if k=='own')==taken
            assert sum(x for _,k,x,_ in rec['damage'] if k=='opponent')==dealt

def load_sample(e, side):
    if not __debug__:raise RuntimeError('Cache verification requires assertions')
    audit = e[side]
    path = (T / 'batches' / audit['name']).resolve()
    assert path.parent == (T / 'batches').resolve() and sha(path) == audit['sha']
    assert audit['side'] == side
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in ('x', 'a', 'm', 'j', 'adv', 'r', 'seq', 'mass', 'parent_mass', 'partial', 'net_hp')}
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
    whitelist=T/'mirror'/('whitelist.json' if side=='human' else 'host_whitelist.json')
    assert sha(whitelist)==audit['whitelist_sha']
    assert np.array_equal(d['seq'][d['j']],read(whitelist)[e['group']][str(e['local'])])
    assert d['net_hp'].shape==d['seq'].shape and d['net_hp'].dtype==np.int64
    assert int(d['net_hp'].sum())==audit['net_hp']
    calculated=np.zeros_like(d['net_hp'])
    for end,who,damage,source in audit['damage']:
        j=int(np.searchsorted(d['seq'],end))-1
        assert 0<=j<len(d['seq']) and who in ('own','opponent')
        calculated[j]+=damage if who=='opponent' else -damage
    assert np.array_equal(calculated,d['net_hp'])
    d.update(side=side, game=e['local'], group=e['group'], version=e['version'],
             episode=e['episode'], round_id=e['round_id'], block=e['block'])
    d['A'] = d['adv'][d['j']].astype('float64')
    return d


def dataset():
    card=read(T/'pool.json')
    validate_card(card)
    return [load_sample(ep,side)for ep in card['episodes']for side in ROLES]
