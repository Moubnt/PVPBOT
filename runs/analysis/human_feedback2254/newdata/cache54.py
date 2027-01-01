"""Read immutable paired combat caches. No CLI, model imports, control or training."""
from pathlib import Path
from hashlib import file_digest
import json
import numpy as np

T=Path(__file__).resolve().parent
ROOT=T.parents[3]
ROLES=('host','human')
VERSIONS=(2253,2253)
BASE=2253
TAGS=('next_v2253_01','next_v2253_02')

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
    assert card['player_lambda']==1. and card['builder']==sha(T/'batch54.py')
    assert card['processor']==sha(T/'assemble54.py') and card['source_check']==sha(T/'data54.py')
    assert card['filter_sha']==card['whitelist_sha']['human']==sha(T/'mirror/whitelist.json')
    assert card['whitelist_sha']['host']==sha(T/'mirror/host_whitelist.json')
    for path,digest in card['bindings'].items():
        assert sha(ROOT/path)==digest,path
    assert len(card['episodes'])==len({ep['episode']for ep in card['episodes']})==12
    for bi,TAG in enumerate(TAGS):
        log=ROOT/'runs/live'/f'human_restart_v{BASE}_{TAG}'
        pr=ROOT/'runs/analysis/human_restart/human'/TAG
        result=read(pr/'result.json')
        proof=card['sources'][TAG]
        assert result['source']['weights_version']==BASE and result['updates']==0
        assert proof['trial']=={k:sha(pr/k) for k in ('plan.json','result.json','release.json')}
        eps=[json.loads(s) for s in (log/'episodes.jsonl').read_bytes().splitlines() if s.strip()]
        assert sha(log/'episodes.jsonl')==proof['files']['episodes.jsonl']
        assert not proof['post_terminal_excluded']
        for i,(ep,r) in enumerate(zip(card['episodes'][6*bi:6*bi+6],eps,strict=True)):
            assert ep['version']==VERSIONS[0]==r['policy_version']==BASE
            assert ep['group']==TAG and r['terminal'] and not r['truncated']
            assert ep['block']==bi+1 and ep['round_id']==bi*6+i+1 and ep['local']==i+1
            assert ep['episode']==r['episode_id']==result['run_id']+':D_pvp:'+str(i+1)
            assert ep['result']==r['outcome']==result['outcomes'][i]
            split=None
            assert not proof.get('paired_correction')
            assert (ep['dealt'],ep['taken'])==(r['damage_dealt']+(split['damage'] if split else 0),r['damage_taken'])
            assert proof['version']==ep['version'] and proof['profile']==result['source']['checkpoint_sha256']
            if 'human' in ep:
                h=ep['human']
                assert 0<h['n']==h['legacy_verified_rows']<=h['physical_candidates']
                assert 'human_audit' not in ep
            else:
                h=ep['human_audit']
                assert h['accepted']==0 and h['excluded_reason']=='zero_matching_actions'
                assert read(T/'mirror/whitelist.json')[TAG][str(i+1)]==[]
                assert h==dict(read(T/f'raw{bi+1}.json')['episodes'][i]['human'],excluded_reason='zero_matching_actions',accepted=0)
                path=T/'batches'/h['name']
                assert sha(path)==h['sha']
                with np.load(path,allow_pickle=False)as raw:
                    assert int(raw['net_hp'].sum())==h['net_hp']==ep['taken']-ep['dealt']
                    assert abs(float(raw['r'].sum(dtype=float))-h['total'])<1e-5
                assert sum(x for _,k,x,_ in h['damage']if k=='own')==ep['dealt']
                assert sum(x for _,k,x,_ in h['damage']if k=='opponent')==ep['taken']
            for side in ROLES:
                if side=='human' and side not in ep:continue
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
    return [load_sample(ep,side)for ep in card['episodes']for side in ROLES if side in ep]
