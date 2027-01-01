"""Read-only V2248 pre-install checks for the single complete V2247 trial and older split sources."""
import copy
import json
import sys
from pathlib import Path
T=Path(__file__).resolve().parent
ROOT=T.parents[2]
sys.path.insert(0,str(ROOT))
from runs.analysis.human_feedback2248 import handoff48 as hand
from runs.analysis.human_feedback2248.registry48 import read,sha,valid_split


def check():
    if not __debug__:
        raise RuntimeError('checks require Python assertions')
    prev=read(hand.OLD/'handoff.json')
    _,state=hand.previous_state(ROOT/'runs/当前状态.json',prev)
    candidate=hand.verified_candidate(state,prev)
    result=hand.verified_trials()
    worker=hand.verify_worker()
    interrupted=hand.former.verified_trials()['excluded_episode']
    assert interrupted=='live_20261231T035408_592330Z:D_pvp:6'
    pool=read(T/'pool.json')
    hand.verify_parts(result,pool['episodes'],pool['sources'])
    assert valid_split(pool['episodes'])
    assert len(pool['sources'])==17
    ledger=read(T/'space.json')
    assert ledger['data']==sha(T/'space.npz') and ledger['code']==sha(T/'space48.py')
    assert ledger['source']==sha(T/'pool.json')
    window=read(T/'window.json')
    assert window['program']==sha(T/'window48.py') and window['src']==sha(T/'space.json')
    assert window['data']==sha(T/'window.npy')
    inputs={}
    for tag,origin in pool['sources'].items():
        source=(T.parent/origin['batch']).resolve(strict=True)
        assert source.parent.parent==T.parent and sha(source)==origin['batch_sha']
        games=[e for e in read(source)['episodes'] if e['group']==tag]
        assert len(games)==12 and {e['local'] for e in games}==set(range(1,13))
        for ep in games:
            inputs[ep['episode']]=ep['host']['sha']
    assert len(inputs)==204 and inputs==ledger['inputs']
    cases=('wrong_latest','missing_ledger','duplicate','wrong_release','interrupted',
           'old_gap','old_release','old_offset','wrong_offset','wrong_origin','bad_human','changed_host')
    for mutate in cases:
        clone=copy.deepcopy(pool)
        current=sorted((d for d in clone['episodes'] if d['version']==2247),key=lambda d:d['local'])
        if mutate=='wrong_latest':
            clone['sources']['next_v2247_01']['results']=sha(T/'raw.json')
        elif mutate=='missing_ledger':
            clone['sources']['next_v2247_01']['episodes2']=sha(T/'raw.json')
        elif mutate=='duplicate':
            current[4]['episode']=result['episode_ids'][3]
        elif mutate=='old_gap':
            next(x for x in clone['episodes'] if x['version']==2246 and x['local']==6)['episode']=interrupted
        elif mutate=='old_release':
            old=clone['sources']['next_v2246_01']
            old['release_recheck']=old['release1']
        elif mutate=='old_offset':
            next(x for x in clone['episodes'] if x['version']==2246 and x['local']==6)['offset']=0
        elif mutate=='wrong_offset':
            current[5]['offset']+=1
        elif mutate=='wrong_origin':
            current[5]['origin']='next_v2247_02'
        elif mutate=='bad_human':
            current[4]['human']={'n':1}
        elif mutate=='changed_host':
            current[4]['host']['sha']=sha(T/'raw.json')
        elif mutate=='wrong_release':
            clone['sources']['next_v2243_01']['release_recheck']=clone['sources']['next_v2243_01']['release1']
        else:
            old=next(x for x in clone['episodes']if x['version']==2243 and x['local']==5)
            old['episode']='live_20261230T143548_036452Z:D_pvp:5'
        try:
            hand.verify_parts(result,clone['episodes'],clone['sources'])
        except AssertionError:
            continue
        raise AssertionError("negative check did not fail: "+mutate)
    sides={}
    for k in ('host','human'):
        rows=[e[k] for e in pool['episodes'] if k in e]
        sides[k]=dict(episodes=len(rows),rows=sum(row['n'] for row in rows))
    assert sides['host']['episodes']==132
    assert sides['human']['rows']==read(T/'mirror/verification.json')['summary']['accepted']
    return dict(candidate=candidate['version'],published=candidate['published'],
        frozen_parent=result['version'],official=[p['summary']['n'] for p in result['parts']],
        interruptions=result['interruptions'],release=result['release_verified'],
        calibration=len(inputs),pool=sides,rejected_invalid_ledgers=len(cases),checks=cases,
        excluded_human={'next_v2247_01':[5]},preserved_worker=worker,hashes={
            f:sha(T/f) for f in ('raw.json','window.json','space.json','pool.json',
                'mirror/whitelist.json','backup/v2247_identity.json','verify_split48.py','quarantine.json','split48.py','mirror/verification.json')})

if __name__=='__main__':
    if sys.argv[1:] not in ([],['--write']):
        raise ValueError('unexpected option')
    report=json.dumps(check(),ensure_ascii=False,allow_nan=False,indent=2)
    if sys.argv[1:]:
        dest=T/'split_checks.json'
        if dest.exists():
            assert read(dest)==json.loads(report)
        else:
            with dest.open('x',encoding='utf8') as f:
                f.write(report+'\n')
    print(report)
