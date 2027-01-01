"""Combine the twelve completed games and verify both sides before release."""
from cache54 import T, ROOT, read, sha, np, json, ROLES, VERSIONS, TAGS, dataset
from collections import Counter
import psutil


def save(p, obj):
    tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=1)+'\n',encoding='utf8')
    assert read(tmp)==obj
    tmp.replace(p)


def matched(rec, selected):
    src=T/'batches'/rec['name']
    assert sha(src)==rec['sha']
    with np.load(src,allow_pickle=False)as archive:
        raw=dict(archive)
    assert len(raw['a'])==rec['n']==rec['legacy_verified_rows']
    assert not raw['partial'].any() and not raw['mass'].any() and not raw['parent_mass'].any()
    keep=np.isin(raw['seq'][raw['j']],selected)
    assert int(keep.sum())==len(set(selected))==len(selected)>0
    subset={k:(v[keep] if k in ('x','m','a','j','partial','mass','parent_mass') else v) for k,v in raw.items()}
    assert np.array_equal(subset['seq'][subset['j']],selected)
    assert set(subset)=={'x','m','a','j','partial','mass','parent_mass','seq','r','v','ret','adv','net_hp'}
    assert all(np.array_equal(subset[k],raw[k]) for k in ('seq','r','v','ret','adv','net_hp'))
    counts=Counter(map(int,subset['a'][:,2]))
    target=T/'batches'/('matched_'+src.name)
    np.savez_compressed(target,**subset)
    return dict(rec, name=target.name, n=len(selected), legacy_verified_rows=len(selected),
                physical_candidates=rec['n'], tactics={str(k):c for k,c in counts.items()},
                verified_actions=[p for p in rec['verified_actions'] if p[0] in selected],
                source_name=src.name,original_sha=rec['sha'],sha=sha(target))


def build():
    assert __debug__ and not (T/'READY54').exists()
    mirror=T/'mirror'
    report=read(mirror/'verification.json')
    assert all(sha(ROOT/k)==h for k,h in report['inputs'].items())
    human=read(mirror/'whitelist.json')
    host={}
    src={}
    episodes=[]
    spec=None
    files=[T/'host54.py', T/'screen54.py', T/'extract54.py',T/'batch54.py',T/'health54.py',T/'health54.json',T.parents[1]/'human2231/health_check.py',
           *[ROOT/'runs/analysis/human_restart/human'/TAG/k for TAG in TAGS for k in ('result.json','plan.json','release.json')],
           *[mirror/k for k in ('verification.json','summary.json','rejected.json','evidence.jsonl')]]
    for i,v in enumerate(VERSIONS,1):
        tag=TAGS[i-1]
        raw=T/f'raw{i}.json'
        current=read(raw)
        builder=T/'batch54.py'
        files.append(builder)
        assert current['builder']==sha(builder)
        current['builder']=sha(T/'batch54.py')
        files.extend([raw,T/'physical'/tag/'receipt.json',T/'replay'/tag/'index.json',
                      T/'replay'/tag/'turn_replay.json',mirror/f'{tag}_human_partner.json'])
        source=current.pop('source')
        assert source['version']==v and source['block']==i
        assert source['replay']==sha(T/'replay'/tag/'index.json')
        assert source['physical']==sha(T/'physical'/tag/'receipt.json')
        assert source['code']==sha(T/'host54.py')
        src[tag]=dict(source,raw_sha=sha(raw),actual_builder=sha(builder))
        host[tag]={}
        for ep in current.pop('episodes'):
            assert ep['version']==v and ep['group']==tag
            key=str(ep['local'])
            for side in ROLES:
                r=ep[side]
                assert r['sha']==sha(T/'batches'/r['name'])
            with np.load(T/'batches'/ep['host']['name'],allow_pickle=False)as z:
                selected=z['seq'][z['j']].tolist()
                assert selected==sorted(set(selected)) and len(selected)==ep['host']['n']
                host[tag][key]=selected
            if human[tag][key]:
                ep['human']=matched(ep['human'],human[tag][key])
            else:
                # Keep the original HP, observation and reward ledger outside the actor cache.
                assert not human[tag][key]
                ep['human_audit']=dict(ep.pop('human'),excluded_reason='zero_matching_actions',accepted=0)
            episodes.append(ep)
        if spec is None:spec=current
        assert spec==current
    assert len({q['adapter'] for q in src.values()})==1
    save(mirror/'host_whitelist.json',host)
    hashes=dict(host=sha(mirror/'host_whitelist.json'),human=sha(mirror/'whitelist.json'))
    for ep in episodes:
        for side in ROLES:
            if side in ep:ep[side]['whitelist_sha']=hashes[side]
    assert report['accepted']==sum(e['human']['n'] for e in episodes if 'human'in e)
    spec.update(sources=src,episodes=episodes,reader_sha=sha(T/'cache54.py'),processor=sha(__file__),
                whitelist_sha=hashes,filter_sha=hashes['human'],
                bindings={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                provenance='Frozen behavior versions per trial, unchanged V2231 extraction and V2249 mirror matching. Per-side net_hp excludes post-terminal damage. No history resampling.')
    save(T/'pool.json',spec)
    ds=dataset()
    assert len(ds)==sum(s in e for e in episodes for s in ROLES) and sum(int(d['net_hp'].sum())for d in ds)+sum(e['human_audit']['net_hp']for e in episodes if 'human_audit'in e)==0
    counts={s:sum(len(d['a'])for d in ds if d['side']==s)for s in ROLES}
    summary=dict(pool=sha(T/'pool.json'),retained=counts,attempted_human=report['attempted'],
                 human_tactics={str(k):int(c)for k,c in Counter(int(a[2]) for d in ds if d['side']=='human' for a in d['a']).items()},
                 validated_archives=len(ds),excluded_human_games=[e['local']for e in episodes if 'human_audit'in e],negative_controls=report['synthetic_rejected'],
                 post_terminal=[e for s in src.values() for e in s['post_terminal_excluded']])
    hp=read(T/'health54.json')
    assert hp['code']==sha(T.parents[1]/'human2231/health_check.py')
    assert all(src[tag]['files'][k+'/samples.jsonl']==h for tag in TAGS for k,h in hp['sources'][tag].items())
    for game,ep in zip(hp['games'],episodes,strict=True):
        assert game['episode']==ep['episode'] and game['outcome']==ep['result']
        assert game['host']['damage']==game['human_observed_host']['damage']==ep['taken']
        assert game['human']['damage']==game['host_observed_peer']['damage']==ep['dealt']
    summary.update(damage_dealt=sum(e['dealt'] for e in episodes),damage_taken=sum(e['taken'] for e in episodes),
                   recovered={k:sum(g[k]['recovery'] for g in hp['games']) for k in ('host','human')},
                   verified_decisions=sum(e['host']['verified']for e in episodes),
                   host_excluded=dict(sum((Counter(e['host']['verification_exclusions'])for e in episodes),Counter())),
                   human_by_game=[e.get('human',{}).get('n',0) for e in episodes],
                   terminal_balances=[dict(game=e['local'],amount=v,sequence=q,side=side)for e in episodes for q,side,v,k in (e.get('human') or e['human_audit'])['damage'] if k=='terminal_balance'])
    save(T/'validation.json',summary)
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':
    psutil.Process().cpu_affinity([18])
    build()
