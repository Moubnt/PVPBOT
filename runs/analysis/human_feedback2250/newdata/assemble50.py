"""Combine the four independent trials and verify both sides before release."""
from cache50 import T, ROOT, read, sha, np, json, ROLES, VERSIONS, dataset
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
    assert __debug__ and not (T/'READY50').exists()
    mirror=T/'mirror'
    report=read(mirror/'verification.json')
    assert all(sha(ROOT/k)==h for k,h in report['inputs'].items())
    human=read(mirror/'whitelist.json')
    host={}
    src={}
    episodes=[]
    spec=None
    files=[T/'host50.py', T/'screen50.py', T/'extract50.py', T/'initial/batch50.py.txt',
           T.parents[1]/'human_feedback2249/review/trial_plan.json',
           T.parents[1]/'human_feedback2249/match12/summary.json',
           *[mirror/k for k in ('verification.json','summary.json','rejected.json','evidence.jsonl')]]
    for i,v in enumerate(VERSIONS,1):
        tag=f'cmp{v}_block{i}'
        raw=T/f'raw{i}.json'
        initial=T/'initial'/raw.name
        current=read(raw)
        prior=read(initial)
        assert current['builder']==sha(T/'batch50.py') and prior['builder']==sha(T/'initial/batch50.py.txt')
        assert current==dict(prior,builder=current['builder'])
        files.extend([raw,initial,T/'physical'/tag/'receipt.json',T/'replay'/tag/'index.json',
                      T/'replay'/tag/'turn_replay.json',mirror/f'{tag}_human_partner.json'])
        source=current.pop('source')
        assert source['version']==v and source['block']==i
        assert source['replay']==sha(T/'replay'/tag/'index.json')
        assert source['physical']==sha(T/'physical'/tag/'receipt.json')
        assert source['code']==sha(T/'host50.py')
        src[tag]=dict(source,raw_sha=sha(raw))
        host[tag]={}
        for ep in current.pop('episodes'):
            assert ep['version']==v and ep['group']==tag
            key=str(ep['local'])
            for side in ROLES:
                r=ep[side]
                assert sha(T/'initial/batches'/r['name'])==r['sha']==sha(T/'batches'/r['name'])
            with np.load(T/'batches'/ep['host']['name'],allow_pickle=False)as z:
                selected=z['seq'][z['j']].tolist()
                assert selected==sorted(set(selected)) and len(selected)==ep['host']['n']
                host[tag][key]=selected
            ep['human']=matched(ep['human'],human[tag][key])
            episodes.append(ep)
        if spec is None:spec=current
        assert spec==current
    assert len({q['adapter'] for q in src.values()})==1
    save(mirror/'host_whitelist.json',host)
    hashes=dict(host=sha(mirror/'host_whitelist.json'),human=sha(mirror/'whitelist.json'))
    for ep in episodes:
        for side in ROLES:
            ep[side]['whitelist_sha']=hashes[side]
    assert report['accepted']==sum(e['human']['n'] for e in episodes)
    spec.update(sources=src,episodes=episodes,reader_sha=sha(T/'cache50.py'),processor=sha(__file__),
                whitelist_sha=hashes,filter_sha=hashes['human'],
                bindings={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                provenance='Frozen behavior versions per trial, unchanged V2231 extraction and V2249 mirror matching. Per-side net_hp excludes post-terminal damage. No history resampling.')
    save(T/'pool.json',spec)
    ds=dataset()
    assert len(ds)==24 and sum(int(d['net_hp'].sum())for d in ds)==0
    counts={s:sum(len(d['a'])for d in ds if d['side']==s)for s in ROLES}
    summary=dict(pool=sha(T/'pool.json'),retained=counts,attempted_human=report['attempted'],
                 human_tactics={str(k):int(c)for k,c in Counter(int(a[2]) for d in ds if d['side']=='human' for a in d['a']).items()},
                 equal_rebuilt_archives=24,negative_controls=report['synthetic_rejected'],
                 post_terminal=[e for s in src.values() for e in s['post_terminal_excluded']])
    save(T/'validation.json',summary)
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':
    psutil.Process().cpu_affinity([18])
    build()
