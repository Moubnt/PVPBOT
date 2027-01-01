"""Turn verified historical packets into animation-witnessed demonstration subsets.
No control, no new labels. A row is identified by trial, round and raw local sample.
"""
from pathlib import Path
import json,hashlib,collections,copy,shutil,os
import numpy as np
T=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def save(p,r):
    tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    assert read(tmp)==r
    tmp.replace(p)
def audit(v):
    p=T.parent/f'human_feedback{v}'/('raw.json' if v>=2236 else 'batch.json')
    packet=read(p)
    assert not packet['projection'] and not packet['manual_examples'] and not packet['old_ppo_replays']
    for e in packet['episodes']:
        assert e['human']['legacy_verified_rows']==e['human']['n']
        assert not e['human']['partial']
    return p,packet
def filtered(base,e,selected):
    rec=e['human']
    if rec.get('quarantined'):
        assert e['version']==2247 and e['local']==5 and not selected and not rec['n']
        return None
    original=base/'batches'/rec['name']
    assert sha(original)==rec['sha']
    with np.load(original,allow_pickle=False)as z:
        seq=z['seq'];j=z['j']; ss=seq[j]
        allowed=np.isin(ss,list(selected))
        assert len(set(selected))==len(selected)==int(allowed.sum())
        assert all(z[k].shape[0]==len(ss) for k in ('x','a','m','j','partial','mass','parent_mass'))
        assert not z['partial'].any() and not z['mass'].any()
        assert np.all(j[1:]>j[:-1])
        cnt=collections.Counter(map(int,z['a'][allowed,2]))
        if not selected:return None
        x={k:(z[k][allowed] if k in ('x','a','m','j','partial','mass','parent_mass') else z[k]) for k in z.files}
        assert set(x)=={'x','a','m','j','partial','mass','parent_mass','seq','v','r','adv','ret'}
        assert np.array_equal(x['seq'][x['j']],sorted(selected))
        assert sum(cnt.values())==len(selected)
        # Preserve all transitions for returns, even where no action can be taught.
        assert np.array_equal(x['r'],z['r']) and np.array_equal(x['adv'],z['adv'])
        path=T/'batches'/('matched_'+original.name)
        np.savez_compressed(path,**x)
    return dict(rec, name=path.name,n=len(selected),legacy_verified_rows=len(selected),
                physical_candidates=rec['n'], tactics={str(k):v for k,v in cnt.items()},sha=sha(path),original_sha=rec['sha'])
def prepare():
    assert not (T/'batch.json').exists()
    w=T/'mirror/whitelist.json'
    whitelist=read(w)
    doc=audit(2249)[1]
    eps=[];verified=[];sources={};reports=[]
    for v in (2233,2234,2235,2236,2237,2238,2239,2240,2241,2242,2243,2244,2245,2246,2247,2248,2249):
        p,b=audit(v)
        assert doc['settings']==b['settings'] and doc['physical_program']==b['physical_program']
        for tag in sorted({e['group'] for e in b['episodes']}):
            run=tag[6:-3]
            tr=T.parent/'human_restart/human'/tag
            live=T.parents[1]/'live'/('human_restart_v'+run+'_'+tag)
            profile=read(live/'profile_restart.json')
            journal=[json.loads(l) for l in (live/'episodes.jsonl').read_bytes().splitlines()]
            if run in ('2242','2243','2246','2248'):
                two=live.with_name(live.name[:-1]+'2');second=tr.with_name(f'next_v{run}_02')
                b2=[json.loads(z) for z in (two/'episodes.jsonl').read_bytes().splitlines()]
                assert (len(journal),len(b2),read(live/'run_summary.json')['error'])==(
                    (1,11,'ExternalInterruption: terminal_hp_incomplete') if run=='2248' else (3,9,'ExternalInterruption: terminal_hp_incomplete') if run=='2242' else (4,8,'ExternalInterruption: D_disabled_step_requires_unique_None') if run=='2243' else (5,7,"ExternalInterruption: RuntimeError('Partner finite_life_observation:counter_life:hp_micro_incomplete_window')"))
                assert read(second/'result.json')['outcomes']==[q['outcome']for q in b2]
                assert read(two/'profile_restart.json')==profile and read(two/'human_partner/collection.json')['raw_data_verified']
                journal+=b2
                results=sha(second/'result.json')
            else:
                assert read(tr/'result.json')['outcomes']==[q['outcome'] for q in journal]
                results=sha(tr/'result.json')
            assert len(journal)==12 and not profile['learning']
            assert read(live/'human_partner/collection.json')['raw_data_verified']
            sources[tag]=dict(batch=str(p.relative_to(T.parent)),batch_sha=sha(p),profile=profile['checkpoint_sha256'],
                               results=results,episodes=sha(live/'episodes.jsonl'))
            if run in ('2242','2243','2246','2248'):
                sources[tag].update(release1=sha(tr/'release.json'),episodes2=sha(two/'episodes.jsonl'),release2=sha(second/'release.json'))
            if run in ('2243','2246'):sources[tag]['release_recheck']=sha(tr/'release_recheck.json')
            for e in (x for x in b['episodes'] if x['group']==tag):
                act=journal[e['local']-1]
                assert act['episode_id']==e['episode'] and act['terminal'] and not act['truncated']
                assert (act['damage_dealt'],act['damage_taken'])==(e['dealt'],e['taken'])
                assert b['sources'][str(e['version'])]['profile']==profile['checkpoint_sha256']
                q=copy.deepcopy(e); verified.append(e['episode'])
                if v<2238:del q['host']
                else:
                    src=p.parent/'batches'/q['host']['name']; target=T/'batches'/src.name
                    assert sha(src)==q['host']['sha']
                    if src!=target and not target.exists():shutil.copyfile(src,target)
                    assert sha(target)==q['host']['sha']
                wh=whitelist[tag][str(e['local'])]
                human=filtered(p.parent,e,wh)
                if human:q['human']=human
                else:del q['human']
                reports.append(dict(group=tag,game=e['local'],eligible=e['human']['n'],retained=len(wh),tactics=human['tactics'] if human else {}))
                if human or 'host' in q:eps.append(q)
    assert len(verified)==len(set(verified))==216 and len(sources)==18
    d=dict(doc,base_version=2248,episodes=eps,sources=sources,filter_sha=sha(w),processor=sha(Path(__file__)),
           provenance='Latest twelve verified full host batches. Human rows exclusively from action and trajectory matched subsets of eighteen V2231-style extractors.')
    d.pop('summary',None)
    save(T/'pool_stats.json',reports);save(T/'pool.json',d)
    print('retained',sum(r['retained']for r in reports),sum(r['eligible']for r in reports))
def choose(history):
    pool=read(T/'pool.json')
    assert pool['processor']==sha(Path(__file__)) and pool['filter_sha']==sha(T/'mirror/whitelist.json')
    eps=[]
    for e in pool['episodes']:
        if history==0. and e['version']<2248:e.pop('human',None)
        if 'host' in e or 'human'in e:eps.append(e)
    pool.update(episodes=eps,pool_sha=sha(T/'pool.json'),history=history)
    save(T/'batch.json',pool)
if __name__=='__main__':prepare()

