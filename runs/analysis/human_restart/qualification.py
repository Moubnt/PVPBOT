"""Results of the independent frozen matches. Does not start a coordinator."""
import json,sys,re,math,statistics,hashlib
from pathlib import Path
from collections import Counter,defaultdict
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2];sys.path.insert(0,str(ROOT))
from runs.analysis.human_restart import binding as b
from runs.analysis.rebuild2230.human.bind import scorecard
need,read,sha=b.need,b.read,b.sha
def stats(metrics):
    net=[m['damage_dealt']-m['damage_taken'] for m in metrics]
    # The defeated end can already display a replenished bar in the raw field.
    # Keep its effective HP at zero after the verified death receipt.
    margin=[m['final_hp'][0] if m['outcome']=='win' else -m['final_hp'][1] if m['outcome']=='loss' else 0 for m in metrics]
    sc=scorecard(metrics)
    sc.update(hp_margin=sum(margin),margins=margin,per_game=net,mean=statistics.mean(net),
       median=statistics.median(net),net_after_top_win=sum(net)-max(0,max(net)),
       passed=sc['win']>=sc['loss'] and sum(net)>=0 and sum(margin)>=0)
    return sc
def review(folder,validate=False):
    if validate:
        from runs.analysis.human_restart.duel import verify_arm
        r=verify_arm(folder.name)
    else:r=read(folder/'result.json')
    need(r['learning']is False and r['opponent']=='V2223' and not r['score']['excluded']
       and r['updates']==0 and not r['interrupted'] and not r['spacing']['outside_band']
       and all(r['spacing']['verified']),'invalid arm')
    a=folder/'frames';trail=read(a/'index.json')
    need(trail['tag']==folder.name and len(r['metrics'])==len(trail['episodes']),'missing episode review')
    for f,h in trail['receipts'].items():
        if validate or Path(f).name in ('result.json','release.json'):
            need(sha(ROOT/f)==h,'changed review source '+Path(f).name)
    for e,m in zip(trail['episodes'],r['metrics'],strict=True):
        need(e['id']==m['episode_id'] and Path(e['file']).name==e['file'] and sha(a/e['file'])==e['sha']
           and e['hp']['all']['delta']==m['damage_dealt']-m['damage_taken'] and e['score']['outcome']==m['outcome']
           and m['terminal'] and not m['truncated'] and m['boundary_kind']=='death','non-final or mismatched')
    return r,trail
def build(versions=None,validate=False,series='plan.json'):
    p=read(HERE/series)
    need(p['base_sha']==b.PARENT_SHA and len(set(a['tag']for a in p['arms']))==len(p['arms']),'arm roster')
    reports={};runs=set();episodes=set()
    if versions is None:versions=sorted(set(a['version']for a in p['arms']))
    for v in versions:
        rows=[];arms=[];score=Counter();samples=Counter();matched=Counter();tags=[]
        for a in p['arms']:
            if a['version']!=v:continue
            t=a['tag'];need(re.fullmatch('[a-z0-9_]+',t),'tag');tags.append(t)
            folder=HERE/'duels'/t
            r,trail=review(folder,validate)
            need(r['seed']==a['seed']and r['spacing']['target_m']==a['distance'] and r['profile']==b.identity(v)
                and r['run_id']not in runs and len(r['metrics'])==p['episodes_per_group'],'wrong opponent arm')
            runs.add(r['run_id'])
            for e in trail['episodes']:
                need(e['id']not in episodes,'repeated episode')
                episodes.add(e['id'])
                for k in ('n_frames','usable','contacts','starts','defense','edge'):samples[k]+=e['summary'][k]
                for k in ('host','paired','peer_frames','peer_actions'):matched[k]+=e['alignment'][k]
                for k,x in e['hp'].items():score[k]+=x['delta']
            rows.extend(r['metrics'])
            arms.append(dict(tag=t,run=r['run_id'],distance=a['distance'],seed=a['seed'],result=sha(folder/'result.json'),
                 trace=sha(folder/'frames/index.json'),summary=stats(r['metrics'])))
        need(len(arms)>=2 and set(a['distance']for a in arms)=={3.5,6.},'both openers required')
        s=stats(rows)
        need(score['all']==s['net']==score['under5']+score['over5'] and score['trade']+score['single']==s['net'],'score sums')
        reports[str(v)]=dict(source=b.identity(v,True),tags=tags,groups=arms,summary=s,delta=dict(score),frames=dict(samples),
                correspondence=dict(matched),near_review=score['under5']>=0,
                eligible=bool(s['passed']))
    return dict(base_sha=p['base_sha'],series=series,roster=sha(HERE/series),results=reports,development=False,
                trained_from_tests=False,automatic_promotion=False)
def series_name(v):
    if v==2229:return 'plan_2229_trial.json'
    if v==2228:return 'plan_2228_clock.json'
    if v==2227:return 'plan_2227_final.json'
    return 'plan_2226.json' if v==2226 else 'plan.json'
def receipt_name(v):return f'qualification_{v}.json' if v in (2226,2227,2228,2229) else 'qualification.json'
def check(v):
    series=series_name(v)
    receipt=read(HERE/receipt_name(v))
    need(receipt['series']==series and receipt['roster']==sha(HERE/series) and
          receipt['base_sha']==b.PARENT_SHA and not receipt['trained_from_tests']and not receipt['automatic_promotion'],'wrong evidence')
    r=receipt['results'][str(v)]
    need(r['eligible']and r==build([v],series=series)['results'][str(v)],'candidate did not qualify')
    return r
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version',type=int,choices=(2224,2225,2226,2227,2228,2229));parser.add_argument('--seal',action='store_true')
    a=parser.parse_args()
    need(not a.seal or not a.version or a.version in (2226,2227,2228,2229),'both candidates required to seal')
    result=build([a.version]if a.version else None,True,series=series_name(a.version))
    for k,v in result['results'].items():print(k,v['summary'],v['frames'],v['correspondence'])
    if a.seal:
        p=HERE/receipt_name(a.version)
        if p.exists():need(read(p)==result,'existing receipt differs')
        else:
            with p.open('x',encoding='utf8')as f:json.dump(result,f,ensure_ascii=False,indent=1,allow_nan=False)
