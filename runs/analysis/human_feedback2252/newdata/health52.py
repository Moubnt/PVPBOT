"""Independent per-endpoint damage and healing check using signed combat HP samples."""
from pathlib import Path
import sys,json
T=Path(__file__).resolve().parent
sys.path.insert(0,str(T.parents[1]/'human2231'))
import health_check as hc
from cache52 import TAGS,BASE,sha
out=[];sources={}
for TAG in TAGS:
    f=T.parents[2]/'live'/f'human_restart_v{BASE}_{TAG}'
    host=hc.extract(f/'learner/samples.jsonl','combat')
    peer=hc.extract(f/'human_partner/samples.jsonl','opponent')
    eps=[json.loads(z)for z in (f/'episodes.jsonl').read_bytes().splitlines()]
    assert len(host)==len(peer)==len(eps)==6
    
    for i,(a,b,e) in enumerate(zip(host,peer,eps,strict=True),1):
        hs=e['outcome']!='win'
        ps=e['outcome']!='loss'
        x,y,z,w=hc.tally(a['self'],hs),hc.tally(a['enemy'],ps),hc.tally(b['self'],ps),hc.tally(b['enemy'],hs)
        assert x['damage']==w['damage']==e['damage_taken']
        assert y['damage']==e['damage_dealt']
        resolved=hc.merged(z,y)
        if resolved:
            assert TAG=='next_v2251_02' and i==5 and resolved==[dict(local_hit=9006,local_heal=9007,remote_frame=9103,triple=[574,333,1116],damage=241,recovery=783)]
            y=dict(y,original_damage=y['damage'],original_recovery=y['recovery'],damage=y['damage']+241,recovery=y['recovery']+241,merged=resolved)
        assert y['damage']==z['damage']
        assert all(x[k]==w[k] and y[k]==z[k] for k in ['remaining','damage','recovery'])
        assert x['remaining']-y['remaining']==y['damage']-x['damage']+x['recovery']-y['recovery']
        assert x['remaining']==(0 if hs else e['final_hp'][0]) and y['remaining']==(0 if ps else e['final_hp'][1])
        print(i,e['outcome'],x['damage'],y['damage'],x['recovery'],y['recovery'],[v.get('terminal_adjustment',0)for v in (x,y,z,w)])
        out.append(dict(game=i,outcome=e['outcome'],episode=e['episode_id'],host=x,host_observed_peer=y,human=z,human_observed_host=w))
    sources[TAG]={role:sha(f/role/'samples.jsonl')for role in ['learner','human_partner']}
(T/'health52.json').write_text(json.dumps(dict(games=out,code=sha(hc.__file__),sources=sources),indent=1)+'\n',encoding='utf8')
