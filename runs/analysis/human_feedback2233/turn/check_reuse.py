"""Two additional actuator checks with Space already held. No training or live input."""
from fit_turn import T, D, read, save, data, load, relative, summary, sha
import math
from pathlib import Path


def audit():
    checks=[]
    for tag, i, before, after in [('reuse_112308',1,2,6),('reuse_112342',0,7,3)]:
        p=D/tag
        assert read(p/'release.json')['inputs_quiet']
        rows=data(p/'learner/samples.jsonl')
        events={r['event']:r for r in data(p/'play.jsonl')}
        assert events['sprint']['action']==[before,1,0]
        e=events['turn']
        assert e['action']==[after,0,0] and 'space' in e['held'] and .275<=e['phase']<=.35
        assert events['turn_release']['action']==[after,2,0] and events['turn_release']['body']==10020210
        assert events['choose_light']['action']==[after,0,2] and events['choose_light']['body']==10020110
        assert events['attack']['body']==27032000 and events['finished']['n']>events['attack']['n']
        hp=[[s['hp'] for s in q['slots']] for q in rows]
        assert hp[0]==hp[-1] and all(not r.get('external_gap') for r in rows)
        agent=summary(relative(load(p),events['attack']['n']))
        human=summary(read(T/'alignment.json')['examples'][i]['human'])
        u,v=agent['end'],human['end']
        delta=dict(distance_m=math.hypot(u['forward']-v['forward'],u['right']-v['right']),
                   heading_deg=abs(math.remainder(u['angle']-v['angle'],360)),
                   timing_ms=abs(u['ms']-v['ms']))
        assert delta['distance_m']<.12 and delta['heading_deg']<16 and delta['timing_ms']<36
        checks.append(dict(tag=tag,hp=hp[-1],human=human,replay=agent,delta=delta,
                           identical_sampled_animations=agent['animations']==human['animations'],
                           hashes={f:sha(p/f) for f in ('learner/samples.jsonl','play.jsonl','release.json')}))
    save(T/'reuse_checks.json',dict(scope='timing, endpoint and handoff only, no learning labels',
                                  checks=checks,script=sha(Path(__file__))))
    print([r['delta'] for r in checks])


if __name__=='__main__':
    audit()
