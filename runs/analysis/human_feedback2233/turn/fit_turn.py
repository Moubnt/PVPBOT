"""Post-roll conditional imitation using only end-to-end calibrated motion pairs."""
from pathlib import Path
import json, sys, math, hashlib
from itertools import groupby
from collections import Counter
T=Path(__file__).resolve().parent
D=T.parent.parent/'guard_demo_2232'
sys.path[:0]=[str(T.parents[3]),str(D)]
from pvpbot2.roll_turn_option import RollTurnOption, distribution, VERSION
from compare_turn import measure
import directions as dr

def read(p):
    return json.loads(p.read_bytes())
def save(p,z):
    p.write_text(json.dumps(z,ensure_ascii=False,indent=2,allow_nan=False), encoding='utf8')
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def data(f):
    return [json.loads(b) for b in f.read_bytes().splitlines() if b.strip()]
def load(root):
    r=[]
    for b in data(root/'learner/samples.jsonl'):
        m,e=b['slots']
        a=dr.decode(b['sequence'],b['read_ended'],m,e,b['input']['held'],not b['external_gap'])
        a.update(k=sorted(a['k']),f=[m['facing_x'],m['facing_z']],i=0)
        r.append(a)
    return r
def view(r):
    x,z=r["x"];u,v=r["y"];a,b=r["f"]
    return math.degrees(math.remainder(math.atan2(a,b)-math.atan2(u-x,v-z),math.tau))
def relative(tab,end):
    c=next(i for i,x in enumerate(tab) if x['n']==end)
    b=next(j for j in range(c-1,0,-1) if tab[j]['a']==27111)
    f=tab[b:c+1]
    assert all(u['ok'] and not u['guard'] for u in f)
    assert all(0 < n['t']-p['t'] < .07 for p,n in zip(f,f[1:]))
    def point(u):
        return dict(anim=u['a'],ms=round((u['t']-f[0]['t'])*1000,2),angle=round(view(u),2),
                    **{k:round(v,4) for k,v in dr.offset(f[0],u).items()})
    return [point(q) for q in f]
def compress(tab):
    return [a for a,_ in groupby(q['anim'] for q in tab)]
def summary(tab):
    return dict(end=tab[-1],peak=max((q['angle'] for q in tab),key=abs),animations=compress(tab))
def compare(z,row,folder):
    replay=D/('branch_'+folder)
    r=load(replay)
    events={v['event']:v for v in data(replay/'play.jsonl')}
    assert 'finished' in events and read(replay/'release.json')['inputs_quiet']
    attack=row['valid']
    d=row['direction']
    assert events['turn']['action']==[d,1,0] and events['turn_release']['action']==[d,2,0]
    assert events['turn_release']['body']==10020210
    choice=events['choose_light' if attack else 'choose_movement']
    assert choice['action']==[d,0,2 if attack else 0]
    assert choice['body']==10020110 and set(choice['held'])==set({3:'s',6:'sa'}[d])
    if attack:
        assert row['through_light']['dealt']>0 and not row['through_light']['taken']
        assert events['attack']['body']==27032000 and row['choice_ms']<=row['click_ms']
    else:
        assert row['continue_valid'] and 'attack' not in events and events['finished']['t']-choice['t']>=.4
        assert all(u['a'] in (10020110,10020111,10020112,10020113)
                   and 'light' not in u['k'] for u in r if choice['n']<=u['n']<=events['finished']['n'])
    end=events['attack']['n'] if attack else choice['n']
    human=relative(z,row['light'] if attack else row['choice'])
    bot=relative(r,end)
    hs,bs=summary(human),summary(bot)
    assert hs['animations']==bs['animations']==[27111,10020111,10020210,10020110]+([27032000] if attack else [])
    assert row['stable'] and row['motion_valid'] and hs['end']['angle']*bs['end']['angle']>0
    def delta(p,q):
        return [round(abs(p['ms']-q['ms']),2),
                round(abs(math.remainder(p['angle']-q['angle'],360)),2),
                round(math.hypot(p['forward']-q['forward'],p['right']-q['right']),4)]
    diff=delta(human[-1],bot[-1])
    matched=diff
    # Movement has no attack onset. Compare both the first free decision
    # and the same physical key-up age, between consecutive real WALK samples.
    # Interpolation is diagnostic only. The learner still gets the real pre-action row.
    if not attack:
        up=next(k['monotonic'] for k in data(replay/'learner/input_events.jsonl')
                if k.get('event')=='key_event' and k.get('operation')=='release'
                and k['key']=='space' and choice['t']-.16<k['monotonic']<choice['t'])
        lag_ms=(choice['t']-up)*1000 - row['choice_ms']
        p,q=relative(z,row['choice']+1)[-2:]
        assert p['anim']==q['anim']==10020110 and 0<=lag_ms<q['ms']-p['ms']<45
        interp={k:p[k]+lag_ms/(q['ms']-p['ms'])*(q[k]-p[k]) for k in p}
        matched=delta(interp,bot[-1])
    assert matched[0]<=36 and matched[1]<=16 and matched[2]<=.12,(matched,hs,bs)
    assert abs(math.remainder(hs['peak']-bs['peak'],360))<17
    def sync(u,frames):
        return min((delta(u,q) for q in frames if u['anim']==q['anim']),
                   key=lambda v: v[0]/34 + v[1]/16 + v[2]/.12)
    # Report all residuals, including the render interval containing the turn.
    deltas=[sync(u,bot) for u in human]
    return dict(episode=row['game'],group=row['version'],direction=d,source=row['seq'],
                demo=replay.name,human=human,agent=bot,aligned_delta=deltas,final_delta=diff,matched_delta=matched,
                max_offsets=[max(v[i] for v in deltas) for i in range(3)],
                input_sha=sha(replay/'learner/samples.jsonl'),release_sha=sha(replay/'release.json'))
def features(g):
    assert g['ok'] and g['ep'] is not None and g['phase'] is not None
    return [g['a'],g['phase'],g['ea'],g['ep'],math.dist(g['x'],g['y'])]
def go():
    assert __debug__
    turn=read(D/'turn_examples.json')
    pairs=[('2232',6906,'110347'),('2231b',11125,'110423'),
           ('2231b',7604,'110704'),('2231b',5989,'111237')]
    frames={v:read(D/('peer_'+v+'.json'))[1] for v in ('2231b','2232')}
    proofs=[];records=[]
    for v,seq,name in pairs:
        row=next(g for g in turn['rows'] if g['seq']==seq and g['version']==v)
        z=frames[v]
        proof=compare(z,row,name)
        print(seq,proof['final_delta'],proof['max_offsets'])
        proofs.append(proof)
        for stage,n,act in [('entry',row['launch']-1,row['direction']),('choice',row['choice'],2 if row['valid'] else 0)]:
            g=next(q for q in z if q['n']==n)
            assert 'space' not in g['k'] and 'light' not in g['k'] and 'guard' not in g['k']
            records.append(dict(game=row['game']+(12 if v=='2232' else 0),seq=n,stage=stage,x=features(g),action=act))
    output=dict(format=VERSION,initial_mass=0,records=records)
    save(T/'turn.json',output)
    policy=RollTurnOption.load(T/'turn.json',seed=2233)
    selfcheck=[]
    for r in records:
        stage=r['stage']; x=r['x']
        p=distribution(policy.records,stage,x,{0,2,3,6})
        assert 0<p[r['action']]<=sum(p.values())<1
        assert not distribution((),stage,x,{0,2,3,6})
        heldout=distribution([q for q in records if q['game']!=r['game']],stage,x,{0,2,3,6})
        selfcheck.append(dict(seq=r['seq'],mass=p,other_games_only=heldout))
    save(T/'alignment.json',dict(source_sha=sha(D/'turn_examples.json'),script=sha(Path(__file__)),
         source_games=24,examples=proofs,checks=selfcheck,scope='scripted replay before frozen use, no damage awards',
         profiles=turn['summary'],weights=sha(T/'turn.json')))
if __name__=='__main__':
    go()

