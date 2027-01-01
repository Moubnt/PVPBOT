"""Read-only evidence extraction from archived physical combat. Only writes here."""
from pathlib import Path
import json,sys,hashlib,os,math
from bisect import bisect_right
from collections import Counter,defaultdict
import numpy as np
D=Path(__file__).resolve().parent
ROOT=D.parents[3]
sys.path.insert(0,str(ROOT/'scripts'))
from audit_human_capture import physical_edge
VERS={'2231b':2233,'2232':2233,'2233':2234,'2234':2235,'2235':2236,'2236':2237,'2237':2238,'2238':2239,'2239':2240,'2240':2241,'2241':2242,'2242':2243,'2243':2244,'2244':2245,'2245':2246,'2246':2247,'2247':2248,'2248':2249}
REFERENCE_VERS=('2231b','2232','2233','2234','2235','2236')
TWO_PART={'2242':3,'2243':4,'2246':5,'2248':1}
def bucket(v):return D.parents[1]/f'human_feedback{VERS[v]}'
def tag(v):return f'next_v{v}_01'
def root(v):return ROOT/'runs/live'/('human_restart_v'+v+'_'+tag(v))
def get(p):return json.loads(p.read_bytes())
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n',encoding='utf8')
def lines(p):
    with p.open('rb')as f:
        for r in f:
            yield json.loads(r)
def digest(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def num(s):return int(s.rsplit(':',1)[1])
DIR=['','w','a','s','d','aw','as','ds','dw']
KEYS={'vk_87':'w','vk_65':'a','vk_83':'s','vk_68':'d','vk_32':'space','mouse_left':'light','mouse_right':'guard','mouse_x2':'heavy','mouse_x1':'skill','vk_70':'jump','vk_37':'heavy','vk_39':'skill'}
def extract(v,human,part=1):
    path=root(v); lane='human_partner' if human else 'learner'
    folder=path/lane
    if part==2:
        path=path.with_name(path.name[:-1]+'2');folder=path/lane
    sources=[folder/'samples.jsonl']
    def read(k):
        if k not in sources:sources.append(k)
        return lines(k)
    frames={}
    for x in read(sources[0]):
        a,b=x['slots'];u=x['input'];n=x['sequence']
        if human:
            if not (u.get('control_owner')=='human'and u['human_capture_phase']=='human_combat'):continue
            assert u.get('human_input_events_are_authoritative')
            keys=u['human_os_held']
        else:
            if not (x['mode']=='combat'and u['control_owner']=='policy'):continue
            keys=u['held']
        r=[a.get(k)for k in ['animation_internal_id','animation_elapsed_seconds','position_x','position_z','facing_x','facing_z']]+[b.get('position_x'),b.get('position_z')]
        ok=all(z is not None and math.isfinite(z)for z in r)and a['valid']and b['valid']and a['locked']and a['animation_clock_observed'] and not x['external_gap']and not u.get('fault_reason')
        if not ok:continue
        assert n not in frames
        frames[n]=[n,x['read_ended'],*r,sorted(keys),u.get('human_round'),bool(u['guard_roll_walk'] or u['guard_reset_light']or u['stop_light_commitment']or u['stop_light_pending'] or u['held_tactics'])]
    pairs=[]
    if human:
        held=set()
        for y in read(folder/'human_inputs.jsonl'):
            edge=physical_edge(y)
            if not edge:continue
            k,down=edge;k=KEYS.get(k,k)
            if down==(k in held):continue
            if down:held.add(k)
            else:held.discard(k)
            if y['phase']=='human_combat':pairs.append([y['at'],k,down,y['round']])
    else:
        req={};outputs={};actual=defaultdict(list)
        for y in read(folder/'input_events.jsonl'):
            t=y.get('event')
            if t=='action_sampled':
                d=y['request'];rid=d['request_id']
                req[rid]=([d[k]for k in ('direction','sprint','tactic')],y['monotonic'])
            if t=='action_dispatched':
                outputs[y['request_id']]=[y['monotonic'],y['held_after']]
            if t=='key_event':
                actual[y.get('request_id')].append([y['monotonic'],y['key'],y['operation']=='press'])
        for y in read(path/'transitions.jsonl'):
            if y['event']!='transition' or not y['trainable'] or not y.get('action'):continue
            a=y['action'];rid=a['action_id'];q=num(a['from_sample_id'])
            if q not in frames or rid not in outputs or rid not in req:continue
            if a['sampled_action']!=req[rid][0]:continue
            if abs(frames[q][1]-y['before']['sampled_at'])>.001:continue
            pairs.append([q,req[rid][0],req[rid][1],*outputs[rid],actual[rid]])
    print(v,lane,len(frames),len(pairs),flush=True)
    data=dict(frames=list(frames.values()),keys=pairs,sha256={p.relative_to(ROOT).as_posix():digest(p)for p in sources})
    assert v=='2248' and human and part in (1,2)
    report=get(D.parent/'quarantine.json')[part-1]
    assert report['run_id']==get(folder/'collection.json')['run_id']
    assert report['source_sha256']['human_partner/samples.jsonl']==data['sha256'][sources[0].relative_to(ROOT).as_posix()]
    allowed=set(report['candidate_human_rounds'])
    assert allowed==({1}if part==1 else set(range(1,12)))
    data['frames']=[r for r in data['frames'] if r[11] in allowed]
    data['keys']=[r for r in data['keys'] if r[3] in allowed]
    assert {r[11]for r in data['frames']}==allowed
    if part==2:
        for r in data['frames']: r[0]+=1000000;r[11]+=1
        for r in data['keys']:r[3]+=1
        return data
    other=extract(v,human,part=2)
    assert data['keys'][-1][0]<other['keys'][0][0]
    data['frames']+=other['frames']
    data['keys']+=other['keys']
    data['sha256'].update(other['sha256'])
    assert {f[11]for f in data['frames']}==set(range(1,13))
    assert all((r[11]==1)==(r[0]<1000000) for r in data['frames'])
    assert len({r[0]for r in data['frames']})==len(data['frames'])
    save(D/f'{v}_{lane}.json',data)
if __name__=='__main__':
    assert __debug__
    import shutil
    from quarantine49 import reports
    assert get(D.parent/'quarantine.json')==reports()
    cache=D.parents[1]/'human_feedback2248/mirror'
    refs=get(cache/'verification.json')['inputs']
    for v in list(VERS)[:-1]:
        for lane in ['human_partner']+(['learner'] if v in REFERENCE_VERS else []):
            p=cache/f'{v}_{lane}.json'
            assert digest(p)==refs[p.relative_to(ROOT).as_posix()]
            shutil.copyfile(p,D/p.name)
    extract('2248',True)
