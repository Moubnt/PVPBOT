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
VERS={f'cmp{v}_block{i}':v for i,v in enumerate((2249,2241,2241,2249),1)}
def root(v):return ROOT/'runs/live'/f'human_restart_v{VERS[v]}_{v}'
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
    assert part==1 and human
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
    print(v,lane,len(frames),len(pairs),flush=True)
    data=dict(frames=list(frames.values()),keys=pairs,sha256={p.relative_to(ROOT).as_posix():digest(p)for p in sources})
    assert {r[11] for r in data['frames']}=={1,2,3}
    assert all(r[3] in (1,2,3) for r in data['keys'])
    save(D/'mirror'/f'{v}_{lane}.json',data)
if __name__=='__main__':
    import psutil
    psutil.Process().cpu_affinity([18])
    (D/'mirror').mkdir(exist_ok=True)
    for k in VERS:
        extract(k,True)
