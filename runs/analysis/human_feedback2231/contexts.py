"""Build actor-visible decision contexts on both sides, saving video coordinates separately for review."""
from pathlib import Path
import sys,json,math,numpy as np
from collections import Counter,defaultdict
T=Path(__file__).resolve().parent
A=T.parent/'human_feedback2230';ROOT=T.parents[2];H=T.parent/'human_restart'
D=T/'jump'
read=lambda p:json.loads(p.read_bytes())
def rows(f):
    with f.open('rb') as src:
        for ln in src:
            if ln.strip():yield json.loads(ln)
def save(f,d):
    f.write_text(json.dumps(d,ensure_ascii=False,allow_nan=False,indent=1),encoding='utf8')
def context(row):
    a,b=row['slots']
    if not all(x.get('valid') and x.get('animation_clock_observed') and isinstance(x.get('animation_elapsed_seconds'),(float,int)) for x in (a,b)):
        return None
    d=math.hypot(a['position_x']-b['position_x'],a['position_z']-b['position_z'])
    feat=[a['animation_internal_id'],float(a['animation_elapsed_seconds']),b['animation_internal_id'],float(b['animation_elapsed_seconds']),d]
    if not all(isinstance(u,(int,float))and math.isfinite(u)for u in feat):return None
    return feat
def make():
    cards=read(A/'batch.json')['episodes']+read(T/'batch.json')['episodes']
    groups=defaultdict(list)
    for r in cards:groups[r['group']].append(r['local'])
    data=[];bykey={}
    for name,rounds in groups.items():
        run=ROOT/'runs/live'/('human_restart_'+name.split('_')[1]+'_'+name)
        f=T/'physical'/name
        details=read(f/'detail.json')
        for side in ('human','host'):
            index={}
            for i in rounds:
                if side=='human':
                    src=f/f'raw{i}.npz'
                    details_i={u[0]:u[1:]for u in details[str(i)]}
                else:src=(T if '2230'in name else A)/'replay'/name/f'g{i}.npz'
                with np.load(src)as z:
                    for k,m in zip(z['seq'],z['m'],strict=True):
                        index[int(k)]=(i,bool(m[0] and m[9] and m[12]),bool(m[24]),bool(m[15]),details_i[k] if side=='human'else None)
            for r in rows(run/('human_partner'if side=='human'else'learner')/'samples.jsonl'):
                if r['sequence']not in index:continue
                i,native,jump,heavy,det=index[r['sequence']]
                feat=context(r)
                if not feat:continue
                state=r['input']
                if side=='human':
                    held,reason,hreason,a,b=det
                    pending=a is not None or b is not None
                else:
                    held=state['held'];reason=hreason=None
                    pending=bool(state.get('pending') or state.get('stop_light_commitment') or state.get('guard_reset_light'))
                ready=bool(native and not r['external_gap'] and not pending and not (set(held)&{'light','heavy','guard','jump','skill','item4','e','crouch'}) and r['slots'][0]['stamina_raw']>=0)
                data.append([name,i,side,r['sequence'],feat,ready,jump,heavy,held,reason,hreason,native])
                if side=='human':bykey[(name,r['sequence'])]=data[-1]
    save(D/'contexts.json',data)
    print('rows',len(data))
    for c in read(D/'cases.json'):
        row=bykey[(c['group'],c['key'])]
        print(c['key'],c['ok'],row[5],*[round(x,3)for x in row[4]],row[8],row[9])
    for who in ('human','host'):
        rr=[r for r in data if r[2]==who and r[5]and r[4][2] in (27110,27111,27112,27113)and .35<=r[4][3]<=.70]
        print(who,Counter(r[4][0]for r in rr).most_common(12),Counter(tuple(sorted(r[8]))for r in rr if r[4][0]==27032000))
if __name__=='__main__':make()
