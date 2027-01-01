"""Check segment-2 admissions directly against archived local frames on both sides."""
from extract import *
from itertools import groupby
def audit():
    assert __debug__
    old=D/'pre_offset'
    before={(p['tag'],p['seq']):p for p in lines(old/'evidence.jsonl')}
    proof={(p['tag'],p['seq']):p for p in lines(D/'evidence.jsonl')}
    assert before.keys()<=proof.keys() and all(proof[k]==p for k,p in before.items())
    added=[p for k,p in proof.items() if k not in before]
    inputs={}
    def path(p):
        inputs[p.relative_to(ROOT).as_posix()]=digest(p)
        return p
    for f in ['evidence.jsonl','rejected.json','whitelist.json']:
        path(D/f);path(old/f)
    oldbad={(k,n):r for k,rows in get(old/'rejected.json').items()for ep,n,a,r in rows}
    nowbad={(k,n):r for k,rows in get(D/'rejected.json').items()for ep,n,a,r in rows}
    reasons=Counter(); split=Counter()
    for (k,n),reason in oldbad.items():
        if nowbad.get((k,n))==reason:continue
        assert n>=1000000 and k in {tag(v)for v in TWO_PART} and reason=='onset_mismatch'
        reasons[nowbad.get((k,n),'accepted')]+=1;split[k]+=1
    assert len(oldbad)==len(nowbad)+len(added) and len(added)==reasons['accepted']
    requests=defaultdict(set);info={};press={}
    for e in added:
        v=e['tag'].split('_')[1][1:]
        assert v in TWO_PART and e['game']>TWO_PART[v] and e['model_version'] in REFERENCE_VERS
        requests[v,True].update(range(e['seq']-1000001,e['end']-999999))
        requests[e['model_version'],False].update(range(e['model_seq']-1,e['model_end']+1))
    recovered={};names=('animation_internal_id','animation_elapsed_seconds','position_x','position_z','facing_x','facing_z')
    for (v,human),ids in requests.items():
        role='human_partner' if human else 'learner'
        src=root(v)
        if human:
            src=src.with_name(src.name[:-1]+'2')
            for splitname in ('train','validation'):
                disk=path(bucket(v)/'build/physical'/src.name.split('human_restart_v'+v+'_')[1]/splitname/'source_rows.json')
                for row in get(disk):
                    if row['sequence']in ids:info[v,row['sequence']]=row
            for ev in lines(path(src/role/'human_inputs.jsonl')):
                if ev['phase']=='human_combat' and not ev['injected'] and ev['source_sample']in ids:
                    press[v,ev['at']]=ev
        cache={r[0]:r for r in get(path(D/f'{v}_{role}.json'))['frames']}
        raw={}
        for x in lines(path(src/role/'samples.jsonl')):
            i=x['sequence']
            if i not in ids:continue
            a,b=x['slots']
            z=cache[i+(1000000 if human else 0)]
            assert x['read_ended']==z[1] and [a[k]for k in names]+[b['position_x'],b['position_z']]==z[2:10]
            assert a['valid']and b['valid']and a['locked']and a['animation_clock_observed']and not x['external_gap']
            assert x['input']['control_owner']==('human'if human else 'policy')
            if human:
                assert x['input']['human_capture_phase']=='human_combat'
                assert x['input']['human_round']+TWO_PART[v]==z[11]
                assert sorted(x['input']['human_os_held'])==z[10]
            raw[i]=z
        assert set(raw)==ids
        recovered[v,human]=raw
    for e in added:
        v=e['tag'].split('_')[1][1:];m=e['model_version']
        q=e['seq']-1000000;row=info[v,q];pf=row['proof'];ev=pf['event']
        assert press[v,ev['at']]==ev and pf['actual_animation']==e['target']
        assert pf['confirmation_sequence']==e['onset']-1000000
        assert row['round']==ev['round']==e['game']-TWO_PART[v]and row['action']==e['action']
        def stages(human):
            marker='' if human else 'model_';delta=1000000 if human else 0
            start=e[marker+'seq']-delta;onset=e[marker+'onset']-delta;end=e[marker+'end']-delta
            frames=recovered[v if human else m,human]
            assert frames[start][2]==e['source'] and frames[onset][2]==e['target']
            assert onset>start and frames[onset][3]<=.067 and frames[onset-1][2]!=e['target']
            assert all(frames[i][2]==e['target'] for i in range(onset,end+1))
            if human:assert frames[start][1]<ev['at']<=frames[start+1][1]
            return [k for k,g in groupby(frames[i][2] for i in range(start-1,end+1))]
        assert stages(True)==stages(False)
    stats=dict(previous=len(before),now=len(proof),changed=split,reasons=reasons,
               new_by_version=Counter(p['tag']for p in added),new_animations=Counter(e['target']for e in added),
               raw_pairs=len(added),distinct_frames=sum(map(len,requests.values())))
    print(stats)
    save(D/'offset_audit.json',dict(stats=stats,additions=added,inputs=inputs))
if __name__=='__main__':audit()
