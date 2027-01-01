"""Exposure check on recorded host-side starts and masks, with no new actuation."""
from fit_turn import *
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
from pvpbot2.roll_turn_sequence import RollTurnSequence
def lines(p):
    with p.open('rb') as src:
        for ln in src:
            if ln.strip():yield json.loads(ln)
def audit(run):
    raw={}
    for row in lines(run/'learner/samples.jsonl'):
        own=row['slots'][0]
        if own.get('animation_internal_id')==27111:
            raw[row['sequence']]=row
    events=[];summary=Counter()
    opt=RollTurnOption.load(T/'turn.json',seed=2233)
    # Study p(enter) on the actual frozen histories, without simulating
    # a different trajectory or inventing acceptance after changed inputs.
    opt.rng=NS(random=lambda:1.)
    m=NS(control_available=True,guard_reset_option=None,tracker=NS(pending_tactic=None))
    b=NS(full_tactic_manager=m,tactic_confirmation=NS(pending_tactic=None),
         emit=lambda e,**k:events.append(dict(event=e,**k)))
    first=0;previous=0;opportunities={}
    risks={}
    for q in lines(run/'transitions.jsonl'):
        if not q.get('action'):continue
        a=q['action'];src=a['from_sample_id'];n=int(src.split(':')[-1])
        if n not in raw:continue
        r=raw[n];m.row=r; t=r['read_ended']
        b.current=NS(sample_id=src,sampled_at=t)
        mask=np.array(a['actual_mask'],dtype=bool)
        if n!=previous+1:
            first=n
            summary['backrolls']+=1
        previous=n
        before=len(events)
        with patch('pvpbot2.roll_turn_option.time.perf_counter',return_value=t+.003):
            assert np.array_equal(opt.select(b,mask),mask)
        if len(events)>before:
            s=events[-1]; possible={}
            for u,p in s['masses'].items():
                test=RollTurnSequence()
                result=test.start(r,u,now=t+.003,control_available=True,
                                  can_press=bool(mask[10]),held_since=opt.held_since)
                if result.status=='request':
                    possible[u]=p
                    summary['ok_'+result.reason]+=1
                else:summary['rejected_'+result.reason]+=1
            if possible:
                opportunities.setdefault(first,[]).append(dict(seq=n,p=possible))
                risks[first]=risks.get(first,1.)*(1.-sum(possible.values()))
    return dict(summary=summary,exposed=len(risks),expected_entries=sum(1-p for p in risks.values()),
                opportunities=opportunities)
if __name__=='__main__':
    out={}
    for v in ('2231b','2232'):
        out[v]=audit(T.parents[2]/'live'/f'human_restart_v{v}_next_v{v}_01')
        print(v,{k:x for k,x in out[v].items() if k!='opportunities'},flush=True)
    save(T/'exposure.json',out)
