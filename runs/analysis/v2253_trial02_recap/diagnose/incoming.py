"""Only offline learner-view evidence. Rebuild after both frames and recap tables exist."""
import csv, json, sys, statistics
from pathlib import Path
from collections import Counter
from jump import rows, OUT, P, LIVE, A, T, block, opts, short

TARGETS={'跑轻','滚攻','跳重'}
RUN={10020210,2020210}
ROLL={27110,27111,27112,27113}
JUMP={10202000,10202010,10202030}
TRANSITION={10022200,10026020,10026030,10020010,10020111,10019100}

def approach(g,i,name):
    run=name=='跑轻'
    family=RUN if run else ROLL if name=='滚攻' else JUMP
    end=i-1
    if run:
        while end>=0 and g[end]['ids'][1] in TRANSITION:
            end-=1
    if end<0 or g[end]['ids'][1] not in family:
        return None,None,'no_preceding_body'
    b=end
    while b>0 and g[b-1]['ids'][1] in family and g[b-1]['ph'][1]<=g[b]['ph'][1]+.08:
        b-=1
    if not b or g[b-1]['ids'][1] is None:
        return None,end,'incomplete_start'
    if any(g[k+1]['k']!=g[k]['k']+1 for k in range(b-1,i)):
        return None,end,'sample_gap'
    return b,end,'direct' if end==i-1 else 'via_transition'

def linked_guards(live):
    linked={}
    for row in map(json.loads,(live/'learner/input_events.jsonl').open('rb')):
        if row.get('event')=='guard_reset_light_completed':
            linked[row['request_id']]=row['source']['guard_request_id']
    stamps,ids={},{}
    for tr in map(json.loads,(live/'transitions.jsonl').open('rb')):
        a=tr.get('action')
        if not a:continue
        seq=int(a['from_sample_id'].split(':')[-1])
        stamps[seq]=(tr['before']['sampled_at'],a['sampled_at'])
        ids[a['action_id']]=seq
    return stamps,{ids[x]:ids[y] for x,y in linked.items()}

def create():
    for batch,p in ((1,P),(2,OUT)):
        live=LIVE/f'human_restart_v2253_next_v2253_{batch:02d}'
        source=[x for x in rows(p,'threats') if x['attack'] in TARGETS]
        host=rows(p,'attacks')
        hits={(int(x['game']),int(x['enemy_from'])):x for x in rows(p,'hits') if x['enemy_attack'] in TARGETS}
        stamps,guards=linked_guards(live)
        for n,e,g,hsh in block(1,live,2253,6):
            ix={f['k']:i for i,f in enumerate(g)}
            seq=lambda i: g[i]['k'] if i!=None else None
            distance=lambda i: g[i]['d'] if i!=None else None
            obs=lambda i:stamps[seq(i)][0]
            choice=lambda i:stamps[seq(i)][1]
            voluntary=lambda i:g[i]['x'] in (2,3,4,6,7) and len(g[i]['m'])>1
            host_here=[x for x in host if int(x['game'])==n]
            for x in source:
                if int(x['game'])!=n:continue
                name=x['attack']; onset=int(x['onset']);i=ix[onset];stop=ix[int(x['through'])]
                assert A[g[i]['ids'][1]]==name
                b,end,method=approach(g,i,name)
                hit=hits.get((n,onset))
                damage=int(x['damage'])
                assert (0 if hit is None else int(hit['hp']))==damage
                active=None; request=None; linked=None; reason='no_damage'; body=None; actual=None
                if hit is not None:
                    assert int(hit['k'])==seq(stop)
                    body=short(g[stop]['ids'][0])
                    actual=next(t for side,h,t in g[stop]['dmg'] if side==1)
                    recent=next((a for a in reversed(host_here) if int(a['onset'])<=seq(stop)),None)
                    if not recent or recent['attack']!=body or not all(A.get(g[z]['ids'][0])==body for z in range(ix[int(recent['onset'])],stop+1)):
                        reason='no_continuous_attack_at_hit'
                    elif not recent['decision']:
                        reason='no_confirmed_decision'
                    else:
                        request=ix[int(recent['decision'])]
                        assert opts(g[request])==recent['mask']
                        if voluntary(request):
                            active=request;reason='active_attack_at_hit'
                        else:
                            linked=guards.get(seq(request))
                            reason='forced_followup'
                            if linked!=None:assert g[ix[linked]]['x']==10
                available=[k for k in range(i,stop+1) if 1 in g[k]['m']]
                assert ' '.join(str(seq(k)) for k in available)==x['eligible']
                first=available[0] if available else None
                selection=next((k for k in available if g[k]['x']==1),None)
                prev=[] if b==None else [k for k in range(b,i) if voluntary(k)]
                active_onsets=[k for k in range(i,stop+1) if voluntary(k) and obs(k)-obs(i)<.250 and (selection==None or k<selection)]
                relative=lambda j:round(1000*(choice(j)-obs(i)),1) if j!=None else None
                state='unknown'
                if active is not None:
                    state='at_or_after_onset' if i<=active else 'before_onset' if b==None else 'before_approach' if active<b else 'during_approach'
                close=[]
                if actual!=None:
                    close=[(seq(k),h,t) for k in range(max(0,stop-12),min(len(g),stop+13))
                           for side,h,t in g[k]['dmg'] if side==0 and abs(t-actual)<=.300]
                    assert sum(h for _,h,_ in close)==int(hit['near_dealt'])
                yield dict(batch=batch,game=n,attack=name,onset=onset,approach=seq(b),
                       host_attack_decision=seq(active),first_roll_eligible=seq(first),damage=damage,
                       approach_distance=distance(b),onset_distance=distance(i),approach_method=method,
                       approach_end=seq(end),approach_to_onset_ms=round(1000*(obs(i)-obs(b)),1) if b!=None else None,
                       approach_phase=round(g[b]['ph'][1],4) if b!=None else None,approach_body=g[b]['ids'][1] if b!=None else None,onset_body=g[i]['ids'][1],
                       host_body_at_onset=short(g[i]['ids'][0]),host_body_at_hit=body,decision_basis=reason,
                       host_attack_timing=state,host_decision_ms_from_onset=relative(active),
                       host_decision_distance=distance(active),host_mask=opts(g[active]) if active!=None else None,
                       matched_attack_request=seq(request),guard_intent=linked,
                       active_attack_approach=' '.join(str(seq(k)) for k in prev),
                       active_attack_first250=' '.join(str(seq(k)) for k in active_onsets),
                       roll_eligible_all=x['eligible'],roll_selected=seq(selection),roll_status=x['roll_status'],
                       roll=x['roll'],hurt_at=seq(stop) if hit else None,damage_ms_from_onset=round(1000*(actual-obs(i)),1) if hit else None,
                       dealt_within_300ms=sum(h for _,h,_ in close) if hit else None,
                       dealt_at=' '.join(str(s) for s,h,t in close),
                       incoming_end=seq(stop),source=live.name)

def tally(xs):
    hurt=[x for x in xs if x['damage']]
    trade=[x for x in hurt if x['dealt_within_300ms']]
    duration=[x['approach_to_onset_ms'] for x in xs if x['approach']!=None]
    def dist(k):
        vals=[x[k] for x in xs if x[k]!=None]
        if not vals:return {}
        return dict(n=len(vals),lo=min(vals),median=round(statistics.median(vals),3),hi=max(vals))
    return dict(attempts=len(xs),hits=len(hurt),taken=sum(x['damage'] for x in hurt),
            exchanges=len(trade),trade_taken=sum(x['damage'] for x in trade),
            trade_dealt=sum(x['dealt_within_300ms'] for x in trade),
            approach=dist('approach_distance'),onset=dist('onset_distance'),
            timing=dist('approach_to_onset_ms'),method=Counter(x['approach_method'] for x in xs),
            hit_choice_delay=dist('host_decision_ms_from_onset'),choices=Counter(x['roll'] for x in xs),
            choices_hit=Counter(x['roll'] for x in hurt),sources=Counter(x['decision_basis'] for x in hurt),
            attack_timing=Counter(x['host_attack_timing'] for x in hurt),
            at_hit=Counter(x['host_body_at_hit'] for x in hurt))

def summary(xs):
    return dict(all=tally(xs),by_batch={b:tally([x for x in xs if x['batch']==b]) for b in (1,2)},
            early=tally([x for x in xs if x['active_attack_approach']]),
            on_appearance=tally([x for x in xs if x['active_attack_first250']]),
            at_hit_active=tally([x for x in xs if x['host_attack_decision']]),
            at_hit_forced=tally([x for x in xs if x['guard_intent']]),
            early_or_appearance=tally([x for x in xs if x['active_attack_approach'] or x['active_attack_first250']]))
if __name__=='__main__':
    data=list(create())
    assert len(data)==len(set((x['batch'],x['game'],x['onset'])for x in data))==133
    assert Counter(x['attack']for x in data)=={'跳重':43,'滚攻':52,'跑轻':38}
    jumps={(x['batch'],x['swing']):x for x in json.loads((OUT/'jump_summary.json').read_bytes())['cases']}
    for x in data:
        if x['attack']=='跳重':
            j=jumps[x['batch'],x['onset']]
            assert x['approach']==j['jump'] and x['roll_eligible_all']==j['eligible']
    with (OUT/'incoming.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=data[0].keys());w.writeheader();w.writerows(data)
    results={n:summary([x for x in data if x['attack']==n])for n in ('跑轻','滚攻','跳重')}
    (OUT/'incoming.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    for k,v in results.items():print(k,v['all'])
    for x in data:
        if x['damage'] and x['host_attack_decision']==None:print(x['batch'],x['game'],x['attack'],x['onset'],x['decision_basis'],x['guard_intent'])

