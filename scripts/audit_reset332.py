"""Independent attack denominator, intent selection, real Guard and next attack."""
import argparse,collections,json
from pathlib import Path
SOURCES={27032000,27032010,27032210,27032300}
ATTACKS={27031700,27032000,27032010,27032020,27032030,27032040,27032050,
         27032200,27032210,27032300,27032310,27032400,27032500,27032505,27032510,27032515,
         27032700,27032950,27032955,27033030,27033040,27033050,27033060,27033070,
         27033230,27033240,27033250,27033260,27033270,884040000,884040001,884040005,884040006}

def audit(run):
    run=Path(run);instances=[];events=[];active=None;selected={}
    event_path = run if run.is_file() else run/'events.jsonl'
    for line in event_path.open(encoding='utf8'):
        try:e=json.loads(line)
        except json.JSONDecodeError:continue
        name=e.get('event')
        if name=='guard_reset_option_finished':
            state=e.get('state') or {};item=selected.get(state.get('guard_request_id'))
            if item is not None:
                r=e.get('receipt') or {};n=r.get('new_light') or {}
                item.update(status=e.get('status'),reason=e.get('reason'),receipt=r,
                    strict_reset=bool(e.get('status')=='completed' and r.get('guard_observed')
                        and n.get('clock',{}).get('animation_id')==27032000
                        and n.get('started_at',0)>item['start']+.1))
            continue
        if name!='full_tactic_decision':continue
        c=(e.get('gates') or {}).get('source_clock') or {}
        ident=c.get('animation_id');phase=c.get('phase_s');end=c.get('sample_ended')
        if not isinstance(phase,(int,float)) or not isinstance(end,(int,float)):continue
        start=end-phase;episode=e['action_id'].rsplit(':a',1)[0]
        same=active and active['ident']==ident and abs(active['start']-start)<.04 and active['episode']==episode
        if not same:
            if active and active['episode']==episode and ident in ATTACKS:
                active.setdefault('next_attack',ident)
            # Locate next attack after each selected source even across Guard.
            if ident in ATTACKS:
                for old in reversed(instances):
                    if old['episode']!=episode:break
                    if old['start'] < start-.1 and 'next_attack' not in old:old['next_attack']=ident
            active=dict(ident=ident,start=start,episode=episode,offered=0,selected=False,strict_reset=False,
                        last_phase=phase,status=None,decision_reasons=collections.Counter())
            if ident in SOURCES:instances.append(active)
        active['last_phase']=phase
        if ident not in SOURCES:continue
        g=e.get('guard_reset_only_source') or {}
        active['decision_reasons'][g.get('reason')]+=1
        if e['actual_mask'][22] and g.get('allowed'):
            active['offered']+=1
            active['alpha']=(e.get('guard_reset_exploration') or {}).get('mixture_fraction')
            if e['action'][2]==10:
                active.update(selected=True,request=e['action_id'],choice_phase=phase)
                selected[e['action_id']]=active
    groups={}
    for ident in sorted(SOURCES):
        xs=[x for x in instances if x['ident']==ident]
        groups[str(ident)]=dict(observed_attacks=len(xs),offered=sum(x['offered']>0 for x in xs),
            selected=sum(x['selected'] for x in xs),strict_Guard_new_Light1=sum(x['strict_reset'] for x in xs),
            verified_next_attack_Light1=sum(x['strict_reset'] and x.get('next_attack')==27032000 for x in xs),
            wrong_next_attack=[dict(request=x.get('request'),next=x.get('next_attack')) for x in xs if x['strict_reset'] and x.get('next_attack') not in (None,27032000)],
            abort_reasons=dict(collections.Counter(x['reason'] for x in xs if x.get('status')=='aborted')),
            not_offered_reasons=dict(collections.Counter(max(x['decision_reasons'],key=x['decision_reasons'].get) for x in xs if not x['offered'] and x['decision_reasons'])))
    return dict(run=str(run),groups=groups,instances=instances)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=audit(a.run);a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(r['groups'],ensure_ascii=False))
