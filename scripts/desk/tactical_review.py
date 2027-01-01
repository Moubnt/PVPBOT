"""Review frozen mirror games locally. Only small aggregate summaries go to DS."""
from bisect import bisect_left,bisect_right
from collections import Counter
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import secrets
import subprocess

from pvpbot2 import training_desk as desk
from pvpbot2.desk_metrics import exam_outcome, fractional_exchange
from pvpbot2.live_candidates import LIGHT_MAPPINGS, ROLLING_LIGHT_MAPPING
from scripts.desk.audit_recovery import classify,entry
from . import whiff_spacing, spacing_evidence

HOME=desk.STATE/'mirror_selfplay'/'tactics'
LIGHT={m.target for m in LIGHT_MAPPINGS}|{ROLLING_LIGHT_MAPPING.target,27032200}
SAMPLE=(0,2,4)
REVIEW_VERSION='mirror-physical-tactics-7'
KINDS=(whiff_spacing.OBSERVED,whiff_spacing.ANTICIPATED,whiff_spacing.RUN_OBSERVED,whiff_spacing.RUN_ANTICIPATED,
       '收招后反击','后滚拉开再回刺','侧滚拉开再回刺','前滚拉开再回刺','后跑拉开再回刺','对手判定期间翻滚后反刺','追击滚后落点')
SEQUENCE_ONLY={'后滚拉开再回刺','侧滚拉开再回刺','前滚拉开再回刺','后跑拉开再回刺','对手判定期间翻滚后反刺',
               '避开跑攻判定后抓后摇','收招后反击'}


def won_with(report,kind):
    return any(g['outcome']=='win' and any(c['kind']==kind for c in g['cases']) for g in report['games'])


def qualifies_for_spacing_trial(kind):
    return kind in (whiff_spacing.OBSERVED,whiff_spacing.ANTICIPATED,whiff_spacing.RUN_OBSERVED,
                    whiff_spacing.RUN_ANTICIPATED,whiff_spacing.FIRST_OBSERVED,whiff_spacing.FIRST_ANTICIPATED) or kind.startswith('侧向换位后在')


def poke_dominates(games):
    lights=sum(g['observed_lights'] for g in games)
    stationary=sum(g['stationary_followups'] for g in games)
    dominated=sum(g['observed_lights']>0 and 2*g['stationary_followups']>=g['observed_lights'] for g in games)
    return bool(lights and (2*stationary>=lights or 2*dominated>=len(games)))


def rows(path):
    with path.open(encoding='utf8') as f:
        for line in f:yield json.loads(line)


def attack(clock):
    return clock['observed'] and bool(entry(clock['internal_id'])['attack_windows'])


def restart(a,b):
    return a['internal_id']!=b['internal_id'] or a['elapsed_s']>b['elapsed_s']+.01


def dodge_window(clock):
    if not clock['observed']:return False
    e=entry(clock['internal_id'])
    return ('roll' in str(e.get('name','')).lower() and
            any(not w.get('optional',False) and w['start_seconds']<=clock['elapsed_s']<w['end_seconds']
                for w in e['iframes']))


def active_melee(clock):
    return clock['observed'] and any(
        w['start_seconds']<=clock['elapsed_s']<w['end_seconds']
        for w in entry(clock['internal_id'])['attack_windows'])


def roll_recovery(clock):
    if not clock['observed']:return False
    e=entry(clock['internal_id'])
    return ('roll' in str(e.get('name','')).lower() and bool(e['iframes'])
            and clock['elapsed_s']>=max(w['end_seconds'] for w in e['iframes']))


def inspect_running_attacks(frames,positions,events):
    """Compare observed running swings with actual damage while that same swing recovers."""
    running={27032200,27032210}
    spans=[]
    for i,f in enumerate(frames):
        clock=f['enemy_animation_clock']
        if not f['valid'] or f['external_gap'] or not clock['observed'] or clock['internal_id'] not in running:continue
        if (not spans or spans[-1][-1]!=i-1 or restart(frames[i-1]['enemy_animation_clock'],clock)
                or f['sampled_at']-frames[i-1]['sampled_at']>.1):
            spans.append([])
        spans[-1].append(i)
    result=[]
    for span in spans:
        first,last=frames[span[0]],frames[span[-1]]
        clock=first['enemy_animation_clock']
        active=[i for i in span if active_melee(frames[i]['enemy_animation_clock'])]
        recovery=[i for i in span if classify(frames[i]['enemy_animation_clock'])[0]=='after_last_attack_window']
        if not active or not recovery or classify(clock)[0]!='attack_startup':continue
        ranges=[math.dist(*positions[frames[i]['sample_id']]) for i in active if frames[i]['sample_id'] in positions]
        following=span[-1]+1
        end=last['sampled_at']
        if following<len(frames) and frames[following]['valid'] and not frames[following]['external_gap']:
            end=min(frames[following]['sampled_at'],end+.1)
        combat=[h for h in events if first['sampled_at']<=h['interval_start'] and h['interval_end']<=end]
        hits=[h for h in combat if h['actor']=='enemy' and h['interval_start']>=frames[recovery[0]]['sampled_at']]
        clean=[]
        for h in hits:
            if any(a['actor']=='self' and a['interval_start']<=h['interval_end'] for a in combat):continue
            if any(0<=h['interval_end']-frames[i]['sampled_at']<=.10 and active_melee(frames[i]['self_animation_clock'])
                   for i in span):
                clean.append(dict(at=h['interval_end'],damage=h['amount']))
        result.append(dict(animation=clock['internal_id'],start=first['sampled_at'],recovery=frames[recovery[0]]['sampled_at'],
                           end=end,active_distance_m=[round(min(ranges),2),round(max(ranges),2)] if ranges else None,
                           own_iframes_during_active=any(dodge_window(frames[i]['self_animation_clock']) for i in active),
                           damage_taken=sum(h['amount'] for h in combat if h['actor']=='self'),clean_recovery_hits=clean))
    return result


def guard_cancel_light(receipt):
    source=receipt.get('source') or {}
    light=receipt.get('new_light') or {}
    if (receipt.get('event')!='guard_reset_light_completed' or receipt.get('status')!='completed'
            or not receipt.get('guard_observed') or not receipt.get('light_pressed')
            or not receipt.get('sampled_action_unchanged') or source.get('actor_id') is None
            or light.get('actor_id')!=source['actor_id']
            or light.get('kind')!='light1' or (light.get('clock') or {}).get('animation_id')!=27032000):
        return None
    name={27032300:'滚攻',27032200:'跑攻',27032210:'跑攻'}.get(source.get('source_animation_id'))
    if name:return dict(kind=name,source=source['source_animation_id'],light=27032000,
                        at=light['started_at'],request=receipt['request_id'],clean_hit=None)


def technical_hits(reset,running,hit,request_at):
    labels=[]
    if reset and reset.get('clean_hit') and reset.get('kind') in ('滚攻','跑攻'):
        labels.append(reset['kind']+'防御取消接轻击净命中')
    for swing in running:
        if (swing['active_distance_m'] and not swing['own_iframes_during_active'] and
                swing['recovery']<=request_at and any(h['at']==hit['interval_end']
                    and h['damage']==hit['amount'] for h in swing['clean_recovery_hits'])):
            labels.append('避开跑攻判定后抓后摇')
            break
    return labels


def away(a,b):
    dx,dz=a[0][0]-a[1][0],a[0][1]-a[1][1]
    distance=math.hypot(dx,dz)
    return ((b[0][0]-a[0][0])*dx+(b[0][1]-a[0][1])*dz)/distance if distance>.01 else 0.


def retreats(frames,positions,role):
    clock_key=role+'_animation_clock';found=[];lo=None;last_id=None
    motion_by_body={27110:'前滚',27111:'后滚',27112:'侧滚',27113:'侧滚',10020210:'后跑',2020210:'后跑'}
    for i in range(len(frames)+1):
        f=frames[i] if i<len(frames) else None
        clock=f[clock_key] if f else None
        pos=positions.get(f['sample_id']) if f else None
        body=clock['internal_id'] if (clock and clock['observed'] and pos and f['valid'] and not f['external_gap']) else None
        kind=motion_by_body.get(body)
        split=lo is not None and (body!=last_id or not kind or f['sampled_at']-frames[i-1]['sampled_at']>.1
                                  or restart(frames[i-1][clock_key],clock))
        if split:
            a,b=[positions[frames[k]['sample_id']] for k in (lo,i-1)]
            if role=='enemy':a,b=a[::-1],b[::-1]
            if math.dist(*b)-math.dist(*a)>.65 and away(a,b)>.6:
                found.append((lo,i-1,motion_by_body[last_id]))
            lo=None
        if kind and lo is None:lo=i
        last_id=body
    return found


def backroll_opportunities(frames,positions,rolls,events):
    counts=Counter()
    for lo,hi,kind in rolls:
        if kind!='后滚':continue
        counts['实际后滚拉开']+=1
        initial=positions[frames[lo]['sample_id']]
        own_damage=[h['interval_start'] for h in events if h['actor']=='self']
        for j in range(hi+1,len(frames)):
            f=frames[j];t=f['sampled_at'];enemy=f['enemy_animation_clock']
            if (t-frames[hi]['sampled_at']>4 or not f['valid'] or f['external_gap'] or
                    t-frames[j-1]['sampled_at']>.10 or not enemy['observed'] or
                    not f['self_animation_clock']['observed']):break
            if attack(f['self_animation_clock']) or dodge_window(f['self_animation_clock']):
                counts['等到对手出判定前先出手或再滚']+=1
                break
            if any(frames[lo]['sampled_at']<=h<=t for h in own_damage):break
            if enemy['internal_id'] in LIGHT and active_melee(enemy):
                counts['等到对手轻刺有效段']+=1
                pos=positions.get(f['sample_id'])
                if pos and math.dist(*pos)>math.dist(*initial)+.55:
                    counts['轻刺有效段仍保持已拉开的距离']+=1
                break
    return dict(counts)


def signature(cfg,exam,*,run=None,review_version=None):
    args=cfg['arguments']
    # Desk orchestration may change while gameplay code, frames and controls stay fixed.
    administrative={'pvpbot2/desk_session.py','pvpbot2/desk_start_recovery.py','pvpbot2/desk_mirror.py','pvpbot2/desk_assistant.py',
                    'pvpbot2/desk_metrics.py','pvpbot2/desk_supervisor.py','scripts/desk_worker.py',
                    'pvpbot2/desk_clone.py','scripts/continue_after_human_trial.py'}
    # Neither the window controller nor the separate human branch participates in
    # a frozen mirror bout. Keep all worker, environment, policy and frame hashes.
    if cfg.get('frozen_model_opponent') and args.get('opponent_styles') == ['frozen_model']:
        administrative.update({'pvpbot2/desk_control.py','pvpbot2/desk_human.py'})
    code={p:h for p,h in cfg['code_sha256'].items() if p not in administrative}
    values=[review_version or REVIEW_VERSION,code,cfg['full_tactics_configuration']['sha256'],cfg['frame_data']['manifest_sha256'],
            cfg.get('frozen_model_opponent') or args.get('opponent_styles'),
            {k:args.get(k) for k in ('control_period_seconds','roll_timing_config','roll_request_cost',
             'attack_whiff_cost_hp','reward_objective','movement_decision_seconds','defense_start_distance',
             'sprint_decision_seconds','eval_inference_device','post_opening_spacing','direction_on_roll_window')},
            exam['seed'],exam.get('decision'),exam.get('evaluation_protocol'),exam.get('evaluation_resume'),
            exam['evaluation_trial_seconds']]
    if run is not None and (run/'game_semantics.json').is_file():
        edition=desk.read(run/'game_semantics.json').get('pool_edition')
        if edition:values.append([edition['edition'],edition['table_sha256']])
    return hashlib.sha256(json.dumps(values,sort_keys=True).encode()).hexdigest()


def analyze(game,ts,positions,confirmed_lights,reset_lights=()):
    resets_by_action={r['request']:dict(r,clean_hit=None) for r in reset_lights}
    times=[x['before']['sampled_at'] for x in ts]
    frames=[x['before'] for x in ts]
    escapes={role:retreats(frames,positions,role) for role in ('self','enemy')}
    requests={x['action']['action_id']:i for i,x in enumerate(ts) if x['action']['sampled_action'][2]==2}
    strikes=[i for i in range(1,len(ts)) if frames[i]['self_animation_clock']['observed']
             and frames[i-1]['self_animation_clock']['observed']
             and restart(frames[i-1]['self_animation_clock'],frames[i]['self_animation_clock'])
             and frames[i]['self_animation_clock']['internal_id'] in LIGHT]
    events=[h for x in ts for h in x['hp_events'] if h['kind']=='damage' and h['scope']=='combat']
    running=inspect_running_attacks(frames,positions,events)
    cases=[]; stationary=0; opportunity=0; hits=set()
    prev=None
    for i in strikes:
        now=times[i]; j=bisect_left(strikes,i)
        end=times[strikes[j+1]] if j+1<len(strikes) else times[-1]
        receipt=confirmed_lights.get((now,frames[i]['self_animation_clock']['internal_id']))
        q=requests.get(receipt['action_id']) if receipt else None
        if (q is None or q>=i or times[q]!=receipt['source_at']
                or ts[q]['action']['sampled_at']>receipt['submitted_at'] or receipt['submitted_at']>now):continue
        target=frames[q]['enemy_animation_clock']
        def same_segment(lo,hi):
            return all(frames[n]['valid'] and not frames[n]['external_gap'] and
                       (n==lo or times[n]-times[n-1]<=.10) for n in range(lo,hi+1))
        if not same_segment(q,i):continue
        opportunity+=1
        xyz=positions.get(frames[i]['sample_id'])
        if prev and xyz and now-prev[0]<=1.2 and math.dist(xyz[0],prev[1])<.65:stationary+=1
        prev=(now,xyz[0]) if xyz else None
        enemy_hit=next((h for h in events if h['actor']=='enemy' and now<=h['interval_start']<
                        min(end,now+1.25) and h['event_sequence'] not in hits),None)
        if not enemy_hit:continue
        t=enemy_hit['interval_start']; k=bisect_right(times,t)-1
        if k<i or t-times[k]>.1 or not same_segment(i,k):continue
        own=frames[k]['self_animation_clock']; enemy=frames[k]['enemy_animation_clock']
        if not own['observed'] or own['internal_id']!=frames[i]['self_animation_clock']['internal_id']:continue
        windows=entry(own['internal_id'])['attack_windows']
        if not any(w['start_seconds']-.06<=own['elapsed_s']<=w['end_seconds']+.06 for w in windows):continue
        hits.add(enemy_hit['event_sequence'])
        if any(h['actor']=='self' and times[q]-.15<=h['interval_start']<=t+.40 for h in events):continue
        if times[-1]<t+.4 and game['actual_metrics']['outcome']!='win':continue
        if not same_segment(k,min(len(times)-1,bisect_left(times,t+.4))):continue
        reset=resets_by_action.get(receipt['action_id'])
        if reset and reset['light']==own['internal_id']:
            reset['clean_hit']=dict(at=t,damage=enemy_hit['amount'])
        kind=None
        if (classify(target)[0]=='after_last_attack_window' and
                all(c['observed'] and c['internal_id']==target['internal_id'] and
                    (n==q or not restart(frames[n-1]['enemy_animation_clock'],c))
                    for n in range(q,k+1) for c in (frames[n]['enemy_animation_clock'],)) and
                not attack(frames[q]['self_animation_clock'])):
            kind='收招后反击'
        # The model moves out during the opponent's attack, then back in for a clean hit.
        if not kind and xyz:
            for n in range(bisect_left(times,times[q]-1.6),q):
                a=positions.get(frames[n]['sample_id'])
                if not a or not attack(frames[n]['enemy_animation_clock']) or not same_segment(n,k):continue
                hpos=positions.get(frames[k]['sample_id'])
                if not hpos:continue
                for m in range(n+1,q):
                    b=positions.get(frames[m]['sample_id'])
                    if (b and math.dist(*b)>math.dist(*a)+.9 and math.dist(*b)>math.dist(*hpos)+.9
                            and math.dist(b[0],a[1])>math.dist(*a)+.6
                            and math.dist(hpos[0],b[1])<math.dist(*b)-.6
                            and not any(x['actor']=='self' and times[n]<=x['interval_start']<times[q] for x in events)):
                        leg=next((motion for lo,hi,motion in escapes['self'] if n<=hi<=m and lo<=m and hi>=n),None)
                        if leg:kind=leg+'拉开再回刺';break
                if kind:break
        if not kind:
            for n in range(bisect_left(times,times[q]-.9),q+1):
                if not same_segment(n,k):continue
                f=frames[n]
                if (dodge_window(f['self_animation_clock']) and active_melee(f['enemy_animation_clock'])
                        and not any(h['actor']=='self' and times[n]<=h['interval_start']<times[q] for h in events)):
                    kind='对手判定期间翻滚后反刺';break
                if (dodge_window(f['enemy_animation_clock']) and roll_recovery(enemy)
                        and all(frames[j]['enemy_animation_clock']['observed']
                                and not restart(frames[j-1]['enemy_animation_clock'],frames[j]['enemy_animation_clock'])
                                for j in range(n+1,k+1))
                        and t-times[n]<=.8 and
                        not attack(frames[q]['self_animation_clock'])):
                    kind='追击滚后落点';break
        if not kind:
            # Surface other repeated sequences for DS to assess. Confirmation needs
            # a real defensive response or movement during a visible enemy attack.
            for n in range(bisect_left(times,times[q]-.8),q):
                f=frames[n]
                if not attack(f['enemy_animation_clock']) or not same_segment(n,k):continue
                if any(h['actor']=='self' and times[n]<=h['interval_start']<times[q] for h in events):continue
                guard=f.get('self_guard_break_context') or {}
                a=positions.get(f['sample_id']); b=positions.get(frames[q]['sample_id'])
                if guard.get('actual_guard_held') and guard.get('observed_defensive_response_clock'):
                    lead='防御反应'
                elif (a and b and math.dist(a[0],b[0])>.95 and abs(away(a,b))<.5*math.dist(a[0],b[0]) and
                      any(ts[j]['action']['sampled_action'][0]!=0 for j in range(n,q)) and
                      not any(attack(frames[j]['self_animation_clock']) for j in range(n,q+1))):
                    lead='侧向换位'
                else:continue
                phase={'attack_startup':'对手起手','attack_or_between_segments':'对手攻击段',
                       'after_last_attack_window':'对手后摇'}.get(classify(target)[0])
                if phase:
                    kind=f"{lead}后在{phase}出{entry(own['internal_id']).get('name','轻击')}";break
        labels=technical_hits(reset,running,enemy_hit,times[q])
        for label in ([kind] if kind else [])+labels:
            cases.append(dict(kind=label,action_id=receipt['action_id'],request=ts[q]['action']['sampled_at'],attack_start=now,
                              hit=t,damage=enemy_hit['amount'],enemy_animation=target['internal_id'],
                              own_animation=own['internal_id']))
    first_hits=whiff_spacing.swing_hits(frames,positions,events,confirmed_lights)
    for h in first_hits:
        labels=(whiff_spacing.RUN_OBSERVED,whiff_spacing.RUN_ANTICIPATED) if h['enemy_animation'] in whiff_spacing.RUNNING else (
            whiff_spacing.FIRST_OBSERVED,whiff_spacing.FIRST_ANTICIPATED)
        cases.append(dict(h,kind=labels[0 if h['pressed_after_miss'] else 1]))
    waits=whiff_spacing.inspect(ts,positions,escapes['self'],events,confirmed_lights)
    for wait in waits:
        if wait['status'] in (whiff_spacing.OBSERVED,whiff_spacing.ANTICIPATED):
            cases.append(dict(kind=wait['status'],action_id=wait['action_id'],request=wait['first_request'],
                attack_start=wait['first_light_start'],hit=wait['hit'],damage=wait['damage'],
                enemy_animation=wait['enemy_animation'],own_animation=whiff_spacing.FIRST_LIGHT))
    return dict(episode=game['episode_id'],outcome=exam_outcome(game['actual_metrics']),start=times[0],
                end=ts[-1]['after']['sampled_at'],observed_lights=opportunity,
                stationary_followups=stationary,cases=cases,retreats={r:dict(Counter(k for _,_,k in v)) for r,v in escapes.items()},
                backroll_opportunities=backroll_opportunities(frames,positions,escapes['self'],events),spacing_waits=waits,
                first_light_whiff_hits=first_hits,
                backrun_first_hits=spacing_evidence.backrun_hits(frames,positions,escapes['self'],first_hits,events),
                damage_dealt=game['actual_metrics']['damage_dealt'],damage_taken=game['actual_metrics']['damage_taken'],
                running_attacks=running,guard_cancel_light=list(resets_by_action.values()),
                backroll_spacing=[dict(start=times[lo],end=times[hi],before_m=round(math.dist(*positions[frames[lo]['sample_id']]),2),
                                       after_m=round(math.dist(*positions[frames[hi]['sample_id']]),2),
                                       damage_during=sum(h['amount'] for h in events if h['actor']=='self' and times[lo]<=h['interval_start']<=times[hi]))
                                  for lo,hi,motion in escapes['self'] if motion=='后滚'],
                accounted=(sum(h['amount'] for h in events if h['actor']=='enemy')==game['actual_metrics']['damage_dealt']
                           and sum(h['amount'] for h in events if h['actor']=='self')==game['actual_metrics']['damage_taken']))


def review(result):
    file=Path(result['exam']);run=file.parent.parent
    if result.get('segments'):
        scored=[];hp=None
        for segment in result['segments']:
            games,current_hp=score_games(Path(segment['run']),segment['rows'])
            if hp is not None and current_hp!=hp:raise ValueError('补考生命上限发生变化')
            hp=current_hp
            for g in games:g['source_run']=segment['run']
            scored.extend(games)
        if len(scored)!=6:raise ValueError('补考总场数与考卷不符')
        return dict(version=result['version'],review_version=REVIEW_VERSION,exam=str(file),max_hp=hp,
                    protocol=result['matched_protocol'],games=scored,sampled=list(SAMPLE))
    exam=desk.read(file);panel=next(p for p in exam['results'] if p['policy_kind']=='model')
    games=panel['rows']; assert len(games)==6 and exam['policy_version']==result['version']
    scored,hp=score_games(run,games)
    return dict(version=result['version'],review_version=REVIEW_VERSION,exam=str(file),max_hp=hp,
                protocol=signature(desk.read(run/'configuration.json'),panel,run=run),games=scored,sampled=list(SAMPLE))


def score_games(run,games):
    groups={g['episode_id']:[] for g in games}
    for x in rows(run/'transitions.jsonl'):
        if x['event']=='transition' and x['before']['episode_id'] in groups:
            groups[x['before']['episode_id']].append(x)
    need={int(f['sample_id'].rsplit(':',1)[1]):f['sample_id'] for group in groups.values()
          for x in group for f in (x['before'],)}
    positions={}
    for r in rows(run/'learner/samples.jsonl'):
        if r['sequence'] in need and all(p['valid'] for p in r['slots'][:2]):
            pair=tuple((p['position_x'],p['position_z']) for p in r['slots'][:2])
            if len(pair)==2 and all(isinstance(v,(int,float)) and math.isfinite(v) for xy in pair for v in xy):
                positions[need[r['sequence']]]=pair
    confirmed={}
    running_heavy={episode:{} for episode in groups}
    timing_preference={}
    combos={episode:[] for episode in groups}
    guard_choices={episode:Counter() for episode in groups}
    projectile={episode:Counter() for episode in groups}
    projectile_requests=set()
    confirmed_rolls=set()
    for event in rows(run/'events.jsonl'):
        if event.get('event')=='roll_timing_decision':
            action=event['action_id']
            episode=action.rsplit(':a',1)[0]
            remote=event['proof'].get('remote_bullet_exception') or {}
            if episode in projectile and remote.get('version')=='predicted_iframe_remote_spawn_overlap_v2':
                counts=projectile[episode]
                counts['observed_steps']+=1
                ids=(884040000,884040001)
                counts['spawns']+=sum(t['animation_id'] in ids for t in remote.get('new_observed_spawn_events',()))
                if (remote.get('allowed') and event['actual_mask'][13] and any(
                        t['animation_id'] in ids and t['eligible_target'] for t in remote['target_windows'])):
                    counts['legal_steps']+=1
                    tactic=event['sampled_action'][2]
                    counts['light_while_roll_legal']+=int(tactic==2)
                    if tactic==1:
                        projectile_requests.add(action)
            continue
        if event.get('event')=='actuator_decision':
            action=event['action_id']
            if action.rsplit(':a',1)[0] in groups and event.get('sampled_action',[None])[-1]==2:
                strength=event.get('punish_light_exploration_strength')
                active=event.get('punish_light_opportunity')
                if isinstance(active,bool) and isinstance(strength,(int,float)) and math.isfinite(strength):
                    timing_preference[action]=bool(active and strength>0 and event['sampled_action']==[0,0,2])
        if event.get('event')=='full_tactic_decision':
            episode=event['action_id'].rsplit(':a',1)[0]
            if episode in guard_choices:
                prior=event.get('guard_reset_exploration') or {}
                mask=event.get('conditional_tactic_mask') or []
                if prior.get('source_animation_id') in (27032000,27032010) and len(mask)>10 and mask[10] and sum(mask)>1:
                    choices=guard_choices[episode]
                    choices['eligible']+=1
                    choices['selected']+=int(event['action'][2]==10)
                    choices['positive_floor']+=int(prior.get('mixture_fraction',0)>0)
        if event.get('event')=='guard_reset_execution_observation':
            combo=guard_cancel_light(event['record'])
            if combo and (episode:=combo['request'].rsplit(':a',1)[0]) in combos:
                combos[episode].append(combo)
        if event.get('event')=='full_tactic_confirmation':
            spacing_evidence.collect_heavy(running_heavy,event['record'])
        if event.get('event')!='tactic_confirmation':continue
        record=event['record']
        if record.get('tactic_name')=='roll' and record.get('status')=='confirmed':
            confirmed_rolls.add(record['action_id'])
        if (record['event']=='tactic_confirmed' and record['tactic_name']=='light'
                and record['status']=='confirmed' and record.get('expected_match') is True
                and record['onset_kind'] in ('animation_id_entry','same_id_phase_restart')):
            key=(record['observed_at'],record['result_clock']['animation_id'])
            if key in confirmed:raise ValueError('轻击动画重复归属')
            confirmed[key]=record
    scored=[analyze(g,groups[g['episode_id']],positions,confirmed,combos[g['episode_id']]) for g in games]
    for game in scored:
        group=groups[game['episode']]
        game['own_running_heavies']=spacing_evidence.running_heavies(group,running_heavy[game['episode']].values())
        for hit in game['first_light_whiff_hits']:
            hit['timing_preference_on_stop_light']=timing_preference.get(hit['action_id'])
        first=group[0]['before']
        game['opening_max_hp']=[first['self_max_hp'],first['enemy_max_hp']]
        game['close_exchanges']=close_exchanges(group,positions)
        game['close_exchanges']['ordinary_light_reset']=dict(guard_choices[game['episode']])
        counts=projectile[game['episode']]
        if counts['observed_steps']:
            requests={a for a in projectile_requests if a.rsplit(':a',1)[0]==game['episode']}
            game['flame_spear_roll']=dict(counts,requests=len(requests),confirmed=len(requests & confirmed_rolls))
    return scored,scored[0]['opening_max_hp']


def close_exchanges(group,positions):
    previous=None
    metrics=Counter()
    damage={'self':[],'enemy':[]}
    for row in group:
        f=row['before']
        if not f['valid'] or f['external_gap']:
            previous=None
            continue
        action=row['action']
        xy=positions.get(f['sample_id'])
        if xy:
            near = math.dist(*xy) < 2.5
            metrics['position_samples']+=1
            metrics['under_2p5_m']+=int(near)
            if near:
                metrics['under_2p5_roll_mask_open_steps'] += int(action['actual_mask'][13])
                metrics['under_2p5_roll_selected'] += int(action['sampled_action'][2] == 1)
        if action['actual_mask'][13]:
            metrics['roll_frames']+=1
            metrics['roll_chosen']+=int(action['sampled_action'][2]==1)
        enemy=f['enemy_animation_clock'];own=f['self_animation_clock']
        if (previous and f['sampled_at']-previous['sampled_at']<=.1 and enemy['observed']
                and previous['enemy_animation_clock']['observed'] and own['observed']
                and enemy['internal_id'] in LIGHT and restart(previous['enemy_animation_clock'],enemy)):
            metrics['enemy_light_onsets']+=1
            metrics['own_light_at_enemy_onset']+=int(own['internal_id'] in LIGHT)
        for hit in row['hp_events']:
            if hit['scope']=='combat' and hit['kind']=='damage':
                damage[hit['actor']].append(hit['interval_end'])
        previous=f
    metrics['enemy_damage_edges']=len(damage['enemy'])
    metrics['enemy_damage_with_self_damage_0p8s']=sum(any(abs(t-s)<=.8 for s in damage['self']) for t in damage['enemy'])
    from scripts.desk.spacing_watch import bilateral_stationary
    own,peer=bilateral_stationary(group,positions)
    return dict(metrics,own_near_repeats=own,peer_near_repeats=peer,observations=len(group))


def opening_health(report):
    return [g.get('opening_max_hp',report['max_hp']) for g in report['games']]


def videos(report,dest,indices=SAMPLE):
    import cv2
    import numpy as np
    cap=None;run=None
    dest.mkdir(parents=True,exist_ok=True)
    sheet=[]
    try:
        for n in indices:
            g=report['games'][n]
            source=Path(g['source_run']) if g.get('source_run') else Path(report['exam']).parent.parent
            if source!=run:
                if cap is not None:cap.release()
                run=source;idx=list(rows(run/'learner/video_index.jsonl'))
                times=[r['capture_arrived_at'] for r in idx];cap=cv2.VideoCapture(str(run/'learner/review.mp4'))

            lo=bisect_left(times,g['start']);hi=bisect_right(times,g['end'])-1
            if hi<=lo or times[lo]-g['start']>1 or g['end']-times[hi]>1:raise ValueError('录像未覆盖抽样场次')
            first,last=idx[lo]['video_frame'],idx[hi]['video_frame']
            cap.set(cv2.CAP_PROP_POS_FRAMES,first)
            path=dest/f"game{n+1}.mp4"
            writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),cap.get(cv2.CAP_PROP_FPS),(640,360))
            if not writer.isOpened():raise OSError('无法封存录像')
            thumbs=[]
            try:
                for i in range(first,last+1):
                    ok,frame=cap.read()
                    if not ok:raise ValueError('录像解码不完整')
                    frame=cv2.resize(frame,(640,360))
                    writer.write(frame)
                    if i in [first+(last-first)*k//10 for k in (1,3,5,7,9)]:
                        thumbs.append(cv2.resize(frame,(224,126)))
            finally:writer.release()
            g['clip_frames']=[first,last]
            for c in g['cases']:
                c['clip_seconds']=(idx[min(hi,bisect_left(times,c['hit']))]['video_frame']-first)/cap.get(cv2.CAP_PROP_FPS)
            sheet.append(np.hstack(thumbs))
    finally:
        if cap is not None:cap.release()
    if not cv2.imwrite(str(dest/'sample.jpg'),np.vstack(sheet)):raise OSError('截图写入失败')


def counts(report,kind):
    counts_per_game=[len({c.get('action_id',('case',i)) for i,c in enumerate(g['cases']) if c['kind']==kind})
                     for g in report['games']]
    seconds=sum(g['end']-g['start'] for g in report['games'])
    return dict(count=sum(counts_per_game),per_game=counts_per_game,per_minute=60*sum(counts_per_game)/seconds,
                counting_unit='distinct action per technique and bout',
                independent_games=sum(n>0 for n in counts_per_game),
                sampled_games=sum(counts_per_game[i]>0 for i in SAMPLE))


def confirmation_stop(run):
    # F10 can be momentary; a worker can exit before it has written a peer
    # release file. Its explicit user-stop must survive secondary probe errors.
    for path in (run/'run_summary.json',desk.ROOT/'runs/jobs'/run.name/'completion.json'):
        if path.is_file():
            record=desk.read(path)
            reasons=' '.join(str(record.get(k,'')).lower() for k in ('error','last_stop_reason','reason','user_reason'))
            if any(v in reasons for v in ('user_stop','runs/stop','evaluation_stop_file')):
                raise InterruptedError(f'独立复测收到停止指令，记录位于 {path}')


def frozen_arguments(source,run,bundle,seed,*,decision='stochastic'):
    from pvpbot2 import desk_session as session
    ctl=desk.legacy()
    import run_duel_selfplay as duel
    plan=desk.read(duel.PLAN)
    old=ctl.old
    old.CONFIGURATION=str(session.learner_configuration(source,session.opponent_assets(desk.MIRROR)))
    old.ROLL_TIMING_CONFIG=session.learner_roll_configuration(source,plan['roll_timing_configuration'])
    old.EVALUATION_EPISODES=6;old.DEFENSE_SECONDS=180;old.MAX_ROUND_SECONDS=240
    args=ctl.opponent_segment_arguments(old.build_batch_args(source,run,1,skip_initial=False),segment=1,
                rotation=['frozen_model'],bundle=bundle,opening_flame_spear=False,attack_whiff_cost_hp=plan['attack_whiff_cost_hp'])
    session.bind_frozen_movement(args, source)
    args[args.index('--mode')+1]='evaluate';args[args.index('--eval-seed')+1]=str(seed)
    if decision not in ('stochastic','deterministic'):raise ValueError('未知的冻结决策方式')
    if decision=='deterministic':args.append('--deterministic-evaluation')
    return [v for v in args if v not in ('--export-first-rollout-diagnostics','--post-run-analysis')]


def frozen_environment():
    desk.legacy()
    import run_duel_selfplay as duel
    return dict(os.environ,PVPBOT2_TRAINER_PRIORITY=desk.read(duel.PLAN).get('trainer_process_priority','normal'))


def verified_exam(source,bundle,seed,file,*,decision='stochastic'):
    from pvpbot2.desk_metrics import panels
    run=file.parent.parent
    job=desk.ROOT/'runs/jobs'/run.name
    completion=desk.read(job/'completion.json')
    launch=desk.read(job/'job.json')
    checkpoint=desk.legacy().verify_checkpoint(source)
    if (completion.get('returncode')!=0 or completion.get('error') or
            completion.get('status')!='stopped_after_bounded_run' or
            Path(launch['source']).resolve()!=source.resolve() or launch['source_manifest_sha256']!=checkpoint['manifest_sha256']):
        raise ValueError('冻结考试没有绑定已结算的同一源检查点')
    cfg=desk.read(run/'configuration.json')
    exam=desk.read(file)
    spec=desk.read(bundle)
    panel=next(p for p in exam['results'] if p['policy_kind']=='model')
    row=next(panels(exam,cfg,'main'),None)
    valid_exam=((file.name=='frozen.json' and launch['mode']=='evaluate' and exam['label']=='frozen')
                or (file.name=='before_training.json' and launch['mode']=='train' and exam['label']=='before_training'))
    if (not valid_exam or not row or row['version']!=checkpoint['policy_version'] or row['opponent_sha']!=spec['manifest_sha256']
            or cfg['frozen_model_opponent']!=spec or row['games']!=6 or panel['seed']!=seed
            or decision not in ('stochastic','deterministic') or panel['decision']!=decision
            or bool(cfg['arguments'].get('deterministic_evaluation'))!=(decision=='deterministic')
            or panel['evaluation_trial_seconds']!=180
            or panel.get('evaluation_resume',{}).get('trial_offset',0)!=0):
        raise ValueError('冻结考试的模式、版本、对手或考卷绑定不匹配')
    return dict(row,exam=str(file),checkpoint=str(source.resolve()),checkpoint_sha256=checkpoint['manifest_sha256'],
                opponent_version=desk.read(desk.ROOT/spec['manifest_path'])['source']['policy_version'])


def frozen_run(source,bundle,seed,run,previous_run,dest,*,decision='stochastic'):
    from pvpbot2 import desk_session as session
    ctl=desk.legacy()
    co=desk.Coordinator(lambda _:None)
    co.guard();ctl.assert_no_local_controller()
    ctl.assert_local_release(previous_run);ctl.authenticated_peer(previous_run)
    file=run/'evaluations/frozen.json'
    if not run.exists() and not (desk.ROOT/'runs/jobs'/run.name).exists():
        session.ready(co,dest/'ready')
        with (dest/'evaluation.log').open('a',encoding='utf8') as log:
            subprocess.run([desk.PYTHON,*frozen_arguments(source,run,bundle,seed,decision=decision)],cwd=desk.ROOT,
                           stdout=log,stderr=subprocess.STDOUT,env=frozen_environment(),creationflags=subprocess.CREATE_NO_WINDOW)
    confirmation_stop(run)
    co.guard();ctl.assert_no_local_controller();ctl.assert_local_release(run);ctl.authenticated_peer(run)
    return verified_exam(source,bundle,seed,file,decision=decision)


def confirm(result,course,kinds,dest,*,expected_health,previous_run=None,update=None):
    if result.get('selfplay'):
        from pvpbot2.desk_mirror import frozen_model
        other=result['confirmation_opponent']
        bundle=Path(other['opponent_bundle'])
        verified=frozen_model(bundle,expected_sha=other['opponent_sha'])
        other_sha=verified['opponent_sha']
        if other_sha==result['opponent_sha']:return [],None
    else:
        other='anchor' if result['opponent_sha']==course['clone_sha'] else 'clone'
        bundle=Path(course[other+'_bundle'])
        other_sha=course[other+'_sha']
    source=Path(result['checkpoint'])
    digest=hashlib.sha256((source/'manifest.json').read_bytes()).hexdigest()
    if previous_run is None:
        prior=desk.read(Path(result['chain'])/'completion.json')
        previous_run=Path(prior['current_run'])
    elif previous_run.resolve()!=Path(result.get('last_run') or Path(result['exam']).parent.parent).resolve():
        raise ValueError('独立复测须接续主考卷所属的实际运行')
    initial_seed=(result['seed'] if result.get('segments') else next(
        p['seed'] for p in desk.read(Path(result['exam']))['results'] if p['policy_kind']=='model'))
    receipt=dest/'confirmation_plan.json'
    if receipt.exists():
        stored=desk.read(receipt)
        seed=stored['seed']
    else:seed=(initial_seed+1+secrets.randbelow(2**30-1))%(2**30)
    run=desk.ROOT/'runs/live'/f"mirror_confirm_{digest[:16]}_{seed}"
    plan=dict(seed=seed,source_sha=digest,opponent_sha=other_sha,run=str(run),tactics=kinds)
    if receipt.exists() and stored!=plan:raise ValueError('已封存的独立复测条件发生变化')
    desk.save(receipt,plan)
    if update:
        update(phase='冻结测试',model=result['version'],opponent_version=verified['opponent_version'],
               opponent_name=f"独立复测 v{verified['opponent_version']}",trial_video_prefix=str(run),games=0)
    from scripts.desk.branch_segments import series
    row=series(source,bundle,seed,run,previous_run,dest/'confirmation')
    if row['checkpoint_sha256']!=digest or row['version']!=result['version']:raise ValueError('独立复测源模型变化')
    report=review(row);videos(report,dest/'confirmation_video',range(len(report['games'])))
    confirmed=[k for k in kinds if k not in SEQUENCE_ONLY and (not result.get('selfplay') or qualifies_for_spacing_trial(k))
               and counts(report,k)['independent_games']>=2 and won_with(report,k)]
    net = fractional_exchange(report['games'], 'opening_max_hp')
    if (opening_health(report)!=expected_health or not all(g['accounted'] for g in report['games']) or (not result.get('selfplay') and poke_dominates(report['games']))
            or row['outcomes'].get('win',0)<3 or net is None or net<=0):
        confirmed=[]
    desk.save(dest/'confirmation.json',dict(report=report,confirmed=confirmed,exam=row))
    return confirmed,row


def check(result,course,ds_enabled):
    from . import reset_supply
    reset_supply.after_exam(result,ds_enabled and course.get('ds_supervisor'))
    if result.get('practice_style'):
        measured=practice_report(result)
        if ds_enabled and course.get('ds_supervisor'):
            from pvpbot2 import desk_supervisor
            desk_supervisor.review(result,measured,[],comparison=False)
        return None
    if result.get('opponent_sha')==course['clone_sha']:
        ref=course['reference']
    elif (result.get('opponent_sha')==course['anchor_sha'] and course.get('anchor_reference') and
          (course.get('spacing_practice') or (result['mirror_round']-course['start_round'])%6==2)):
        ref=course['anchor_reference']
    else:
        if ds_enabled and course.get('ds_supervisor'):
            from pvpbot2 import desk_supervisor
            desk_supervisor.review(result,review(result),[],comparison=False)
        return None
    current=review(result)
    refreshed=HOME/'matched_references'/current['protocol']/'review.json'
    if not refreshed.exists():
        from pvpbot2 import desk_session
        ref_file=Path(ref['exam'])
        ref_panel=next(p for p in desk.read(ref_file)['results'] if p['policy_kind']=='model')
        protocol=signature(desk.read(ref_file.parent.parent/'configuration.json'),ref_panel,run=ref_file.parent.parent)
        if protocol==current['protocol'] and (ref_file.parent.parent/'transitions.jsonl').is_file():
            before=ref
        else:
            before=desk_session.before_exam(desk.read(Path(result['chain'])/'completion.json'))
            if not before or before['opponent_sha']!=result['opponent_sha']:raise ValueError('缺少同条件更新前考卷')
        measured=review(before)
        if measured['protocol']!=current['protocol'] or measured['version']>=current['version']:
            from pvpbot2.practice_pool import TABLE_HASH
            old_run=Path(before['exam']).parent.parent
            new_run=Path(result['exam']).parent.parent
            old_edition=desk.read(old_run/'game_semantics.json').get('pool_edition',{})
            new_edition=desk.read(new_run/'game_semantics.json').get('pool_edition',{})
            if (new_edition.get('table_sha256')!=TABLE_HASH or old_edition.get('table_sha256')==TABLE_HASH
                    or len(current['games'])!=6 or not all(g['accounted'] for g in current['games'])):
                raise ValueError('更新前基线不匹配')
            reason='首次跨泳池版本，新版六场作为后续比较基线'
            videos(current,refreshed.parent)
            desk.save(refreshed,dict(current,baseline_reason=reason))
            if ds_enabled and course.get('ds_supervisor'):
                from pvpbot2 import desk_supervisor
                desk_supervisor.review(result,current,[],comparison=False,reason=reason)
            return None
        videos(measured,refreshed.parent);desk.save(refreshed,measured)
    base=desk.read(refreshed)
    nominee=assess(result,course,ds_enabled,base,current,HOME/'latest_video',HOME/f"v{result['version']}")
    if nominee:return nominee
    from .compare_human_branch import queued_comparison
    return queued_comparison(result)


def check_selfplay(result,course,ds_enabled,baseline,update=None):
    from . import reset_supply
    if reset_supply.after_exam(result,ds_enabled) is False:
        result['post_exam_supply_unconfirmed']=True
    if not baseline or baseline['opponent_sha']!=result['opponent_sha']:
        raise ValueError('自博弈缺少同一冻结陪练的更新前考卷')
    current=review(result)
    if result.get('post_exam_supply_unconfirmed'):current['post_exam_supply_unconfirmed']=True
    source=review(baseline)
    if source['protocol']!=current['protocol']:
        raise ValueError('自博弈更新前后考卷设置不同')
    folder=HOME/'selfplay'
    before_file=folder/f"v{result['version']}"/'before_review.json'
    if before_file.is_file():
        saved=desk.read(before_file)
        if any(saved.get(k)!=source.get(k) for k in ('exam','version','protocol')):
            raise ValueError('同一更新的训练前考卷身份已变化')
    else:
        desk.save(before_file,source)
    reference=folder/'references'/(current['protocol']+'.json')
    if result.get('frozen_pool'):
        health=opening_health(source)
        if health!=opening_health(current) or len(set(map(tuple,health)))!=1:
            raise ValueError('同一轮的冻结对照血量发生变化')
        reference=reference.parent/('hp_'+'_'.join(map(str,health[0])))/reference.name
    if not reference.exists():
        desk.save(reference,source)
    base=desk.read(reference)
    return assess(result,course,ds_enabled,base,current,folder/'latest_video',folder/f"v{result['version']}",
                  update=update)


def assess(result,course,ds_enabled,base,current,dest,dest_version,*,previous_run=None,update=None):
    videos(current,dest)
    if result.get('selfplay'):
        from .technique_clips import keep
        try:current['technique_clips']=keep(current,HOME/'selfplay'/'technique_clips')
        except (OSError,ValueError) as exc:current['technique_clip_error']=str(exc)[:200]
    good=(not current.get('post_exam_supply_unconfirmed') and base.get('review_version')==REVIEW_VERSION and base['protocol']==current['protocol']
          and opening_health(base)==opening_health(current) and base['version']<current['version']
          and all(g['accounted'] for r in (base,current) for g in r['games']))
    options=[]; summaries={}
    observed={case['kind'] for r in (base,current) for g in r['games'] for case in g['cases']}
    net = fractional_exchange(current['games'], 'opening_max_hp')
    for kind in sorted(set(KINDS)|observed):
        old,new=counts(base,kind),counts(current,kind)
        summaries[kind]=dict(reference=old,current=new)
        if (good and kind not in SEQUENCE_ONLY and (not result.get('selfplay') or qualifies_for_spacing_trial(kind))
                and won_with(current,kind) and (result.get('selfplay') or not poke_dominates(current['games'])) and result['outcomes'].get('win',0)>=3 and net is not None and net>0 and
                new['independent_games']>=2 and new['count']>=old['count']+2 and new['per_minute']>old['per_minute']):
            options.append(kind)
    event=dict(event='定期实战抽查',版本=result['version'],对照版本=base['version'],可比=good,候选打法=options,各打法=summaries,
               实战胜负和净伤害=[(g['outcome'],g['damage_dealt']-g['damage_taken']) for g in current['games']],
               抽样场次=[i+1 for i in SAMPLE],双方最大生命值=current.get('max_hp'),
               片段=[dict(场=i+1,打法=c['kind'],录像秒=round(c['clip_seconds'],1),伤害=c['damage'])
                     for i in SAMPLE for c in current['games'][i]['cases'][:4]],
               原地连续轻击=[g['stationary_followups'] for g in current['games']],
               已确认轻击=[g['observed_lights'] for g in current['games']],
               说明='依据实战时序和录像索引；位置近似分类。仅在重复、净命中且超出旧版表现时提名真人复测。')
    advice=None
    if ds_enabled and course.get('ds_supervisor'):
        from pvpbot2 import desk_supervisor
        advice=desk_supervisor.review(result,current,options,comparison=good)
    elif ds_enabled:
        try:advice=desk.desk_assistant.advise(desk.KEY,event,['nominate_tactic','continue_training'] if options else ['continue_training'])
        except Exception as exc:advice=dict(action='continue_training',error=desk.desk_assistant.failure_reason(exc))
    accepted=bool(options and (result.get('selfplay') or (advice and advice['action']=='nominate_tactic')))
    current.update(summary=event,advice=advice,nominated=False)
    desk.save(dest_version/'review.json',current)
    if accepted or not result.get('selfplay'):
        shutil.copyfile(dest/'sample.jpg',dest_version/'sample.jpg')
    if not accepted:return None
    videos(current,dest_version,range(len(current['games'])))
    confirmed,second=confirm(result,course,options,dest_version,expected_health=opening_health(current),
                             previous_run=previous_run,update=update)
    if not confirmed:return None
    current['nominated']=True;desk.save(dest_version/'review.json',current)
    return dict(version=result['version'],checkpoint=result['checkpoint'],checkpoint_sha256=hashlib.sha256(
                (Path(result['checkpoint'])/'manifest.json').read_bytes()).hexdigest(),
                tactics=confirmed,review=str(dest_version/'review.json'),exams=[result,second])


def practice_report(result):
    path=Path(result['exam'])
    scored=review(result)
    panel=next(p for p in desk.read(path)['results'] if p['policy_kind']=='model')
    metrics=[r['actual_metrics'] for r in panel['rows']]
    def aggregate(items):
        return sum(items)/len(metrics)
    counts=Counter(c['kind'] for g in scored['games'] if g['accounted'] for c in g['cases'])
    valid_lights=sum(g['observed_lights'] for g in scored['games'])
    stationary=sum(g['stationary_followups'] for g in scored['games'])
    detail=dict(version=result['version'],style=result['practice_style'],exam=str(path),
                outcomes=result['outcomes'],mean_distance=aggregate(x['distance_sum']/x['distance_samples'] for x in metrics),
                near_followups=stationary,confirmed_lights=valid_lights,
                mean_damage_dealt=aggregate(x['damage_dealt'] for x in metrics),
                mean_damage_taken=aggregate(x['damage_taken'] for x in metrics),
                observed_tactics=dict(counts),retreats={role:dict(sum((Counter(g['retreats'][role]) for g in scored['games']),Counter()))
                                                       for role in ('self','enemy')},
                accounted_games=sum(g['accounted'] for g in scored['games']))
    folder=HOME/'practice'/f"v{result['version']}_{result['practice_style']}"
    desk.save(folder/'summary.json',detail)
    desk.save(folder/'games.json',scored)
    return scored
