"""Reconcile resolved attack costs to saved transition rewards without game input."""
from collections import Counter, defaultdict
import math
from pathlib import Path

from pvpbot2.far_forward_gate import FORWARD
from scripts.desk.tactical_review import entry, rows
from pvpbot2 import training_desk as desk


def active_melee_distances(frames, index, animation, settled_at):
    """Minimum sampled centre distance for a continuously observed melee swing."""
    info = entry(animation)
    windows = info['attack_windows']
    if not windows or info['bullet_spawn_windows']:
        return None
    first = min(w['start_seconds'] for w in windows)
    last = max(w['end_seconds'] for w in windows)
    sampled = [[] for _ in windows]
    previous = None
    previous_phase = None
    episode = frames[index][1]
    for frame_index in range(index, len(frames)):
        at, current_episode, distance, clock, valid = frames[frame_index]
        if current_episode != episode or at > settled_at + .00001 or not valid or distance is None or not clock['observed']:
            break
        if previous is not None and not 0 < at - previous <= .1:
            break
        previous = at
        if clock['internal_id'] != animation:
            # Binding can be reported on the transition into this animation.
            if at == frames[index][0]:
                continue
            break
        phase = clock['elapsed_s']
        if previous_phase is None and phase >= first:
            break
        if previous_phase is not None and not -.001 <= phase - previous_phase <= .1:
            break
        previous_phase = phase
        for subset, window in zip(sampled, windows):
            if window['start_seconds'] <= phase < window['end_seconds']:
                subset.append(distance)
        if phase >= last:
            if all(sampled):
                distances = [d for subset in sampled for d in subset]
                return dict(min_m=min(distances), max_m=max(distances), samples=sum(map(len, sampled)))
            break
    return None


def distance_audit(run):
    """Attribute whiff settlements to the sampled decision, including constrained continuations."""
    positions={}
    for s in rows(run/'learner/samples.jsonl'):
        a,b=s['slots'][:2]
        if all(v['valid'] and all(k not in (v.get('read_errors') or {}) and isinstance(v.get(k),(float,int)) and math.isfinite(v[k])
                   for k in ('position_x','position_z')) for v in (a,b)):
            positions[s['sequence']]=math.hypot(a['position_x']-b['position_x'],a['position_z']-b['position_z'])
    sources={};settled={};bound={};frames=[];bands=defaultdict(Counter);far_actions=Counter();hp=Counter()
    for row in rows(run/'transitions.jsonl'):
        if row.get('event')!='transition' or not row['trainable']:continue
        f=row['before'];a=row['action'];direction,_,tactic=a['sampled_action']
        distance=positions.get(int(f['sample_id'].rsplit(':',1)[1]));mask=a['actual_mask']
        sources[a['action_id']]=(len(frames),distance,tactic,mask[12],sum(mask[12:]))
        frames.append((f['sampled_at'],f['episode_id'],distance,f['self_animation_clock'],f['valid'] and not f['external_gap']))
        if distance is not None and distance>=8:
            far_actions['samples']+=1
            if direction in FORWARD:far_actions['forward_direction_selected']+=1
        for h in row['hp_events']:
            if h['kind']=='damage' and h['scope']=='combat':hp[h['actor']]+=h['amount']
        for e in row['combat_preference_audit']:
            if e['kind'] not in ('light_whiff','attack_whiff'):continue
            key=e['decision_action_id']
            if e['status']=='pending' and e.get('actual_animation_id') is not None:
                bound.setdefault(key,(len(frames)-1,e['actual_animation_id']))
            if e['status'] not in ('pending','bound'):
                if key in settled:raise ValueError('duplicate whiff settlement '+key)
                settled[key]=(e,row['after']['sampled_at'])
    guard_light=set()
    for event in rows(run/'events.jsonl'):
        if (event.get('event')=='full_tactic_decision' and event.get('guard_reset_commitment')
                and event['action'][2]==2):
            guard_light.add(event['action_id'])
    records=[]
    for key,(e,at) in settled.items():
        if key not in sources:continue
        i,distance,action,can_wait,choices=sources[key]
        band=('unknown' if distance is None else 'under_4' if distance<4 else '4_to_6' if distance<6
              else '6_to_8' if distance<8 else '8_and_over')
        b=bands[band];b['settled']+=1;b[e['status']]+=1
        if choices==1:b['single_tactic_choice']+=1
        if can_wait:b['wait_available']+=1
        if key in guard_light:b['guard_reset_continuation']+=1
        if e['status']=='whiff':b['charged_equivalent_hp']+=e['equivalent_self_HP']
        active = None
        animation = None
        if key in bound:
            index, animation = bound[key]
            active = active_melee_distances(frames,index,animation,at)
        records.append(dict(action=key,at=frames[i][0],distance_at_request=distance,band=band,
                actual_animation=animation,melee_window_sample_distances=active,tactic=action,tactic_choices=choices,can_wait=can_wait,
                guard_reset_continuation=key in guard_light,outcome=e['status'],reason=e['reason'],
                settlement_delay_s=round(at-frames[i][0],3)))
    return dict(run=str(run),coordinate='ground-plane center distance at sampled request, metres',
                transitions=len(frames),span_seconds=round(frames[-1][0]-frames[0][0],2) if frames else 0,
                combat_hp_debits=hp,far_actions=far_actions,bands=dict(bands),rows=records)


def audit(run):
    expected=desk.read(run/'configuration.json')['arguments']['attack_whiff_cost_hp']
    outcomes=Counter()
    unknown=Counter()
    charged=set()
    for row in rows(run/'transitions.jsonl'):
        if row.get('event')!='transition' or not row['trainable']:
            continue
        entries=row['combat_preference_audit']
        for item in entries:
            if item['kind'] not in ('light_whiff','attack_whiff') or item['status'] in ('pending','bound'):
                continue
            status=item['status']
            outcomes[status]+=1
            if status=='unknown':
                unknown[item['reason']]+=1
            if status!='whiff':
                if item['cost']!=0:
                    raise ValueError('unexpected charge for '+status)
                continue
            action=item['decision_action_id']
            if action in charged or not math.isclose(-item['cost']*row['before']['self_max_hp'],expected):
                raise ValueError('duplicate or incorrect whiff penalty on '+action)
            applied=row['combat_preference_cost_applied']
            reward=row['reward_before_combat_preference_cost']-applied+row['damage_reward_shaping_adjustment']
            if not (math.isclose(-sum(e['cost'] for e in entries),applied,abs_tol=1e-8)
                    and math.isclose(reward,row['reward'],abs_tol=1e-8)):
                raise ValueError('whiff cost not reconciled to ledger on '+action)
            charged.add(action)
    return dict(run=str(run),counts=dict(outcomes),unknown_reasons=dict(unknown),
                checked_unique_debits=len(charged),equivalent_hp=expected*len(charged))


def training_summary(run):
    exams={r['episode_id'] for f in (run/'evaluations').glob('*.json') for panel in desk.read(f)['results']
           for r in panel['rows']}
    games=[row for row in rows(run/'episodes.jsonl') if row['episode_id'] not in exams]
    counts=Counter()
    cost=0.
    for game in games:
        for kind in ('light_whiff','attack_whiff'):
            counts.update(game.get(kind+'_results',{}))
            cost+=game.get(kind+'_cost_total',0.)
    return dict(run=str(run),games=len(games),policy_versions=sorted({g['policy_version'] for g in games}),
                counts=dict(counts),normalized_cost=cost)
