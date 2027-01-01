"""Score observable post-roll decisions and clean first-light hits. Never controls the actor."""
from bisect import bisect_right
import math

from pvpbot2.tactic_actions import ATTACK_TACTICS

FIRST_LIGHT=27032000
RUNNING={27032200,27032210}
OBSERVED='后滚后等对手打空、普通轻击第一刀抓同一招后摇'
ANTICIPATED='看到对手出手后启动第一刀、在空招后摇净命中'
RUN_OBSERVED='跑攻打空后按普通轻击第一刀并净命中后摇'
RUN_ANTICIPATED='看见跑攻起手后按普通轻击第一刀并净命中后摇'
FIRST_OBSERVED='等到对手打空后用普通轻击第一刀净命中同一招后摇'
FIRST_ANTICIPATED='观察对手起手、普通轻击第一刀净命中同一空招后摇'


def swing_hits(frames,positions,events,first_lights):
    """Allow a player already at range to punish. Use one continuous enemy swing and one confirmed button."""
    from . import tactical_review as t
    tm=[f['sampled_at'] for f in frames]
    foe=[f['enemy_animation_clock'] for f in frames]
    own=[f['self_animation_clock'] for f in frames]
    found={}
    for hit in events:
        if hit['actor']!='enemy' or 'interval_end' not in hit:continue
        at=hit['interval_start'];i=bisect_right(tm,at)-1
        if i<1 or at-tm[i]>.10 or own[i]['internal_id']!=FIRST_LIGHT or not t.attack(foe[i]):continue
        if t.classify(foe[i])[0]!='after_last_attack_window':continue
        if not any(w['start_seconds']-.06<=own[i]['elapsed_s']<=w['end_seconds']+.06
                   for w in t.entry(FIRST_LIGHT)['attack_windows']):continue
        start=i
        while start and foe[start-1]['observed'] and not t.restart(foe[start-1],foe[start]):start-=1
        light=i
        while light and own[light-1]['observed'] and not t.restart(own[light-1],own[light]):light-=1
        request=first_lights.get((tm[light],FIRST_LIGHT))
        if not request or t.classify(foe[start])[0]!='attack_startup':continue
        decision=request.get('source_at',request['submitted_at'])
        if not tm[start]<=decision<=request['submitted_at']<=tm[light]:continue
        finish=bisect_right(tm,hit['interval_end']+.4)
        if finish>=len(tm):continue
        if any(not frames[k]['valid'] or frames[k]['external_gap'] or (k<=i and (
               not own[k]['observed'] or not foe[k]['observed'] or not positions.get(frames[k]['sample_id'])))
               or (k>start and tm[k]-tm[k-1]>.10)
               for k in range(start,finish+1)):continue
        active=[k for k in range(start,i) if t.active_melee(foe[k])]
        windows=t.entry(foe[start]['internal_id'])['attack_windows']
        if not active or not all(any(w['start_seconds']<=foe[k]['elapsed_s']<w['end_seconds'] for k in active) for w in windows):continue
        if any(t.dodge_window(own[k]) or (frames[k].get('self_guard_break_context') or {}).get('actual_guard_held')
               for k in active):continue
        if any(h['actor']=='self' and tm[start]<=h['interval_start']<=hit['interval_end']+.4 for h in events):continue
        recovery=next(k for k in range(active[-1]+1,i+1) if t.classify(foe[k])[0]=='after_last_attack_window')
        distances=[math.dist(*positions[frames[k]['sample_id']]) for k in active]
        key=(request['action_id'],tm[start])
        if key in found:
            case=found[key]
            case['damage']+=hit['amount']
            case['damage_edges']+=1
            case['last_damage_at']=hit['interval_end']
            continue
        found[key]=dict(enemy_animation=foe[i]['internal_id'],own_animation=FIRST_LIGHT,action_id=request['action_id'],
            enemy_start=tm[start],miss_observed_at=tm[recovery],request=request['submitted_at'],attack_start=tm[light],
            decision=decision,first_observation_decision=(decision==tm[start]),
            pressed_after_miss=decision>=tm[recovery],hit=hit['interval_end'],damage=hit['amount'],
            active_distance_m=[round(min(distances),2),round(max(distances),2)],hit_distance_m=round(math.dist(*positions[frames[i]['sample_id']]),2),
            damage_edges=1,last_damage_at=hit['interval_end'])
    return list(found.values())


def inspect(transitions, positions, retreats, events, confirmed):
    from . import tactical_review as t
    f=[r['before'] for r in transitions]
    tm=[x['sampled_at'] for x in f]
    own=[x['self_animation_clock'] for x in f]
    enemy=[x['enemy_animation_clock'] for x in f]
    points=[positions.get(x['sample_id']) for x in f]
    actions=[r['action'] for r in transitions]
    result=[]
    for lo,end,kind in retreats:
        if kind!='后滚':continue
        baseline=math.dist(*points[lo])
        item=dict(roll_start=tm[lo],roll_end=tm[end],before_m=round(baseline,2),
                  after_m=round(math.dist(*points[end]),2),status='观察结束',wait_s=0.)
        result.append(item)
        start=active_end=first_request=None
        active=[]
        for j in range(end+1,len(f)):
            if (not f[j]['valid'] or f[j]['external_gap'] or tm[j]-tm[j-1]>.10 or not points[j]
                    or not own[j]['observed'] or not enemy[j]['observed']):
                item['status']='观察中断';break
            # A swing already in progress when the roll ended is not a fresh attack offered to a waiting learner.
            is_melee=t.attack(enemy[j])
            if start is None and is_melee and enemy[j-1]['observed'] and t.restart(enemy[j-1],enemy[j]) and t.classify(enemy[j])[0]=='attack_startup':
                start=j
                item.update(enemy_start=tm[j],enemy_animation=enemy[j]['internal_id'],
                            waited_before_enemy_s=round(tm[j]-tm[end],3))
            if start is not None and j>start and t.restart(enemy[j-1],enemy[j]):
                item['status']='对手收招前未核实第一刀净命中' if active_end is not None else '对手动作中断或有效段未完整观察'
                break
            if first_request is None:
                item['wait_s']=round(tm[j]-tm[end],3)
            if any(h['actor']=='self' and tm[lo]<=h['interval_start']<tm[j] for h in events):
                item['status']='期间承伤';break
            if (f[j].get('self_guard_break_context') or {}).get('actual_guard_held') or t.dodge_window(own[j]):
                item['status']='转入防御或再次翻滚';break
            if start is not None and t.active_melee(enemy[j]):
                active.append(j)
            if active_end is None and active and t.classify(enemy[j])[0]=='after_last_attack_window':
                # The target is just outside reach. No prescribed radius or required step back in.
                distances=[math.dist(*points[k]) for k in active]
                if not all(any(w['start_seconds']<=enemy[k]['elapsed_s']<w['end_seconds'] for k in active)
                           for w in t.entry(enemy[j]['internal_id'])['attack_windows']):
                    item['status']='未完整观察到各段判定';break
                item['active_distance_m']=[round(min(distances),2),round(max(distances),2)]
                if min(distances)<=baseline:
                    item['status']='有效段已回到滚前距离内';break
                active_end=j
                item['miss_observed_at']=tm[j]
            if first_request is None and actions[j]['sampled_action'][2] in ATTACK_TACTICS:
                first_request=j
                item.update(first_request=tm[j],first_request_id=actions[j]['action_id'])
                if start is None or j==start:
                    item['status']=('同一采样双方起手，先后未知' if start is not None else
                                    '滚末已有攻击，尚无新的起手' if is_melee else '对手新起手前已请求进攻')
                    break
                if actions[j]['sampled_action'][2]!=2:
                    item['status']='第一项进攻请求不是轻击';break
            onset=t.restart(own[j-1],own[j]) and t.attack(own[j])
            if onset:
                proof=confirmed.get((tm[j],own[j]['internal_id']))
                if (first_request is None or own[j]['internal_id']!=FIRST_LIGHT or not proof
                        or proof['action_id']!=actions[first_request]['action_id']):
                    item['status']='先出现其他攻击或缺少普通第一刀确认';break
                item['first_light_start']=tm[j]
            if active_end is None or 'first_light_start' not in item or first_request is None:continue
            if own[j]['internal_id']!=FIRST_LIGHT:
                item['status']='普通第一刀结束，未核实后摇命中';break
            hit=next((h for h in events if h['actor']=='enemy' and h['interval_start']>=tm[j]
                      and h['interval_start']<(tm[j+1] if j+1<len(f) else tm[j])
                      and abs(h['interval_start']-tm[j])<.10),None)
            if hit is None or t.classify(enemy[j])[0]!='after_last_attack_window':continue
            if not any(w['start_seconds']-.06<=own[j]['elapsed_s']<=w['end_seconds']+.06
                       for w in t.entry(FIRST_LIGHT)['attack_windows']):continue
            at=hit['interval_end']
            if any(h['actor']=='self' and tm[lo]<=h['interval_start']<=at+.4 for h in events):
                item['status']='回刺时换血';break
            tail=bisect_right(tm,at+.4)
            if (tm[-1]<at+.4 or any(not f[k]['valid'] or f[k]['external_gap'] or tm[k]-tm[k-1]>.1
                                    for k in range(j+1,min(len(tm),tail+1)))):
                item['status']='命中后观察不足';break
            label=OBSERVED if first_request>=active_end else ANTICIPATED
            item.update(status=label,hit=at,damage=hit['amount'],hit_distance_m=round(math.dist(*points[j]),2),
                        action_id=actions[first_request]['action_id'])
            break
    return result
