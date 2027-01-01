"""Audit attacks from the host clock in recorded human practice.

No game I/O and no policy updates. Restrict ownership to explicit animation
confirmations. A net loss during recovery is not by itself proof of a punish.
"""
from collections import Counter, defaultdict
from itertools import groupby
import json
from math import isfinite
from pathlib import Path

from scripts.desk.animation_exchanges import _spans
from scripts.desk.audit_recovery import entry
from scripts.desk.experience_data import lines, require


def _seq(frame):
    return int(frame['sample_id'].rsplit(':',1)[1])


def _records(path):
    confirmed = defaultdict(list)
    ids = Counter()
    with path.open('rb') as stream:
        for line in stream:
            if b'tactic_confirmed' not in line and b'attack_animation_confirmed' not in line:
                continue
            e = json.loads(line)
            r = e.get('record',{})
            light = (e['event']=='tactic_confirmation' and r.get('event')=='tactic_confirmed'
                     and r['status']=='confirmed' and r['tactic_name']=='light')
            heavy = (e['event']=='full_tactic_confirmation' and r.get('event')=='attack_animation_confirmed'
                     and r['status']=='attack_animation_confirmed' and r['tactic']==3)
            if not (light or heavy) or r.get('expected_match') is not True:
                continue
            if r.get('onset_kind') not in ('animation_id_entry','same_id_phase_restart'):
                continue
            confirmed[(r['observed_at'],r['result_clock']['animation_id'])].append(r)
            ids[r['action_id']] += 1
    return {key:v[0] for key,v in confirmed.items() if len(v)==1 and ids[v[0]['action_id']]==1}


def _source(record, decisions, ep):
    if not record:
        return None
    t = decisions.get(record['action_id'])
    if not t:
        return None
    f,a = t['before'],t['action']
    tactic = record['tactic']
    if (t['trainable'] and record['source_at']==f['sampled_at']
            and record['source_at']<=a['sampled_at']<=record['submitted_at']<=record['observed_at']
            and a['from_sample_id']==f['sample_id'] and f['episode_id']==ep['episode_id']
            and a['policy_version']==ep['policy_version'] and a['sampled_action'][2]==tactic
            and tactic in (2,3) and a['actual_mask'][12+tactic] and sum(a['actual_mask'])>3):
        return _seq(f)
    return None


def _phase(clock):
    if not clock['observed']:
        return 'unknown'
    windows = entry(clock['internal_id'])['attack_windows']
    if not windows:
        return 'unknown'
    t = clock['elapsed_s']
    if t<min(w['start_seconds'] for w in windows):
        return 'startup'
    if t>=max(w['end_seconds'] for w in windows):
        return 'recovery'
    if any(w['start_seconds']<=t<w['end_seconds'] for w in windows):
        return 'active'
    return 'between'


def _target_active(t, h):
    """Melee window on host, with 35 ms lead and 75 ms late-read tolerance."""
    f = t['before']
    c = f['enemy_animation_clock']
    if not c['observed']:
        return False
    left = h['interval_start']-f['sampled_at']
    right = h['interval_end']-f['sampled_at']
    return any(c['elapsed_s']+right >= w['start_seconds']-.035 and
               c['elapsed_s']+left <= w['end_seconds']+.075
               for w in entry(c['internal_id'])['attack_windows'])


def _opener(ts, i):
    """First observed tick of this opponent swing, on the same host clock."""
    while i:
        left,right = ts[i-1]['before'],ts[i]['before']
        a,b = left['enemy_animation_clock'],right['enemy_animation_clock']
        if (not left['valid'] or right['external_gap'] or not a['observed']
                or right['sampled_at']-left['sampled_at']>.05):
            return None
        if a['internal_id']!=b['internal_id'] or a['elapsed_s']-b['elapsed_s']>.10:
            return i
        i-=1
    return None


def _classify(status, dealt, taken, phase, active, hurt, target_active):
    if taken and not target_active:
        return 'unknown'
    if dealt:
        if not active or status in ('evaded','whiff'):
            return 'unknown'
        return 'trade' if taken else 'clean_hit'
    if status=='damage_observed':
        return 'unknown'  # a later debit could belong to this swing
    if taken and phase=='startup' and not active and hurt:
        return 'startup_interrupted'
    if not active:
        return 'unknown'
    if taken and phase=='active':
        return 'active_hit_taken'
    if taken and phase=='recovery':
        return {'whiff':'recovery_punish','evaded':'evaded_punish'}.get(status,'unknown')
    if not taken:
        return {'whiff':'safe_whiff','evaded':'evaded'}.get(status,'unknown')
    return 'unknown'


def _pending_remainder(previous, event, episode_id):
    """Death was observed just before a micro event that left exactly one HP.

    The terminal debit has the same sequence and timestamp as the real hit.
    Keep both records only when the independent pending observation explains
    the additional one-point debit. Repeating either is still an error.
    """
    proof = event.get('proof') or {}
    raw = proof.get('raw_terminal_event') or {}
    prior = proof.get('pending_evidence') or {}
    return (proof.get('measurement') == 'verified_mod_effective_remaining_hp'
            and proof.get('variant') == 'pending_death_before_micro_terminal_edge'
            and proof.get('logical_old') == proof.get('original_life_remaining') == event['amount'] == 1
            and proof.get('logical_new') == 0 and previous.get('source') == 'hp_micro'
            and prior.get('measurement') == 'observed_death_pending_next_micro_detection'
            and prior.get('episode_id') == episode_id and raw.get('kind') == 'damage'
            and raw.get('reliable_interval') is True and raw.get('event_seq') is not None
            and raw.get('event_seq') == event.get('event_sequence') == previous.get('event_sequence')
            and raw.get('actor') == event['actor'] == prior.get('actor') == previous['actor']
            and raw.get('identity') is not None
            and raw.get('identity') == prior.get('identity') == event.get('identity') == previous.get('identity')
            and raw.get('max_hp') is not None
            and raw.get('max_hp') == prior.get('max_hp') == event.get('max_hp') == previous.get('max_hp')
            and raw.get('old') == previous['amount'] + 1 == prior.get('unsettled_original_hp')
            and raw.get('new') == 1 and raw.get('at') is not None
            and raw['at'] == previous['interval_end'] == event['interval_start'] == event['interval_end']
            and prior.get('observed_at') is not None
            and previous['interval_start'] <= prior['observed_at'] <= raw['at'])


def _matched_damage(t, debit):
    """The raw, reliable HP edge must independently explain the sole debit."""
    stream = t['after']['hp_micro']
    edges = stream.get('events') or ()
    if len(edges) != 1 or not stream.get('complete'):
        return False
    h = edges[0]
    start = (stream.get('start') or {}).get('enemy') or {}
    end = (stream.get('end') or {}).get('enemy') or {}
    return (h.get('reliable_interval') is True and h.get('kind') == 'damage'
            and debit['actor'] == h.get('actor') == 'enemy' and debit['source'] == 'hp_micro'
            and h.get('event_seq') is not None and h['event_seq'] == debit.get('event_sequence')
            and start.get('valid') and end.get('valid')
            and start.get('identity') == end.get('identity') == h.get('identity') == debit['identity']
            and start.get('max_hp') == end.get('max_hp') == h.get('max_hp') == debit['max_hp']
            and h.get('previous_sample_at') == debit['interval_start']
            and h.get('at') == debit['interval_end']
            and 0 < h['at'] - h['previous_sample_at'] <= .020
            and start.get('hp') == h.get('old') and end.get('hp') == h.get('new')
            and type(h.get('old')) is int and type(h.get('new')) is int
            and 0 < h['new'] < h['old'] <= debit['max_hp'] and h['old']-h['new'] == debit['amount'])


def _confirmed_running_hit(ts, span, record, decision, verdicts, active, debits):
    """Retain a clean running hit through a short loss of the internal phase.

    Only the public animation identity may bridge a gap. Neither an active
    frame nor a decision can be inferred inside it. All original interval,
    damage, episode and action checks still apply in _audit.
    """
    anim = span['animation']
    tactic = {27032200: 2, 27032210: 3}.get(anim)
    if (not tactic or not decision or not record or record['tactic'] != tactic
            or record.get('expected_match') is not True or record.get('onset_kind') != 'animation_id_entry'
            or len(debits) != 1 or not active or len(verdicts) != 1):
        return False
    v = verdicts[0]
    if (v['status'] != 'unknown' or v.get('reason') != 'unreliable_animation_clock'
            or v['kind'] != ('light_whiff' if tactic == 2 else 'attack_whiff')):
        return False
    lo,hi = span['first'],span['last']
    start = ts[lo]['before']
    source = decision['before']
    clock = start['self_animation_clock']
    onset = record.get('result_clock') or {}
    if (not source['valid'] or source['external_gap'] or not source['self_animation_clock']['observed']
            or not 0 < start['sampled_at']-source['sampled_at'] <= .2
            or not clock['observed'] or _phase(clock) != 'startup' or not 0 <= clock['elapsed_s'] <= .1
            or onset.get('animation_id') != anim or onset.get('elapsed_s') != clock['elapsed_s']
            or not clock.get('duration_s') or onset.get('duration_s') != clock['duration_s']):
        return False
    hit,debit = debits[0]
    # Require a directly seen active frame at the debit or one tick before.
    if (not _matched_damage(ts[hit],debit)
            or not any(hit-k in (0,1) and 0 <= debit['interval_end']-ts[k]['before']['sampled_at'] <= .08
                       for k in active)):
        return False
    keys = ('self_identity','enemy_identity','self_max_hp','enemy_max_hp')
    if (any(source.get(k) is None for k in keys)
            or source['self_identity'] == source['enemy_identity']):
        return False
    source_index = lo - (_seq(start)-_seq(source))
    if not 0 <= source_index < lo or ts[source_index] is not decision:
        return False
    for i in range(source_index,lo):
        t = ts[i]
        a,b = t['before'],t['after']
        if (not a['valid'] or a['external_gap'] or b['sample_id'] != ts[i+1]['before']['sample_id']
                or a['episode_id'] != start['episode_id'] or not 0 < b['sampled_at']-a['sampled_at'] <= .05
                or not b['hp_micro']['complete'] or b['hp_micro'].get('events') != []
                or any(a.get(k) != source[k] or b.get(k) != source[k] for k in keys)
                or t.get('round_phase') != 'combat' or not t['trainable']
                or (i != source_index and t['action']['sampled_action'][2] != 0)):
            return False
    prev = None
    missing = 0
    for i in range(lo,hi+1):
        t = ts[i]
        a,b = t['before'],t['after']
        if (any(a.get(k) != source[k] or b.get(k) != source[k] for k in keys)
                or _seq(a) != _seq(start)+i-lo or _seq(b) != _seq(a)+1
                or t.get('round_phase') != 'combat' or not t['trainable']
                or (i != hit and b['hp_micro'].get('events') != [])
                or (i > lo and ts[i-1]['after']['self_animation_clock'] != a['self_animation_clock'])):
            return False
        c = a['self_animation_clock']
        if c.get('speed') != 1. or c.get('animation_a_observed') is not True:
            return False
        if c['observed'] is False:
            if (c.get('status') != 'unavailable' or c.get('internal_id') is not None
                    or c.get('elapsed_s') is not None or c.get('duration_s') is not None):
                return False
            missing += 1
            continue
        phase = c.get('elapsed_s')
        if (c['observed'] is not True or c.get('status') != 'observed' or c.get('internal_id') != anim
                or c.get('duration_s') != clock['duration_s'] or not isinstance(phase,(int,float))
                or not isfinite(phase) or not 0 <= phase <= c['duration_s']):
            return False
        if prev is not None:
            j,old = prev
            dt = a['sampled_at'] - ts[j]['before']['sampled_at']
            # At 30 Hz allow up to four consecutive missing reads, never a
            # reset, freeze across a hole, or a jump to another attack phase.
            if (i-j>5 or not 0<dt<=.18 or phase<old or abs(phase-old-dt)>.045
                    or (i-j>1 and phase==old)):
                return False
            if i-j>1:
                # Public A/B lag the internal clock at a real transition.
                # Require both layers throughout the hole and its endpoints.
                # A running layer may fade out only during verified startup.
                allowed = {anim}
                if _phase(c)=='startup' and _phase(ts[j]['before']['self_animation_clock'])=='startup':
                    allowed.add(10020210)
                for k in range(j,i+1):
                    public = ts[k]['before']['self_animation_clock']
                    ids = {public.get('animation_a'),public.get('animation_b')}
                    if anim not in ids or not ids <= allowed:
                        return False
        prev = i,phase
    # Bound cumulative missing time to six nominal 30 Hz ticks per swing.
    return 0 < missing <= 6 and prev is not None and prev[0] == hi


def _audit(episode, number, ts, confirmations):
    ident = episode['episode_id']
    require(len(ts)==episode['steps'] and ts[-1]['terminated'] and episode['terminal']
            and not episode['truncated'] and episode['opponent_style']=='human335_v1',
            'incomplete host episode')
    decisions = {t['action']['action_id']:t for t in ts}
    require(len(decisions)==len(ts), 'repeated host action')
    statuses = defaultdict(set)
    verdicts = defaultdict(list)
    observed = []
    ledger = []
    totals,seen = Counter(),{}
    for i,t in enumerate(ts):
        f = t['before']
        clock = f['self_animation_clock']
        observed.append(dict(slots=[dict(valid=f['valid'],animation_clock_observed=clock['observed'],
            animation_internal_id=clock['internal_id'],animation_elapsed_seconds=clock['elapsed_s'])]))
        for result in t.get('combat_preference_audit') or ():
            if result['kind'] in ('light_whiff','attack_whiff') and result['status']!='pending':
                statuses[result['decision_action_id']].add(result['status'])
                verdicts[result['decision_action_id']].append(result)
        damage = [h for h in t['hp_events'] if h['scope']=='combat' and h['kind']=='damage']
        for h in damage:
            key = (h.get('event_sequence',h['interval_end']),h['actor'])
            # The mod can leave 1 HP. Its separate, verified death settlement
            # references the same micro event. Do not discard or double that hit.
            if key in seen and h.get('source')=='terminal_settlement':
                prev=seen[key]
                proof=h.get('proof') or {}
                raw=proof.get('raw_micro_event') or {}
                if (proof.get('measurement')=='verified_mod_effective_remaining_hp'
                        and proof.get('variant')=='death_floor_one'
                        and prev.get('source')=='hp_micro' and raw.get('reliable_interval') is True
                        and raw.get('actor')==h['actor'] and raw.get('event_seq')==key[0]
                        and raw.get('identity')==h.get('identity')==prev.get('identity')
                        and raw.get('max_hp')==h.get('max_hp')==prev.get('max_hp')
                        and raw.get('old')==prev['amount']+1 and raw.get('new')==h['amount']==1
                        and raw.get('at')==prev['interval_end']==h['interval_start']<h['interval_end']):
                    key=(*key,'death_floor_one')
                elif _pending_remainder(prev, h, ident):
                    key=(*key,'pending_exact_floor_one')
            require(key not in seen and h['amount']>0 and h['actor'] in ('self','enemy'),
                    'bad or duplicate damage event')
            seen[key]=h
            totals[h['actor']]+=h['amount']
        ledger.append(damage)
    accounted = totals['self']==episode['damage_taken'] and totals['enemy']==episode['damage_dealt']
    for span in _spans(observed):
        lo,hi = span['first'],span['last']
        frame = ts[lo]['before']
        anim = span['animation']
        r = confirmations.get((frame['sampled_at'],anim))
        source = _source(r,decisions,episode)
        aid = r['action_id'] if r else None
        values = statuses.get(aid,set())
        status = next(iter(values)) if len(values)==1 else 'unknown'
        indices = range(lo,hi+1)
        active = [i for i in indices if _phase(ts[i]['before']['self_animation_clock'])=='active']
        debits = [(i,h) for i in indices for h in ledger[i]]
        own = [(i,h) for i,h in debits if h['actor']=='self']
        dealt = sum(h['amount'] for _,h in debits if h['actor']=='enemy')
        taken = sum(h['amount'] for _,h in own)
        f = ts[own[0][0]]['before'] if own else None
        phase = _phase(f['self_animation_clock']) if f else None
        foe = f['enemy_animation_clock'] if f else None
        hurt = bool(own) and any(
            c['observed'] and (5000<=c['internal_id']<6000 or c['internal_id'] in (60502,10060502))
            for c in [t['after']['self_animation_clock'] for t in ts[own[0][0]:own[0][0]+3]])
        reliable = accounted and all(
            ts[i]['before']['valid'] and not ts[i]['before']['external_gap']
            and ts[i]['after']['valid'] and not ts[i]['after']['external_gap']
            and ts[i]['after']['hp_micro']['complete']
            and ts[i]['before']['episode_id']==ts[i]['after']['episode_id']==ident
            and 0<ts[i]['after']['sampled_at']-ts[i]['before']['sampled_at']<=.05
            and (i==lo or ts[i-1]['after']['sample_id']==ts[i]['before']['sample_id'])
            for i in indices)
        reliable &= all(h['source']=='hp_micro' and h['identity']==frame[h['actor']+'_identity']
                        and h['max_hp']==frame[h['actor']+'_max_hp']
                        and ts[i]['before']['sampled_at']-.005 <= h['interval_start'] <= h['interval_end']
                        <= ts[i]['after']['sampled_at']+.005 for i,h in debits)
        reliable &= all(any(-.04<=h['interval_end']-ts[k]['before']['sampled_at']<=.15 for k in active)
                        for _,h in debits if h['actor']=='enemy')
        if span['kind'] in ('unmapped','skill','standing_heavy'):
            reliable = False
        gaps = [_seq(ts[i]['before']) for i in indices if not ts[i]['before']['self_animation_clock']['observed']]
        if gaps:
            reliable = (reliable and source is not None
                        and _confirmed_running_hit(ts,span,r,decisions[aid],verdicts[aid],active,debits))
        target = all(_target_active(ts[i],h) for i,h in own)
        opening = _opener(ts,own[0][0]) if own and target else None
        relation = None
        if opening is not None and active:
            relation = ('before' if opening<active[0] else
                        'after' if opening>active[-1] else 'during')
        kind = _classify(status,dealt,taken,phase,active,hurt,target) if reliable else 'unknown'
        valid = source is not None and kind!='unknown'
        net = dealt/frame['enemy_max_hp']-taken/frame['self_max_hp']
        decision = decisions.get(aid) if source is not None else None
        snapshot = decision['before']['enemy_animation_clock'] if decision else {}
        mask = decision['action']['actual_mask'] if decision else None
        yield dict(round=number,episode=ident,animation=anim,attack=span['kind'],first_sequence=_seq(frame),
            last_sequence=_seq(ts[hi]['before']),first_time=frame['sampled_at'],
            decision_sequence=source,decision_id=aid,policy_version=episode['policy_version'],
            decision_enemy_animation=snapshot.get('internal_id') if snapshot.get('observed') else None,
            decision_enemy_phase_s=snapshot.get('elapsed_s') if snapshot.get('observed') else None,
            decision_allow_wait=mask[12] if mask else None,decision_allow_roll=mask[13] if mask else None,
            valid=valid,kind=kind,phase=phase,dealt=dealt,taken=taken,net=net if valid else None,
            status=status,accounted=accounted,enemy_animation=foe['internal_id'] if foe else None,
            taken_sequence=_seq(f) if f else None, self_phase_s=f['self_animation_clock']['elapsed_s'] if f else None,
            enemy_start_sequence=_seq(ts[opening]['before']) if opening is not None else None,
            enemy_start_vs_active=relation,
            enemy_phase_s=foe['elapsed_s'] if foe else None,enemy_active_near_damage=bool(own) and target,
            hurt_observed=hurt,active_sequences=[_seq(ts[i]['before']) for i in active],
            damage_sequences=[_seq(ts[i]['before']) for i,_ in debits],
            **({'verified_running_clock_gaps': gaps} if gaps and valid else {}))


def risks(run: Path) -> list[dict]:
    """One row per host attack, including unconfirmed attacks for auditing.

    Use only valid rows. 'Recovery' is where the debit landed, not when the
    opponent reacted. The accounting interval ends when this animation ends.
    """
    run = Path(run)
    episodes = list(lines(run/'episodes.jsonl'))
    confirm = _records(run/'events.jsonl')
    ts = (t for t in lines(run/'transitions.jsonl') if t.get('event')=='transition')
    groups = groupby(ts,key=lambda t:t['before']['episode_id'])
    results = []
    require(len({e['episode_id'] for e in episodes})==len(episodes)>0,'missing or repeated episode')
    for number,(e,(ident,rows)) in enumerate(zip(episodes,groups,strict=True),1):
        require(e['episode_id']==ident,'unmatched host episodes')
        results.extend(_audit(e,number,list(rows),confirm))
    pair = run/'outcome_fit/pair.npz'
    if pair.exists():
        import numpy as np
        with np.load(pair,allow_pickle=False) as z:
            matches = Counter((rid,int(seq)) for rid,seq,side in
                              zip(z['request_id'],z['sequence'],z['side'],strict=True) if side==0)
        for row in results:
            if matches[(row['decision_id'],row['decision_sequence'])]!=1:
                row.update(decision_sequence=None,valid=False,net=None)
    return results
