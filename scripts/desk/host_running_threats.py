"""Offline, host-clock running R2 audit. The observed hit window is not a hit predictor."""
from collections import defaultdict
from pathlib import Path

from scripts.desk.experience_data import lines


RUNNING_HEAVY = 27032210
ROLL = {27110, 27111, 27112, 27113}
# Current two-handed rapier TAE 16..19, in 30 Hz animation time.
START, END = 16/30, 19/30
TICK = 1/30


def _seq(frame):
    return int(frame['sample_id'].rsplit(':', 1)[1])


def _clock(frame, side):
    clock = frame[side+'_animation_clock']
    if not clock.get('observed') or clock.get('elapsed_s') is None:
        return None, None
    return clock['internal_id'], clock['elapsed_s']


def _skill(animation):
    return animation is not None and 884040000 <= animation < 884041000


def _step(t):
    b, a, action = t['before'], t['after'], t['action']
    now, end = b['sampled_at'], a['sampled_at']
    mask = action['actual_mask'][12:]
    tactic = action['sampled_action'][2]
    ok = (t['trainable'] and not t['truncated'] and not t.get('interruption_reason')
          and b['episode_id'] == a['episode_id'] and _seq(a) == _seq(b)+1
          and action['from_sample_id'] == b['sample_id'] and 0 < end-now <= .05
          and now <= action['sampled_at'] <= end and mask[tactic]
          and all(f['valid'] and not f['external_gap'] and f['mode']=='combat'
                  and f['hp_micro']['complete'] for f in (b,a)))
    events = []
    for event in t['hp_events']:
        if event['kind'] != 'damage' or event.get('scope') != 'combat':
            continue
        # Check the ledger against the actual micro-sample, including the final
        # debit on a transition whose after frame may already show a new motion.
        raw = [e for e in a['hp_micro']['events'] if e.get('event_seq')==event.get('event_sequence')]
        if (event['source']!='hp_micro' or len(raw)!=1 or not raw[0]['reliable_interval']
                or raw[0]['kind']!='damage' or raw[0]['actor']!=event['actor']
                or raw[0]['identity']!=b[event['actor']+'_identity']
                or raw[0]['old']-raw[0]['new']!=event['amount']
                or not now < raw[0]['at'] == event['interval_end'] <= end):
            ok = False
        events.append(event)
    enemy, phase = _clock(b,'enemy')
    return dict(seq=_seq(b), at=now, end=end, chosen=action['sampled_at'],
                tactic=tactic, free=sum(mask)>1, ready=bool(mask[1]), ok=bool(ok),
                own=_clock(b,'self'), after_own=_clock(a,'self'), enemy=enemy,
                phase=phase, after_enemy=_clock(a,'enemy'), events=events,
                terminal=t['round_phase']!='combat')


def _spans(rows):
    start = last = None
    for i,r in enumerate(rows):
        if r['enemy'] is None:
            continue
        if start is not None and (r['enemy']!=RUNNING_HEAVY
                or r['phase']+.01 < rows[last]['phase'] or i-last>3):
            yield start,last
            start = None
        if r['enemy']==RUNNING_HEAVY:
            if start is None:
                start=i
            last=i
    if start is not None:
        yield start,last


def _review(rows, i, j, num):
    first = rows[i]
    prior = [r for r in rows[max(0,i-50):i] if first['at']-r['at']<=1.5]
    reasons = []
    if first['phase']>.10:
        reasons.append('late_first_observation')
    if any(_skill(r['enemy']) for r in prior):
        reasons.append('possible_lingering_skill')
    scan = []
    hits = []
    own_hits = []
    for r in rows[i:j+1]:
        if r['phase'] is not None and r['phase']>END+1e-4:
            break
        if (not r['ok'] or (scan and (scan[-1]['end']!=r['at'] or scan[-1]['seq']+1!=r['seq']))):
            reasons.append('discontinuous')
        scan.append(r)
        for e in r['events']:
            if e['actor']=='enemy':
                own_hits.append(e)
            else:
                # A micro event is between two animation reads. Allow one TAE
                # tick of clock skew in addition to that measured interval.
                if r['phase'] is None or not START-TICK-(r['end']-r['at'])-.001 <= r['phase'] <= END:
                    reasons.append('ambiguous_damage')
                hits.append(e)
        if hits or r['terminal']:
            break
    if not scan:
        return None
    if len(hits)>1:
        reasons.append('multiple_damage_events')
    last_phase = scan[-1]['phase']
    if last_phase is None:
        reasons.append('missing_enemy_clock')
        last_phase = 0.
    if not hits and last_phase < END-TICK and scan[-1]['after_enemy'][0]==RUNNING_HEAVY:
        reasons.append('incomplete')
    if not hits and last_phase < END-TICK and scan[-1]['after_enemy'][0] is None:
        reasons.append('unknown_end')
    # Sample time, not the before frame, must precede the debit. If the
    # decision falls *inside* the HP sampling interval, do not claim priority.
    cutoff = hits[0]['interval_start'] if hits else scan[-1]['end']
    decisions = [r for r in scan if r['enemy']==RUNNING_HEAVY and r['chosen'] < cutoff]
    ready = [r['seq'] for r in decisions if r['ready']]
    chosen = [r['seq'] for r in decisions if r['tactic']==1]
    attacks = [r for r in decisions if r['tactic'] in (2,3,4)]
    actual = []
    for r in scan:
        before,after = r['own'],r['after_own']
        if after[0] in ROLL and (before[0]!=after[0] or before[1]>after[1]+.01):
            if before[0] is not None or after[1]<=.05:
                actual.append(r['seq']+1)
    from scripts.desk.audit_recovery import entry
    recovery,stun,swing = [],[],[]
    for r in decisions:
        anim, phase = r['own']
        if anim is None or r['ready']:
            continue
        info=entry(anim)
        if 'Hitstun' in info['labels']:
            stun.append(r['seq'])
        elif info['attack_windows'] and not _skill(anim):
            end=max(w['end_seconds'] for w in info['attack_windows'])
            (recovery if phase>end else swing).append(r['seq'])
    interrupted = not hits and last_phase < START and scan[-1]['after_enemy'][0]!=RUNNING_HEAVY
    pending = [r for r in prior if r['tactic'] in (2,3,4) and first['at']-r['at']<=.55]
    if reasons:
        kind='unverified'
    elif interrupted:
        kind='interrupted'
    elif actual:
        kind='rolled_hit' if hits else 'rolled_no_hit'
    elif chosen:
        kind='roll_request_hit' if hits else 'roll_request_no_hit'
    elif not hits:
        kind='no_hit'
    elif ready:
        kind='roll_available_hit'
    elif any(r['free'] for r in attacks):
        kind='attacked_no_roll_window_hit'
    elif attacks or pending:
        kind='prior_commitment_hit'
    elif stun:
        kind='hitstun_hit'
    elif recovery:
        kind='recovery_hit'
    else:
        kind='no_roll_window_hit'
    return dict(round=num, first_sequence=first['seq'], animation=RUNNING_HEAVY,
                valid=not reasons, kind=kind, reasons=sorted(set(reasons)),
                damage=sum(e['amount'] for e in hits), damage_dealt=sum(e['amount'] for e in own_hits),
                hit_at=hits[0]['interval_end'] if hits else None, first_at=first['at'],
                roll_ready_sequences=ready, roll_chosen_sequences=chosen,
                actual_roll_sequences=actual, already_rolling=first['own'][0] in ROLL,
                host_attack_sequences=[r['seq'] for r in attacks if r['free']],
                forced_attack_sequences=[r['seq'] for r in attacks if not r['free']],
                sampled_attack_sequences=[r['seq'] for r in attacks],
                prior_attack_sequences=[r['seq'] for r in pending],
                attack_delay_ms=[round(1000*(r['chosen']-first['at']),1) for r in attacks if r['free']],
                attack_tactics=[r['tactic'] for r in attacks if r['free']],
                active_roll_observed=any(r['own'][0] in ROLL for r in scan if r['phase'] is not None
                                         and START-TICK<=r['phase']<=END),
                recovery_sequences=recovery, hitstun_sequences=stun, swing_sequences=swing,
                missing_host_clock_sequences=[r['seq'] for r in decisions if r['own'][0] is None])


def threats(run: Path) -> list[dict]:
    """Use the host's transition journal. Only closed, non-truncated bouts count.

    Sequence fields use the host before sample's integer suffix. The pair export
    discards forced rows and rows without usable horizons. Join by side and
    sequence, never by row number. No validation data is relabelled here.
    """
    run=Path(run)
    episodes={e['episode_id']:e for e in lines(run/'episodes.jsonl')
              if e['terminal'] and not e['truncated'] and e['boundary_kind']=='death'}
    games=defaultdict(list)
    for t in lines(run/'transitions.jsonl'):
        if t['event']=='transition' and (key:=t['before']['episode_id']) in episodes:
            games[key].append(_step(t))
    result=[]
    for key,rows in games.items():
        if len(rows)!=episodes[key]['steps']:
            continue
        for i,j in _spans(rows):
            if i and rows[i-1]['terminal']:
                continue
            result_row=_review(rows,i,j,int(key.rsplit(':',1)[1]))
            if result_row is not None:
                result.append(result_row)
    return result
