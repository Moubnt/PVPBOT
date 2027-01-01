"""Read-only frozen partner audit, using the partner clock exclusively.

python -B scripts/desk/audit_frozen_heavy.py RAW_DIR [--round 1] [--details]

RAW_DIR may be one partner directory, its parent, or a batch of such parents.
The only inputs are samples.jsonl and opponent_private.jsonl. No game imports.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path


RUN = {10020210, 2020210}
KIND = {27032210: 'running_heavy', 27032200: 'running_light',
        27033230: 'jumping_heavy', 27033240: 'jumping_heavy', 27033250: 'jumping_heavy',
        27032500: 'standing_heavy', 27032501: 'standing_heavy', 27032505: 'standing_heavy',
        27032510: 'standing_heavy', 27032515: 'standing_heavy'}
# Current rapier animation clock. These windows do not prove a hit.
WINDOW = {27032210: (16/30, 19/30), 27032200: (16/30, 20/30)}


def _lines(path):
    with path.open(encoding='utf-8-sig') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def _put(mapping, key, value):
    if key in mapping:
        raise ValueError(f'duplicate event {key}')
    mapping[key] = value


def _private(records):
    decisions, proofs, physical, retired = {}, {}, {}, {}
    confirmations = defaultdict(list)
    ids = set()
    for r in records:
        event = r.get('event')
        if event == 'full_tactic_decision':
            _put(proofs, r['action_id'], r.get('heavy_tap_scope_proof') or {})
        elif event == 'actuator_decision':
            _put(physical, r['action_id'], (r.get('physical_action') or [None]*3)[2])
        elif event == 'frozen_model_decision':
            if len(r['sampled_action']) != 3 or len(r['actual_mask']) != 28:
                raise ValueError('unexpected action or mask dimensions')
            if r['observation_sequence'] in ids:
                raise ValueError('duplicate decision sequence')
            ids.add(r['observation_sequence'])
            _put(decisions, r['decision_id'], r)
        elif event in ('full_tactic_confirmation', 'tactic_confirmation'):
            c = r['record']
            anim = (c.get('result_clock') or {}).get('animation_id')
            if (anim in KIND and c.get('event') in ('attack_animation_confirmed','tactic_confirmed')
                    and c.get('status') in ('attack_animation_confirmed','confirmed')
                    and c.get('onset_kind') in ('animation_id_entry','same_id_phase_restart')):
                confirmations[c['observed_at'], anim].append(c)
        elif event == 'frozen_model_round_retired':
            _put(retired, (r['run_id'], r['round_id']), r.get('metadata') or {})
    if len({r['run_id'] for r in decisions.values()}) != 1:
        raise ValueError('expected one run with recorded decisions per partner directory')
    return decisions, proofs, physical, confirmations, retired


def _sample(row):
    own, enemy = row['slots'][:2]
    phase = own.get('animation_elapsed_seconds')
    good = (own.get('valid') and own.get('animation_clock_observed')
            and isinstance(phase, (int,float)) and math.isfinite(phase) and phase >= 0)
    micro = row.get('hp_micro') or {}
    damage = []
    ok = bool(micro.get('complete') and not row.get('external_gap'))
    for event in micro.get('events', ()):
        if event['kind'] != 'damage':
            continue
        slot = {'self':own, 'enemy':enemy}.get(event['actor'])
        if (not slot or not event.get('reliable_interval') or event.get('identity') != slot.get('local_id')
                or not event.get('event_seq') or event['old'] <= event['new']):
            ok = False
            continue
        damage.append(dict(seq=row['sequence'], actor=event['actor'], event_seq=event['event_seq'],
                           amount=event['old']-event['new'], at=event['at']))
    coords = [s.get(k) for s in (own,enemy) for k in ('position_x','position_z')]
    distance = None
    if all(isinstance(n,(float,int)) and math.isfinite(n) for n in coords):
        distance = round(math.dist(coords[:2],coords[2:]),3)
    return dict(seq=row['sequence'], at=row['read_ended'], mode=row['mode'], ok=ok,
                animation=own.get('animation_internal_id') if good else None,
                phase=phase if good else None, damage=damage, distance=distance,
                held=sorted((row.get('input') or {}).get('held') or ()),
                pair=(own.get('local_id'),enemy.get('local_id')),
                enemy=enemy.get('animation_internal_id') if enemy.get('animation_clock_observed') else None)


def _spans(frames):
    """A phase restart is a new action. No confirmation or full wind-down required."""
    current = None
    for i,f in enumerate(frames):
        a = f['animation']
        if a is None:
            continue
        if current:
            start,last = current
            prior = frames[last]
            if a == prior['animation'] and not (f['phase'] < .2 and prior['phase']-f['phase'] > .10):
                current = start,i
                continue
            if a in (27032501,27032505,27032515) and KIND.get(prior['animation'])=='standing_heavy':
                current = start,i
                continue
            yield start,last
            current = None
        if a in KIND and f['mode'] == 'opponent':
            current = i,i
    if current:
        yield current


def _swing(frames, lo, hi, records, confirmed):
    start, last = frames[lo], frames[hi]
    anim = start['animation']
    linked = [c for c in confirmed.get((start['at'],anim),())
              if c['action_id'] in records and c['source_at']==records[c['action_id']]['at']
              and c['source_at'] <= start['at']]
    link = linked[0] if len(linked)==1 else None
    d = records[link['action_id']] if link else None
    # HP micro intervals terminate on the next sample. Debit the preceding
    # observed animation, never the animation that starts after that interval.
    segment = frames[lo:hi+1]
    after = frames[lo+1:hi+2]
    reliable = bool(len(after)==len(segment) and all(
        x['animation'] is not None and x['pair']==y['pair'] and y['ok']
        and x['seq']+1==y['seq'] and 0 < y['at']-x['at'] <= .05
        and all(x['at'] < h['at'] <= y['at'] for h in y['damage'])
        for x,y in zip(segment,after)))
    damage = [e for f in after for e in f['damage']]
    reliable &= len({e['event_seq'] for e in damage})==len(damage)
    totals = Counter()
    for e in damage:
        totals[e['actor']] += e['amount']
    window = WINDOW.get(anim)
    active = [f for f in segment if window and f['phase'] is not None
              and window[0]<=f['phase']<window[1]]
    return dict(kind=KIND[anim], animation=anim, first_sequence=start['seq'], last_sequence=last['seq'],
                first_phase=start['phase'], last_phase=last['phase'], start_distance_m=start['distance'],
                enemy_at_start=start['enemy'], ended=hi+1<len(frames) and frames[hi+1]['animation'] is not None,
                active_sequences=[f['seq'] for f in active],
                active_distance_m=active[0]['distance'] if active else None,
                decision_id=d['id'] if d else None, decision_sequence=d['sequence'] if d else None,
                origin=d['origin'] if d else 'unattributed', expected_match=link.get('expected_match') if link else None,
                confirmed_request=bool(d and d['requested'] and d['physical']==3 and link['tactic']==3
                                       and link.get('expected_match') is True),
                hp_interval_verified=reliable, damage=damage,
                dealt_during=totals['enemy'] if reliable else None, taken_during=totals['self'] if reliable else None)


def _round(key, rows, ds, proofs, physical, confirmed, retired):
    versions = {d['policy_version'] for d in ds}
    if len(versions)!=1:
        raise ValueError('multiple policy versions in one round')
    records = {}
    counts, reasons = Counter(), Counter()
    for d in ds:
        seq, aid = d['observation_sequence'],d['decision_id']
        f = rows.get(seq)
        if not f or f['at'] != d['observation_at']:
            raise ValueError(f'partner clock mismatch at {seq}')
        proof = proofs.get(aid,{})
        if proof and (proof.get('source_sequence')!=seq or proof.get('source_at')!=f['at']):
            raise ValueError(f'heavy source mismatch at {seq}')
        policy = (d['decision_origin']=='frozen_policy' and d['opponent_style']=='frozen_model'
                  and d['learning'] is False and f['mode']=='opponent')
        open_ = bool(d['actual_mask'][15])
        tactic = d['sampled_action'][2]
        requested = (tactic==3 and not d['cancelled'] and (d.get('request') or {}).get('action_id')==aid)
        target = proof.get('expected_animation_id')
        source = ('running' if proof.get('kind')=='running' and target==27032210 else
                  'jumping' if proof.get('kind')=='jumping' and KIND.get(target)=='jumping_heavy' else 'other')
        record = dict(id=aid, sequence=seq, at=f['at'], origin=d['decision_origin'], frozen=policy,
                      tactic=tactic, requested=requested, cancelled=d['cancelled'], physical=physical.get(aid),
                      animation=f['animation'], held=f['held'], mask15=open_, source=source,
                      allowed=proof.get('heavy_tap_allowed'), reason=proof.get('reason','no_proof'),
                      expected=target, distance_m=f['distance'])
        records[aid] = record
        if not policy:
            counts['non_frozen_decisions']+=1
            continue
        reasons[record['reason']]+=1
        counts['decisions']+=1
        counts['run_body']+=int(f['animation'] in RUN)
        counts['run_with_space_and_direction']+=int(f['animation'] in RUN and 'space' in f['held']
                                                   and bool(set(f['held']) & set('wasd')))
        counts['running_scope_allowed']+=int(source=='running' and bool(record['allowed']))
        counts['mask15_open']+=int(open_)
        counts['heavy_sampled']+=int(tactic==3)
        counts['heavy_requested']+=int(requested)
        counts['physical_heavy']+=int(record['physical']==3)
        counts['blocked_heavy_choice']+=int(tactic==3 and not open_)
        for name in ('running','jumping','other'):
            counts[name+'_open']+=int(open_ and source==name)
            counts[name+'_requested']+=int(requested and source==name)
    first, last = ds[0]['observation_sequence'], ds[-1]['observation_sequence']
    # Also scan the samples between slow policy ticks and beyond its final
    # decision, until the partner leaves combat or the recording ends.
    while first-1 in rows and rows[first-1]['mode']=='opponent':
        first-=1
    while last+1 in rows and rows[last+1]['mode']=='opponent':
        last+=1
    frames = [rows[i] for i in range(first,last+1) if i in rows]
    swings = [_swing(frames,i,j,records,confirmed) for i,j in _spans(frames)]
    for name in set(KIND.values()):
        counts[name+'_actual'] = sum(s['kind']==name for s in swings)
    counts['running_heavy_confirmed'] = sum(
        s['kind']=='running_heavy' and s['confirmed_request'] and records[s['decision_id']]['frozen']
        and records[s['decision_id']]['mask15'] and records[s['decision_id']]['source']=='running'
        for s in swings)
    counts['running_heavy_active_seen'] = sum(s['kind']=='running_heavy' and bool(s['active_sequences'])
                                              for s in swings)
    meta = retired.get(key,{})
    return dict(round=key[1], policy_version=next(iter(versions)), first_sequence=first, last_sequence=last,
                seconds=round(frames[-1]['at']-frames[0]['at'],3), retired=key in retired,
                death_latched_partner_host=meta.get('original_life_dead_latched'),
                origins=Counter(d['decision_origin'] for d in ds), counts=counts, reasons=reasons,
                decisions=[d for d in records.values() if d['mask15'] or d['tactic']==3 or d['physical']==3
                           or d['animation'] in RUN or d['allowed']], swings=swings)


def _total(items):
    result = Counter()
    for row in items:
        result.update(row)
    return dict(result)


def audit(folder: Path, round_id=None) -> dict:
    folder = Path(folder)
    if (folder/'partner').is_dir():
        folder = folder/'partner'
    decisions, proofs, physical, confirm, retired = _private(_lines(folder/'opponent_private.jsonl'))
    by_round = defaultdict(list)
    for d in decisions.values():
        if round_id is None or d['round_id']==round_id:
            by_round[d['run_id'], d['round_id']].append(d)
    if not by_round:
        raise ValueError('round not found')
    samples = {}
    for r in _lines(folder/'samples.jsonl'):
        if r['mode'] in ('opponent','lock_recovery'):
            _put(samples,r['sequence'],_sample(r))
    games = [_round(k,samples,sorted(ds,key=lambda d:d['observation_sequence']),proofs,physical,confirm,retired)
             for k,ds in sorted(by_round.items())]
    if any(a['last_sequence']>=b['first_sequence'] for a,b in zip(games,games[1:])):
        raise ValueError('ambiguous overlapping partner rounds')
    return dict(run_id=next(iter(by_round))[0], rounds=len(games),
                counts=_total(g['counts'] for g in games), reasons=_total(g['reasons'] for g in games),
                games=games)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--round',type=int)
    parser.add_argument('--details',action='store_true',help='include source ticks and each observed swing')
    args = parser.parse_args()
    folders = ([args.folder] if (args.folder/'samples.jsonl').is_file() or (args.folder/'partner').is_dir()
               else sorted(f.parent for f in args.folder.glob('*/partner/opponent_private.jsonl')))
    if not folders:
        parser.error('no partner packet found')
    runs = [audit(folder,args.round) for folder in folders]
    if not args.details:
        for r in runs:
            r['versions'] = Counter(str(g['policy_version']) for g in r.pop('games'))
    print(json.dumps(dict(counts=_total(r['counts'] for r in runs),runs=runs),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
