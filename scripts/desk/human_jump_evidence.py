"""Offline tactical evidence only. Never repair a censored transition or relabel a click."""
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from pvpbot2.attack_facing_gate import GUARD_ORIGIN_RULE, capture_facing
from scripts.desk.experience_data import lines, read, targets, WINDOWS
from scripts.desk.human_legality import _edges, _motions


def _later_masks(run, rounds, wanted):
    """Recover masks omitted when a physical button was already held.

    Called only by the isolated offline worker. Replay the original mask calculation
    with the original held input, including the earlier press. Never suppress it.
    """
    from pvpbot2.full_pvp_env import FullPVPBackend
    from scripts.desk.human_outcome_data import _reconstruct
    original = FullPVPBackend.action_masks
    found = {}

    def inspect(self):
        mask = original(self)
        row = self.local.row
        if row['sequence'] in wanted:
            found[row['sequence']] = bool(mask[14])
        return mask

    source = Path(read(run/'outcome_fit/pair.json')['source'])
    with TemporaryDirectory() as tmp, patch.object(FullPVPBackend, 'action_masks', inspect):
        _reconstruct(source, run/'human_partner', Path(tmp)/'labels', rounds)
    return found


def _conflict(events, first, last, click, onset, redundant):
    for event in events:
        if event['last_sequence'] < first or event['first_sequence'] > last:
            continue
        reason = event['reason']
        if reason == 'unverified_jump_light' and event.get('animation') == 27033050:
            if event.get('physical_at') == click and event.get('animation_start') == onset:
                continue
        if reason == 'unsupported_press_mouse_left' and event.get('physical_at') == click:
            continue
        if (reason,event.get('physical_at')) in redundant:
            continue
        if (reason == 'unverified_landing' and event.get('animation') in (27033070,27033071)
                and event['start'] > onset):
            continue
        return True
    return False


def _case(rows, edges, incidents, start, times, motions):
    """Require one uninterrupted running jump, one physical R1 and one clean hit."""
    begin = times[start]
    end = int(np.searchsorted(times, begin + 1.0))
    if end >= len(rows):
        return
    span = rows[start:end+1]
    if any(not r['slots'][0].get('animation_clock_observed') for r in span):
        return
    bodies = [(i,a) for i,_,a in motions if start < i <= end]
    if [a for _,a in bodies[:2]] != [10202030,27033050]:
        return
    if any(a not in (27033070,27033071) for _,a in bodies[2:]):
        return
    takeoff, attack = bodies[0][0], bodies[1][0]
    last_attack = next(j for i,j,_ in motions if i==attack)
    redundant = {(p['reason'],p['physical_at']) for p in incidents
                 if p.get('redundant_during_committed_swing')
                 and p['reason'] in ('unsupported_press_mouse_left','unsupported_press_mouse_right')
                 and rows[attack]['sequence'] <= p['first_sequence'] <= p['last_sequence']
                     <= rows[last_attack]['sequence']}
    keys = [(e['at'],key) for e,key,down in edges if down and begin <= e['at'] <= times[end]
            and ('unsupported_press_'+key,e['at']) not in redundant]
    if [key for _,key in keys] != ['vk_70','mouse_left']:
        return
    jump, click = [at for at,_ in keys]
    if not (begin <= jump < times[start+1] <= times[takeoff] <= click < times[attack]
            and times[takeoff]-jump <= .55 and times[attack]-click <= .55):
        return
    if _conflict(incidents, span[0]['sequence'], span[-1]['sequence'], click, times[attack], redundant):
        return
    hits = [e for r in span[1:] for e in (r.get('hp_micro') or {}).get('events',[])
            if e['kind']=='damage' and begin < e['at'] <= begin+1.]
    if not hits or any(e['actor']!='enemy' or e['at'] < max(begin+.5,times[attack]) for e in hits):
        return
    # No terminal bootstrap or shortened horizon. Verify every tick and micro-event.
    gain, valid, audit = targets(span, [-1,-1])
    h = WINDOWS.index(1.)
    if not valid[0,h] or audit['gaps'] or not gain[0,h,0] > gain[0,h,1]:
        return
    options = []
    for r in rows[takeoff:attack]:
        if r['read_ended'] <= click:
            continue
        facing = capture_facing(dict(r,mode='combat'),now=r['read_ended'],rule=GUARD_ORIGIN_RULE)
        if facing['jumping_aligned']:
            options.append((r['sequence'],r['read_ended'],facing['angle_degrees']))
    if options:
        return dict(sequence=span[0]['sequence'], jump_at=jump, click_at=click,
                    takeoff_sequence=rows[takeoff]['sequence'], attack_sequence=rows[attack]['sequence'],
                    attack_at=float(times[attack]), hit_at=hits[0]['at'], window_s=1.,
                    damage=sum(e['old']-e['new'] for e in hits), net=float(gain[0,h,0]-gain[0,h,1]),
                    options=options)


def jumps(run: Path, arrays: dict, incidents: list) -> list[dict]:
    """Return proposal evidence for F. Later masks are opportunities, never R1 targets."""
    run = Path(run)
    idx = {int(s):i for i,s in enumerate(arrays['sequence'])
           if arrays['side'][i]==1 and arrays['human'][i] and not arrays['validation'][i]}
    choices = {s:i for s,i in idx.items() if arrays['actions'][i,2]==12
               and arrays['masks'][i,24] and arrays['origin'][i]=='physical_edge'}
    if not choices:
        return []
    groups = defaultdict(list)
    for row in lines(run/'human_partner/samples.jsonl'):
        state = row['input']
        if state.get('control_owner')=='human' and state.get('human_capture_phase')=='human_combat':
            groups[state['human_round']].append(row)
    edges = _edges(lines(run/'human_partner/human_inputs.jsonl'))
    cases = []
    known = {s:bool(arrays['masks'][i,14]) for s,i in idx.items()}
    for num, rows in groups.items():
        times = np.array([r['read_ended'] for r in rows])
        motions = _motions(rows)
        for i,r in enumerate(rows):
            seq = r['sequence']
            if seq not in choices or r['slots'][0].get('animation_internal_id')!=10020210:
                continue
            event = _case(rows, edges[num], [p for p in incidents if p['round']==num],i,times,motions)
            if event:
                cases.append(dict(event,index=choices[seq],round=num))
    missing = {s for e in cases if not any(known.get(k) for k,_,_ in e['options'])
               for s,_,_ in e['options'] if s not in known}
    if missing:
        known.update(_later_masks(run, sorted(groups), missing))
    out = []
    for event in cases:
        for seq,at,angle in sorted(event.pop('options'),key=lambda o:o[0] not in idx):
            if known.get(seq):
                out.append(dict(event, light_index=idx.get(seq), light_sequence=seq, light_available_at=at,
                                angle_degrees=angle, physical_click_is_target=False))
                break
    return out
