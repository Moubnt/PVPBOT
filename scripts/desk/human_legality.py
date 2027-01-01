"""Censor only the physical player's outcomes crossing unverified choices.

Confirmation is retrospective audit evidence. It never changes a sampled
action, its observation, its admissibility or the time at which it was made.
"""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from pvpbot2.attack_facing_gate import capture_facing, GUARD_ORIGIN_RULE
from scripts.audit_human_capture import physical_edge
from scripts.desk.experience_data import WINDOWS, lines, read, require, sha


ROLL = {27110, 27111, 27112, 27113}
TAKEOFF = {10202000, 10202010, 10202011, 10202012, 10202013,
           10202020, 10202021, 10202022, 10202023, 10202030}
JUMP_LIGHT = {27033030, 27033040, 27033050}
JUMP_HEAVY = {27033230, 27033240, 27033250}
LAND = {27033060, 27033070, 27033071, 27033260, 27033270, 27033271}
LIGHT = {27032000, 27032010, 27032020, 27032030, 27032040, 27032050,
         27032200, 27032300, 27032310, 27032400} | JUMP_LIGHT
HEAVY = {27032210} | JUMP_HEAVY
STANDING = {27032500, 27032501, 27032505, 27032510, 27032515}
SKILL = {884040000, 884040001}
FAMILY = {1: ROLL, 2: LIGHT, 3: HEAVY, 6: SKILL, 12: TAKEOFF}
KEYS = {'mouse_left':2, 'mouse_x2':3, 'vk_37':3, 'vk_39':6, 'mouse_x1':6,
        'vk_70':12, 'vk_32':1, 'mouse_right':10}
MOVE = {'vk_87', 'vk_65', 'vk_83', 'vk_68'}


def _motions(rows):
    """Group continuous attack phases, allowing short missing internal clocks."""
    motions = []
    previous = last = None
    for i, row in enumerate(rows):
        slot = row['slots'][0]
        a, t = slot.get('animation_internal_id'), slot.get('animation_elapsed_seconds')
        if a is None or t is None or not slot.get('animation_clock_observed'):
            continue
        if (not motions or a != previous or t+.01 < last
                or row['read_ended']-rows[motions[-1][1]]['read_ended'] > .11):
            motions.append([i, i, a])
        else:
            motions[-1][1] = i
        previous, last = a, t
    return motions


def _valid_source(row, action, mask, animation):
    d, s, tactic = action
    if tactic not in FAMILY or animation not in FAMILY[tactic]:
        return False
    if not (mask[d] and mask[9+s] and mask[12+tactic]):
        return False
    actor = row['slots'][0]
    if not actor.get('animation_clock_observed') or row.get('external_gap'):
        return False
    source = actor['animation_internal_id']
    if animation in JUMP_LIGHT | JUMP_HEAVY:
        if source not in TAKEOFF:
            return False
        # The peer names its combat stage "opponent". These rows have
        # already been restricted to human_combat and physical ownership.
        return capture_facing(dict(row, mode='combat'), now=row['read_ended'],
                              rule=GUARD_ORIGIN_RULE)['jumping_aligned']
    if animation in (27032200, 27032210):
        return d in (1,5,8) and source in (10020210, 2020210)
    return True


def _edges(raw):
    held, result = set(), defaultdict(list)
    for event in raw:
        edge = physical_edge(event)
        if edge is None:
            continue
        key, down = edge
        if down and key in held:
            continue
        if down:
            held.add(key)
        else:
            held.discard(key)
        if event.get('phase') == 'human_combat' and key not in MOVE:
            result[event['round']].append((event,key,down))
    return result


def _audit_round(rows, edges, accepted, incidents=None):
    times = np.array([r['read_ended'] for r in rows])
    require(len(times)>0 and np.all(np.diff(times)>0), 'bad human clock')
    indices = {r['sequence']:i for i,r in enumerate(rows)}
    require(len(indices)==len(rows), 'duplicate human observation')
    bad = np.zeros(len(times), bool)
    reasons, allowed = Counter(), Counter()
    def reject(i,j,reason,*,animation=None,key=None,event=None,at=None):
        bad[i:j+1] = True
        reasons[reason] += 1
        if incidents is not None:
            incidents.append(dict(round=rows[i]['input']['human_round'], reason=reason,
                first_sequence=rows[i]['sequence'], last_sequence=rows[j]['sequence'],
                start=float(times[i]), end=float(times[j]), animation=animation, key=key,
                physical_at=event.get('at') if event else None,
                animation_start=float(times[at]) if at is not None else None))
    starts = defaultdict(list)
    ends = {}
    pressed = {}
    for event,key,down in edges:
        index = max(0, int(np.searchsorted(times, event['at'],side='right'))-1)
        if down:
            starts[key].append((index,event))
            pressed[key] = index
        elif key in pressed:
            ends[key,pressed.pop(key)] = index
    motions = _motions(rows)
    observed = {(rows[i]['sequence'],anim):i for i,_,anim in motions}
    good, used = set(), set()
    for sequence,(label,mask) in accepted.items():
        i = indices[sequence]
        action = label['action']
        require(label['source_observation_end']==times[i], 'mismatched human clock')
        tactic = action[2]
        if tactic in (0,11):
            continue
        proof = label.get('proof') or {}
        event = proof.get('event') or {}
        edge = physical_edge(event) if 'message' in event else None
        animation = proof.get('actual_animation')
        j = observed.get((proof.get('confirmation_sequence'),animation))
        if (not edge or not edge[1] or KEYS.get(edge[0])!=tactic
                or (i,event) not in starts[edge[0]] or not 0<=event['at']-times[i]<=.05
                or j is None or j in good or not 0<=times[j]-event['at']<=.55
                or not _valid_source(rows[i],action,mask,animation)):
            reject(i,i,'unsupported_label',key=edge[0] if edge else None,event=event,animation=animation)
            continue
        good.add(j)
        used.add((edge[0],i))
        allowed[str(animation)] += 1
    # A matched onset may outlive an input tap. Follow it through the
    # corresponding attack/landing phases, never through a later neutral wait.
    invalid_chain = airborne = False
    for i,last,anim in motions:
        if anim in LAND:
            if invalid_chain:
                reject(i,last,'unverified_landing',animation=anim,at=i)
            airborne = False
            continue
        if anim in STANDING:
            tactic,reason = 3,'standing_heavy'
        elif anim in ROLL:
            tactic,reason = 1,'unverified_roll'
        elif anim in LIGHT:
            tactic,reason = 2,'unverified_jump_light' if anim in JUMP_LIGHT else 'unverified_light'
        elif anim in HEAVY:
            tactic,reason = 3,'unverified_jump_heavy' if anim in JUMP_HEAVY else 'unverified_run_heavy'
        elif anim in TAKEOFF:
            if airborne and i not in good:
                if invalid_chain:
                    reject(i,last,'unverified_airborne',animation=anim,at=i)
                continue
            tactic,reason = 12,'unverified_jump'
        elif anim in SKILL:
            tactic,reason = 6,'unverified_skill'
        elif 27032000<=anim<27034000 or 884040000<=anim<884041000:
            tactic,reason = -1,'unmapped_weapon_animation'
        else:
            invalid_chain = airborne = False
            continue
        airborne = anim in TAKEOFF
        invalid_chain = i not in good
        if not invalid_chain:
            continue
        sources = [(k,key,e) for key,presses in starts.items() if KEYS.get(key)==tactic
                   for k,e in presses if 0<=times[i]-e['at']<=.55 and (key,k) not in used]
        first,key,event = max(sources,key=lambda q:q[2]['at'],default=(i,None,None))
        reject(first,last,reason,animation=anim,key=key,event=event,at=i)
    for key,presses in starts.items():
        for i,event in presses:
            if (key,i) in used:
                continue
            end = ends.get((key,i),len(rows)-1)
            if key=='vk_32':
                # Release and re-press is also used to run. Do not infer a
                # successful dodge from a short tap without roll evidence.
                if times[end]-times[i] <= .32 and not any(
                        row['slots'][0].get('animation_internal_id') in (10020210,2020210)
                        for row in rows[i:end+1]):
                    reject(i,end,'unresolved_space_tap',key=key,event=event)
                continue
            # A denied press is not evidence for a legal tactic. Quarantine
            # its held interval even when no animation could be confirmed.
            reject(i,end,'unsupported_press_'+key,key=key,event=event)
    return times,indices,bad,reasons,allowed


def _crosses(times, invalid, starts):
    """Events in (t,t+h] as well as an invalid decision at t censor that horizon."""
    prefix = np.r_[0, np.cumsum(invalid)]
    end = np.searchsorted(times,times[starts,None]+np.asarray(WINDOWS),side='right')
    return prefix[end] > prefix[starts,None]


def filter_human(run: Path, arrays: dict[str,np.ndarray]) -> dict:
    run = Path(run)
    meta = read(run/'outcome_fit/pair.json')
    raw = run/'human_partner'
    require(meta['rows']==len(arrays['valid']) and tuple(meta['windows_seconds'])==WINDOWS,
            'pair length or horizons changed')
    samples,labels = defaultdict(list),defaultdict(dict)
    for row in lines(raw/'samples.jsonl'):
        inp = row['input']
        if inp.get('control_owner')=='human' and inp.get('human_capture_phase')=='human_combat':
            samples[inp['human_round']].append(row)
    events = _edges(lines(raw/'human_inputs.jsonl'))
    for split in ('train','validation'):
        folder = run/'outcome_labels'/split
        if split=='validation' and len(samples)==1 and not folder.exists():
            continue
        manifest = read(folder/'manifest.json')
        require(manifest['dataset_sha256']==sha(folder/'dataset.npz'), 'changed legal masks')
        source = read(folder/'source_rows.json')
        with np.load(folder/'dataset.npz', allow_pickle=False) as z:
            masks,actions = z['masks'],z['actions']
        require(len(masks)==len(source) and np.array_equal(actions,[x['action'] for x in source]),
                'changed human actions')
        for label,mask in zip(source,masks):
            by_seq = labels[label['round']]
            require(label['sequence'] not in by_seq,'duplicate human label')
            by_seq[label['sequence']] = (label,mask)
    roles = arrays['side']==1
    require(np.array_equal(roles,arrays['human']), 'only paired human data supported')
    before = arrays['valid'][roles].copy()
    censor = np.zeros_like(arrays['valid'])
    counts, confirmed, covered, incidents = Counter(), Counter(), set(), []
    for game in meta['samples_by_game']:
        if game['side']!=1:
            continue
        num = int(game['episode'].rsplit(':',1)[1])
        require(num not in covered and num in samples, 'unknown human bout')
        covered.add(num)
        idx = np.flatnonzero(roles & (arrays['game_id']==game['game_id']))
        require(len(idx)==game['choices'], 'lost human rows')
        round_incidents=[]
        times,indices,bad,reasons,allowed = _audit_round(samples[num],events[num],labels[num],round_incidents)
        incidents.extend(round_incidents)
        # Repeated clicks inside an already committed weapon swing cannot
        # explain that swing's damage. They are never action samples. Any
        # following unverified attack still censors from its own physical edge.
        unsafe=bad.copy()
        for event in round_incidents:
            if event['reason'] not in ('unsupported_press_mouse_left','unsupported_press_mouse_right'):
                continue
            first,last=indices[event['first_sequence']],indices[event['last_sequence']]
            own=samples[num][first]['slots'][0]
            if own.get('animation_internal_id') not in LIGHT|HEAVY or not own.get('animation_clock_observed'):
                continue
            if any(x is not event and x['first_sequence']<=event['last_sequence']
                   and x['last_sequence']>=event['first_sequence'] for x in round_incidents):
                continue
            for pos in range(first,last+1):
                s=samples[num][pos]['slots'][0]
                if s.get('animation_internal_id')!=own['animation_internal_id'] or not s.get('animation_clock_observed'):
                    break
                unsafe[pos]=False
            event['redundant_during_committed_swing']=True
        counts.update(reasons)
        confirmed.update(allowed)
        seq = arrays['sequence'][idx]
        selected = [labels[num][s] for s in seq]
        require(np.array_equal(arrays['actions'][idx],[x['action'] for x,_ in selected])
                and np.array_equal(arrays['masks'][idx],[m for _,m in selected]), 'pair label mismatch')
        starts=np.array([indices[s] for s in seq])
        censor[idx] = _crosses(times,unsafe,starts) | bad[starts,None]
    require(covered==set(samples)==set(labels), 'human round mismatch')
    arrays['valid'][censor] = False
    arrays['damage'][censor] = 0
    after = arrays['valid'][roles]
    return dict(method='physical_action_window_audit_v1', windows_seconds=list(WINDOWS),
                games=len(covered),human_rows_before=len(before),
                human_rows_after=int(after.any(axis=1).sum()),
                windows_before=before.sum(axis=0).tolist(),windows_after=after.sum(axis=0).tolist(),
                rejected=dict(counts),confirmed_animations=dict(confirmed),host_changed=False,
                incidents=incidents)
