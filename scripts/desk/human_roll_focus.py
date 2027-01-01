"""Stratify real, already admitted human choices for a small actor-only experiment."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.desk.audit_recovery import entry


def groups(folder, arrays, manifest):
    samples = [Path(p) for p in manifest['source_evidence'] if Path(p).name == 'samples.jsonl']
    if len(samples) != 1:
        raise ValueError('one recorded human perspective is required')
    digest = hashlib.sha256()
    recorded = {}
    with samples[0].open('rb') as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            control = row['input']
            if control.get('human_capture_phase') == 'human_combat':
                recorded[control['human_round'], row['sequence']] = row
    if digest.hexdigest() != manifest['source_evidence'][str(samples[0])]:
        raise ValueError('physical capture changed')
    sources = json.loads((folder / 'source_rows.json').read_bytes())
    _, actions, masks = arrays
    if len(sources) != len(actions):
        raise ValueError('demonstration provenance length mismatch')
    categories = defaultdict(lambda: defaultdict(list))
    rolls = {27110, 27111, 27112, 27113}
    for i, source in enumerate(sources):
        number, sequence = source['round'], source['sequence']
        row = recorded[number, sequence]
        if source['at'] != row['read_ended'] or source['action'] != actions[i].tolist():
            raise ValueError('source action mismatch')
        own, enemy = row['slots'][:2]
        if not all(s.get('animation_clock_observed') and s.get('valid') for s in (own, enemy)):
            continue
        proof = source.get('proof') or {}
        actual = proof.get('actual_animation')
        tactic = source['action'][2]
        attack = entry(enemy['animation_internal_id'])['attack_windows']
        enemy_phase = enemy['animation_elapsed_seconds']
        threat = any(w['start_seconds'] - .5 <= enemy_phase <= w['end_seconds'] for w in attack)
        own_roll = own['animation_internal_id'] in rolls
        if tactic == 2 and actual == 27032300 and own_roll:
            label = 'rolling_light'
        elif tactic == 1 and actual in rolls and threat:
            label = 'reaction_roll'
        elif tactic == 0 and ((own_roll and masks[i, 14]) or (threat and masks[i, 13])):
            label = 'available_wait'
        else:
            continue
        categories[label][number].append(i)
    required=('rolling_light','reaction_roll','available_wait') if folder.name=='train' else ('reaction_roll','available_wait')
    for name in required:
        if not categories[name]:
            raise ValueError(f'no trustworthy {name} choices in {folder.name}')
    return {key: dict(by_round) for key, by_round in categories.items()}


def add_contested_choices(folder, arrays, categories, index_file):
    evidence=json.loads(index_file.read_bytes())
    old=Path(evidence['data'])/folder.name
    old_split=evidence['splits'][folder.name]
    if hashlib.sha256((old/'source_rows.json').read_bytes()).hexdigest()!=old_split['source_rows_sha256']:
        raise ValueError('ranked human wait provenance changed')
    sources=json.loads((folder/'source_rows.json').read_bytes())
    source_ids={(s['round'],s['sequence']):i for i,s in enumerate(sources)}
    _,actions,masks=arrays
    waits=defaultdict(list)
    for row in old_split['rows']:
        if row['p_r1']<=.80:continue
        key=row['game'],row['seq']
        i=source_ids.get(key)
        if i is None:continue
        source=sources[i]
        if (source['action']!=row['actor_action'] or actions[i,2]!=0 or source['at']!=row['observed_at']
                or not masks[i,12] or not masks[i,14]):raise ValueError('ranked wait/action mismatch')
        waits[key[0]].append(i)
    standing_lights=defaultdict(list)
    for i,source in enumerate(sources):
        actual=(source.get('proof') or {}).get('actual_animation')
        if actions[i,2]==2 and masks[i,12] and masks[i,14] and actual in {
                27032000,27032010,27032020,27032030,27032040,27032050,27032200}:
            standing_lights[source['round']].append(i)
    if not waits or not standing_lights:raise ValueError('missing genuine contrasting choices')
    categories['contested_wait']=dict(waits)
    categories['regular_light']=dict(standing_lights)


def sampling_mix(categories):
    if 'outside_wait' in categories:
        return dict(outside_wait=.20,recovery_light=.10,reaction_roll=.10,rolling_light=.10)
    if 'contested_wait' in categories:
        return dict(reaction_roll=.15,rolling_light=.15,available_wait=.10,contested_wait=.15,regular_light=.05)
    return dict(reaction_roll=.15,rolling_light=.15,available_wait=.20)


def add_outside_choices(folder,arrays,manifest,categories):
    import math
    from scripts.desk.audit_recovery import classify
    sources=json.loads((folder/'source_rows.json').read_bytes())
    index={(s['round'],s['sequence']):i for i,s in enumerate(sources)}
    _,actions,masks=arrays
    path=next(Path(p) for p in manifest['source_evidence'] if Path(p).name=='samples.jsonl')
    groups={k:defaultdict(list) for k in ('outside_wait','recovery_light')}
    roll=None;last=None
    with path.open(encoding='utf8') as stream:
        for line in stream:
            row=json.loads(line);own,enemy=row['slots'][:2];inputs=row['input']
            if inputs.get('human_capture_phase')!='human_combat' or not all(
                    v['valid'] and v.get('animation_clock_observed') for v in (own,enemy)):
                roll=last=None;continue
            game=inputs['human_round'];now=row['read_ended']
            if last is None or game!=last[0] or now-last[1]>.10:roll=None
            last=(game,now)
            a=(own['position_x'],own['position_z']);b=(enemy['position_x'],enemy['position_z'])
            if None in (*a,*b):roll=None;continue
            distance=math.dist(a,b)
            if own['animation_internal_id']==27111:
                if roll is None or now-roll[1]>.1:roll=[distance,now,a,b]
                roll[1]=now
            i=index.get((game,row['sequence']))
            if i is None or not roll or now-roll[1]>2 or distance<roll[0]+.5 or math.dist(a,roll[3])<roll[0]+.4:continue
            if not (masks[i,12] and masks[i,14]):continue
            phase=classify(dict(observed=True,internal_id=enemy['animation_internal_id'],elapsed_s=enemy['animation_elapsed_seconds']))[0]
            if actions[i,2]==0 and phase in ('attack_startup','attack_or_between_segments'):
                groups['outside_wait'][game].append(i)
            if actions[i,2]==2 and phase=='after_last_attack_window' and (sources[i].get('proof') or {}).get('actual_animation'):
                groups['recovery_light'][game].append(i)
    for label,by_game in groups.items():
        if not by_game:raise ValueError('no physical human choices for '+label)
        categories[label]=dict(by_game)


def epoch_order(count, categories, rng):
    # Half of each epoch samples ordinary human play uniformly. Targeted draws
    # give each recorded game that demonstrated a choice equal representation.
    indices = []
    for label, fraction in sampling_mix(categories).items():
        by_game = list(categories[label].values())
        for game in rng.integers(len(by_game), size=round(fraction * count)):
            indices.append(int(rng.choice(by_game[game])))
    indices.extend(rng.permutation(count)[:count - len(indices)].tolist())
    return rng.permutation(indices)
