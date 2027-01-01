"""Causal physical-input alignment and recording quality; no fabricated PPO labels."""
from pathlib import Path
import argparse, bisect, collections, json


def rows(path):
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            yield json.loads(line)


def physical_edge(row):
    if row.get('injected'):
        return None
    message = row['message']
    if row['kind'] == 'keyboard' and message in (256,257,260,261):
        return 'vk_' + str(row['vk']), message in (256,260)
    mouse = {513:('mouse_left',True),514:('mouse_left',False),
             516:('mouse_right',True),517:('mouse_right',False),
             519:('mouse_middle',True),520:('mouse_middle',False)}
    if message in mouse:
        return mouse[message]
    if message in (523,524):
        return 'mouse_x' + str((row.get('data',0) >> 16) & 65535), message == 523
    return None


def audit(folder, output):
    samples = list(rows(folder/'samples.jsonl'))
    times = [row['read_ended'] for row in samples]
    if any(b <= a for a,b in zip(times,times[1:])):
        raise ValueError('nonmonotonic original observation timestamps')
    held = set(); counts = collections.Counter(); repeat = 0; unknown = 0
    by_round = collections.defaultdict(collections.Counter)
    output.mkdir(parents=True, exist_ok=False)
    with (output/'causal_physical_edges.jsonl').open('x',encoding='utf-8') as out:
        for event in rows(folder/'human_inputs.jsonl'):
            edge = physical_edge(event)
            if edge is None: continue
            key, down = edge
            if down and key in held:
                repeat += 1; continue
            if down: held.add(key)
            else: held.discard(key)
            if event.get('phase') != 'human_combat': continue
            idx = bisect.bisect_right(times, event['at']) - 1
            if idx < 0: unknown += 1; continue
            observation = samples[idx]; state = observation['input']
            same_round = state.get('human_round') == event.get('round')
            fresh = 0 <= event['at'] - observation['read_ended'] <= .05
            usable = same_round and fresh and not observation.get('external_gap') and state.get('control_owner') == 'human'
            if not usable: unknown += 1
            counts[key + ('_down' if down else '_up')] += 1
            by_round[event['round']]['physical_edges'] += 1
            by_round[event['round']]['aligned_edges'] += int(usable)
            out.write(json.dumps(dict(event=event, key=key, down=down,
                observation_sequence=observation['sequence'], observation_at=observation['read_ended'],
                alignment_usable=usable, observation_age_s=event['at']-observation['read_ended'],
                physical_controls_sorted=sorted(held), imitation_action_label=None,
                reason='raw physical edge; mapping/masks/actual animation require separate verification'))+'\n')
    previous = None; attacks = collections.Counter(); gaps = 0
    for row in samples:
        state = row['input']
        if state.get('control_owner') != 'human': previous=None; continue
        gaps += bool(row.get('external_gap'))
        own = row['slots'][0]
        identity=own.get('animation_internal_id'); elapsed=own.get('animation_elapsed_seconds')
        if own.get('animation_clock_observed') and isinstance(elapsed,(int,float)):
            restarted = previous is None or identity != previous[0] or elapsed < previous[1]-.01
            if restarted:
                attacks[str(identity)] += 1
                by_round[state['human_round']]['observed_animation_starts'] += 1
            previous=(identity,elapsed)
        else: previous=None
    result=dict(physical_counts=dict(counts),rounds={str(k):dict(v) for k,v in by_round.items()},
        keyboard_repeat_events_excluded=repeat,unusable_alignment_edges=unknown,
        human_combat_external_gaps=gaps,actual_animation_starts=dict(attacks),
        perspective='partner slot0 is human',cross_computer_clocks_subtracted=False,
        training_ready_action_labels=False,split_rule='hold out complete rounds, never random adjacent frames',
        future_outcomes_not_in_observations=True)
    (output/'capture_quality.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();print(json.dumps(audit(a.folder,a.output),ensure_ascii=False))
