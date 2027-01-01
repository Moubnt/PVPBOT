"""Replay the measured turn paths without a live backend, policy masks or input.

The scripted host presses prove physical timing. They do not establish that the
ordinary policy could have rolled, selected that direction or issued a Light.
The human and host clocks are checked independently.
"""
import hashlib
import json
import math
from pathlib import Path
import sys

T = Path(__file__).resolve().parent
ROOT = T.parents[3]
D = T.parent.parent / 'guard_demo_2232'
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
from pvpbot2 import roll_turn_option as outer, roll_turn_sequence as inner
from pvpbot2.tactic_confirmation import _clock


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(b) for b in path.read_bytes().splitlines() if b.strip()]


def human_path(case, samples, target):
    a, b = case['roll_start'], case['launch'] - 1
    assert target['seq'] == b and target['action'] == case['direction']
    roll = [samples[n] for n in range(a, b + 1)]
    assert all(z['i'] == case['game'] and z['a'] == outer.BACK_ROLL and z['ok'] for z in roll)
    assert all(0 < y['t'] - x['t'] <= inner.MAX_SAMPLE_S for x, y in zip(roll, roll[1:]))
    r = roll[-1]
    assert 'space' not in r['k'] and 'space' in samples[b + 1]['k']
    assert target['x'] == [r['a'], r['phase'], r['ea'], r['ep'], math.dist(r['x'], r['y'])]
    assert outer.entry_bucket(r['phase']) is not None
    return dict(first_roll_seq=a, first_roll_phase_s=roll[0]['phase'], decision_seq=b,
                decision_phase_s=r['phase'], first_space_held_seq=b+1,
                elapsed_from_first_roll_read_s=r['t'] - roll[0]['t'],
                entry_bucket=outer.entry_bucket(r['phase']))


def proof(record, human):
    root = D / record['demo']
    assert root.resolve().parent == D.resolve()
    files = ('learner/samples.jsonl', 'learner/input_events.jsonl', 'play.jsonl', 'release.json')
    hashes = {name: sha(root / name) for name in files}
    assert hashes[files[0]] == record['input_sha'] and hashes[files[-1]] == record['release_sha']
    assert read(root / 'release.json')['inputs_quiet'] is True
    log = {e['event']: e for e in rows(root / 'play.jsonl')}
    raw = {r['sequence']: r for r in rows(root / 'learner/samples.jsonl')}
    inputs = rows(root / 'learner/input_events.jsonl')
    d = record['direction']
    assert d in outer.VALIDATED
    light = 'choose_light' in log
    assert light != ('choose_movement' in log)
    choice = 'choose_light' if light else 'choose_movement'
    setup, start, up, free = (log[name]['n'] for name in ('back_roll_setup', 'turn', 'turn_release', choice))
    assert setup < start < up < free < log['finished']['n']
    events = {}
    for name, expected in [('back_roll_setup', [3, 0, 1]), ('turn', [d, 1, 0]),
                           ('turn_release', [d, 2, 0]), (choice, [d, 0, 2 if light else 0])]:
        z = log[name]
        i = z['n']
        row = raw[i]
        assert z['t'] == row['read_ended'] and z['phase'] == row['slots'][0]['animation_elapsed_seconds']
        assert z['body'] == row['slots'][0]['animation_internal_id'] and z['held'] == row['input']['held']
        assert z['action'] == expected
        e, = [e for e in inputs if e.get('event') == 'action_sampled'
              and z['t'] <= e['monotonic'] < raw[i + 1]['read_ended']]
        req = e['request']
        assert req['policy_version'] == 'model_action_demo' and req['sampled_log_prob'] is None
        assert [req[k] for k in ('direction', 'sprint', 'tactic')] == expected
        sent, = [x for x in inputs if x.get('event') == 'action_dispatched'
                 and x['request_id'] == req['request_id']]
        assert e['monotonic'] <= sent['monotonic'] < raw[i + 1]['read_ended']
        events[i] = e

    def key(i, operation, name):
        r, = [r for r in inputs if r.get('event') == 'key_event' and r['operation'] == operation
              and r['key'] == name and r['request_id'] == events[i]['request']['request_id']]
        # The setup Roll pulse can finish one sample later. Its own
        # release must still precede the new, independent press.
        limit = start if i == setup and operation == 'release' else i + 1
        assert events[i]['monotonic'] <= r['monotonic'] < raw[limit]['read_ended']
        return r

    roll_down, roll_up = key(setup, 'press', 'space'), key(setup, 'release', 'space')
    down, release = key(start, 'press', 'space'), key(up, 'release', 'space')
    assert roll_down['monotonic'] < roll_up['monotonic'] < down['monotonic']
    assert set(down['held_after']) == inner.REAR_KEYS[d] | {'space'}
    assert set(release['held_after']) == inner.REAR_KEYS[d]
    hold = release['monotonic'] - down['monotonic']
    assert inner.MIN_HOLD_S <= hold <= inner.MAX_HOLD_S
    if light:
        key(free, 'press', 'light')
        assert log['attack']['body'] == raw[log['attack']['n']]['slots'][0]['animation_internal_id'] == 27032000
    else:
        assert 'attack' not in log and log['finished']['t'] - log[choice]['t'] >= .4
        assert not any(e.get('event') == 'key_event' and e['key'] == 'light' and e['operation'] == 'press'
                       and log['turn']['t'] <= e['monotonic'] <= log['finished']['t'] for e in inputs)

    first = next(i for i in range(setup + 1, start + 1)
                 if raw[i]['slots'][0]['animation_internal_id'] == outer.BACK_ROLL)
    seen = []
    for n in range(first, start+1):
        row = raw[n]
        clock = _clock(row['slots'][0], row['read_ended'])
        assert clock and clock['animation_id'] == outer.BACK_ROLL and not row['external_gap']
        assert not row['missed_slots'] and row['mode'] == 'combat'
        if n > first:
            assert 0 < row['read_ended'] - raw[n-1]['read_ended'] <= inner.MAX_SAMPLE_S
        seen.append(dict(seq=n, phase_s=clock['elapsed_s'], bucket=outer.entry_bucket(clock['elapsed_s'])))
    phase = seen[-1]['phase_s']
    assert seen[-1]['bucket'] is not None and seen[-1]['bucket'] == human['entry_bucket']
    assert raw[start]['slots'][0]['stamina_raw'] > 0
    # The original roll pulse has ended. No general running-release slot
    # or actor mask is assumed. The demo key event above proves the press.
    start_input = raw[start]['input']
    can_press = bool(start_input['enabled'] and not start_input['pending']
                     and 'space' not in start_input['held'] and down['operation'] == 'press')
    assert can_press
    machine = inner.RollTurnSequence()
    path = []
    for i in range(start, free+1):
        row = raw[i]
        inp = row['input']
        own = row['slots'][0]
        available = inp['enabled'] and inp['control_owner'] == 'policy' and row['mode'] == 'combat'
        # Use recorded request times for dispatched actions, and the time
        # the input snapshot finished on intermediate no-request observations.
        now = events[i]['monotonic'] if i in events else inp['snapshot_timing']['completed_at']
        if i == start:
            result = machine.start(row, d, now=now, control_available=available, can_press=can_press)
        else:
            walking = (own['animation_internal_id'] in inner.WALK_IDS and own['stamina_raw'] > 0
                       and set(inp['held']) == inner.REAR_KEYS[d] and not inp['pending'])
            result = machine.step(row, now=now, control_available=available, light_allowed=walking)
        if i in (start, up):
            assert result.status == 'request' and list(result.action) == log['turn' if i == start else 'turn_release']['action']
        elif i == free:
            assert result.status == 'choice' and result.action is None
        else:
            assert result.status == 'continue' and result.action is None, (i, result)
        path.append(dict(seq=i, animation=own['animation_internal_id'], phase=result.phase,
                         status=result.status, reason=result.reason, request=result.action))
    assert raw[up]['slots'][0]['animation_internal_id'] == inner.RUN_ID
    return dict(demo=record['demo'], group=record['group'], episode=record['episode'],
                direction=d, human=human, proof_hashes=hashes, setup_seq=setup, first_roll_seq=first,
                first_roll_phase_s=seen[0]['phase_s'], turn_start_seq=start, turn_start_phase_s=phase,
                entry_bucket=outer.entry_bucket(phase), first_roll_to_turn_read_s=log['turn']['t']-raw[first]['read_ended'],
                first_roll_to_turn_key_s=down['monotonic']-raw[first]['read_ended'],
                measured_press_s=down['monotonic'], measured_release_s=release['monotonic'],
                measured_hold_s=hold, release_seq=up, free_choice_seq=free, demonstrated_followup=choice,
                roll_reads=seen, replay=path)


def main():
    if not __debug__:
        raise RuntimeError('run the replay with assertions enabled')
    index = read(T / 'alignment.json')
    assert sha(T / 'turn.json') == index['weights'] and sha(D / 'turn_examples.json') == index['source_sha']
    cases = read(D / 'turn_examples.json')['rows']
    policy = outer.RollTurnOption.load(T / 'turn.json', seed=2233)
    files = [Path(__file__), Path(outer.__file__), Path(inner.__file__), T/'turn.json',
             T/'alignment.json', D/'turn_examples.json']
    peers = {}
    for group in ('2231b', '2232'):
        p = D / ('peer_' + group + '.json')
        files.append(p)
        peers[group] = {r['n']: r for r in read(p)[1]}
    paths = []
    for item in index['examples']:
        g = item['group']
        case, = [c for c in cases if c['seq'] == item['source'] and c['version'] == g]
        entry, = [r for r in policy.records if r['stage'] == 'entry' and r['seq'] == case['launch'] - 1
                  and r['game'] == case['game'] + (12 if g == '2232' else 0)]
        paths.append(proof(item, human_path(case, peers[g], entry)))
    assert len(paths) == 4 and len({(p['direction'], p['demonstrated_followup']) for p in paths}) == 4
    result = dict(verified_paths=len(paths), paths=paths,
                  sources={p.relative_to(ROOT).as_posix(): sha(p) for p in files},
                  scope='Recorded human and calibration phases, key receipts and physical sequence replay only. '
                        'No actor masks or policy selection probabilities in scripted demonstrations. '
                        'The setup roll and the final follow-up are scripted. No ordinary roll, sprint release, '
                        'Light availability or eligibility to reuse an existing sprint is inferred.')
    (T / 'proof_paths.json').write_text(json.dumps(result, ensure_ascii=False, allow_nan=False,
                                                    indent=2) + '\n', encoding='utf-8')
    for p in paths:
        print(p['demo'], p['turn_start_seq'], p['turn_start_phase_s'], p['entry_bucket'],
              p['release_seq'], p['free_choice_seq'], p['demonstrated_followup'])


if __name__ == '__main__':
    main()
