"""Offline local exchange features for the auxiliary outcome estimator only.

The 25 declared entries use their live observation offsets. Other entries are
deliberate padding, never an actor input. No model inference or input runtime.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.desk.experience_data import Experience, ROOT, HOME, PRACTICE, lines, read, require, sha
from pvpbot2.observation_runtime import ControlObservation, FrameData, HistoryConfig, ObservationRuntime


COLUMNS = ('distance_over_20', 'relative_forward_speed_over_15', 'relative_right_speed_over_15',
           'self_speed_over_15', 'self_toward_enemy', 'enemy_toward_self', 'held_space') + tuple(
    f'{who}_{feature}' for who in ('self', 'enemy') for feature in (
        'hp_fraction', 'stamina_raw_fraction', 'frame_attack0_present', 'frame_attack0_start_over_3',
        'frame_attack0_end_over_3', 'frame_attack0_active', 'frame_Dodge_regular_open',
        'frame_RightAttack_regular_open', 'frame_bullet_spawn0_present'))


def base_schema(normalization):
    schema = normalization['schema']
    while 'prefix_schema' in schema:
        schema = schema['prefix_schema']
    require(schema['short_shape'] == [31, 232] and normalization['action_dimensions'] == [9, 3, 16],
            'unknown local observation schema')
    return schema


def rebuild(schema, frames, rows, sequences, corrections):
    """Regenerate only the declared last short frame features in chronological order."""
    observer = ObservationRuntime(frames, HistoryConfig(**schema['config']))
    inner = np.array([schema['short_names'].index(k) for k in COLUMNS])
    offsets = inner + 30 * 232
    vectors = np.zeros((len(sequences), 8822), np.float32)
    require(len(sequences) and np.all(np.diff(sequences) > 0), 'invalid decision order')
    index = 0
    for row in rows:
        seq = row['sequence']
        state = corrections.get(seq, row['input'])
        control = ControlObservation(held_keys=frozenset(state['held']), held_keys_observed=True,
                                     pending_observed=True, control_available=state['enabled'])
        obs = observer.build(row['slots'], now=row['read_ended'], control=control)
        if seq == sequences[index]:
            require(obs.valid and not obs.external_interrupt, 'invalid source for recorded decision')
            vectors[index, offsets] = np.asarray(obs.short[-1])[inner]
            index += 1
            if index == len(sequences):
                break
    require(index == len(sequences), 'missing recorded decision sequence')
    require(observer.schema_manifest()['sha256'] == schema['sha256'], 'observation or frame catalog changed')
    return vectors, dict(zip(COLUMNS, offsets.tolist()))

def optimized(summary, episodes):
    """Use completed rollout spans rather than guessing which games were evaluations."""
    require(summary['mode'] == 'train' and not summary.get('error')
            and summary['status'] == 'stopped_after_bounded_run', 'run incomplete or aborted')
    index = {e['episode_id']: i for i, e in enumerate(episodes)}
    require(len(index) == len(episodes), 'duplicate episode')
    chosen = []
    for batch in summary['training_batches']:
        roll = batch['rollout']
        require(roll['optimizer_completed'] and roll['status'] == 'complete_boundary'
                and roll['actual_steps'] == batch['sampled_steps'] == roll['eligible_for_training_steps']
                and not roll['discarded_steps'], 'incomplete optimizer receipt')
        end = index[roll['terminal_sample_id'].rsplit(':', 1)[0]]
        start, n = end + 1, 0
        while n < roll['actual_steps'] and start > 0:
            start -= 1
            n += episodes[start]['steps']
        span = episodes[start:end+1]
        require(n == roll['actual_steps'] and n > 0, 'optimizer span crosses unobserved episode')
        for ep in span:
            require(ep['episode_id'].startswith(summary['run_id'] + ':')
                    and ep['policy_version'] == roll['rollout_inference']['policy_version']
                    and ep['terminal'] and not ep['truncated'] and ep['boundary_kind'] == 'death',
                    'incomplete combat or incorrect policy identity')
        receipts = batch.get('frozen_opponent_bouts')
        if receipts:
            require(len(receipts) == len(span) and all(e['episode_id'] == r['episode_id']
                    and all(e[k] == r[k] for k in ('steps', 'opponent_arm_verified_sha',
                        'opponent_model_manifest_sha256', 'policy_version', 'terminal', 'truncated'))
                    for e, r in zip(span, receipts)), 'training opponents do not match receipts')
        chosen.extend(span)
    require(chosen and len({e['episode_id'] for e in chosen}) == len(chosen), 'empty or overlapping updates')
    return chosen


def records(path):
    """Reduce each actuator record before collecting. Never pool peer and host clocks."""
    configs, baselines, decisions, execution, corrections = {}, {}, defaultdict(list), {}, {}
    for item in lines(path):
        event = item.get('event')
        if 'opponent_config' in item:
            ident = item['opponent_config']['trial_id']
            require(ident not in configs, 'duplicate opponent config')
            configs[ident] = item
        elif event == 'frozen_model_baseline_observed':
            baselines[item['round_id']] = item['observation_sequence']
        elif event == 'frozen_model_decision':
            decisions[item['round_id']].append(item)
        elif event == 'actuator_decision':
            action_id = item['action_id']
            require(action_id not in execution, 'duplicate request')
            execution[action_id] = tuple(item[k] for k in ('sampled_action', 'actual_mask', 'submitted_at'))
        elif event == 'hurt_interrupt_cleanup':
            corrections[item['proof']['sequence']] = item['execution']['input_after']
    return configs, baselines, decisions, execution, corrections


def check_action(action, execution, row):
    sampled, mask, submitted = execution
    require(action['sampled_action'] == sampled and action['actual_mask'] == mask
            and row['read_ended'] <= action['sampled_at'] <= submitted
            and submitted - row['read_ended'] <= .075 and row['input']['enabled']
            and not row['input'].get('fault_reason'), 'unconfirmed selection, mask or action time')


def add_view(out, ep, rows, sequences, requested, source, origin, frames, schema, corrections, side, validation):
    seq = np.asarray(sequences, dtype=np.int64)
    vectors, offsets = rebuild(schema, frames, rows, seq, corrections)
    out.add(ep, rows, seq=seq, obs=vectors, actions=np.asarray([d['sampled_action'] for d in source]),
            masks=np.asarray([d['actual_mask'] for d in source]), request=requested, origin=[origin]*len(seq),
            side=side, human=False, validation=validation)
    out.audit[-1].update(reconstructed_columns=offsets, other_columns='zero_padding',
                         actor_input=False, origin=origin, schema_sha256=schema['sha256'])


def actors(run, config):
    actual = read(run/'candidates/0001_initial/manifest.json')['manifest']['actual_live_configuration']
    pair = actual.get('training_only_opponent_pair') or {}
    actors = {}
    for spec in (config['frozen_model_opponent'], pair.get('alternate')):
        if not spec:
            continue
        path = ROOT/spec['manifest_path']
        require(sha(path) == spec['manifest_sha256'], 'changed frozen model manifest')
        actor = read(path)
        require(actor['schema'] == 'pvpbot2_frozen_full_policy_v1' and actor['decision_period_s'] == .1,
                'only 100 ms frozen policies supported')
        actors[spec['manifest_sha256']] = actor
    return actors


def add_frozen(out, ep, rows, actor, entries, frames, validation):
    configs, baselines, decisions, execution, corrections = entries
    item = configs[ep['episode_id']]
    metadata = item['opponent_config']
    num = item['round_id']
    digest = ep['opponent_arm_verified_sha']
    policy = actor['source']['policy_version']
    require(item['node_id'] == 'partner' and item['run_id'] == ep['episode_id'].split(':')[0]
            and metadata['style'] == ep['opponent_style'] == 'frozen_model'
            and metadata['model_manifest_sha256'] == digest == ep['opponent_model_manifest_sha256']
            and item['frozen_metadata']['model_manifest_sha256'] == digest
            and item['frozen_metadata']['policy_version'] == policy
            and ep['opponent_equipment_sha256'] == metadata['equipment_sha256']
            and baselines[num] == rows[0]['sequence'], 'unverified frozen episode identity')
    by_seq = {row['sequence']: row for row in rows}
    source, request, sequences = [], [], []
    for i, d in enumerate(decisions[num]):
        seq = d['observation_sequence']
        row = by_seq[seq]
        aid = d['decision_id']
        require(d['decision_origin'] == 'frozen_policy' and d['opponent_style'] == 'frozen_model'
                and d['run_id'] == item['run_id'] and aid == f"{item['run_id']}:opponent:{num}:a{i}"
                and not d['cancelled'] and d['request']['action_id'] == aid
                and d['observation_at'] == row['read_ended'] and d['policy_version'] == policy
                and not d['lifecycle']['maintenance_active'] and not d['lifecycle']['death_draining']
                and len(d['observation_sha256']) == 64, 'unverified decision source')
        check_action(d, execution[aid], row)
        if sum(d['actual_mask']) > 3:
            sequences.append(seq)
            request.append(aid)
            source.append(d)
    add_view(out, ep, rows, sequences, request, source, 'recorded_frozen_decision', frames,
             base_schema(actor['normalization']), corrections, 1, validation)
    out.audit[-1].update(policy_version=policy, frozen_manifest_sha256=digest,
                         recorded_decisions=len(decisions[num]), decision_period_s=actor['decision_period_s'])


def frozen(run, folder, output):
    summary = read(run/'run_summary.json')
    config = read(run/'configuration.json')
    require(summary['run_id'] == config['run_id'], 'foreign run configuration')
    episodes = optimized(summary, list(lines(run/'episodes.jsonl')))
    pool = actors(run, config)
    entries = records(folder/'opponent_private.jsonl')
    configs, baselines = entries[:2]
    samples = iter(lines(folder/'samples.jsonl'))
    frames, out = FrameData.load(), Experience()
    for i, ep in enumerate(episodes):
        start = baselines[configs[ep['episode_id']]['round_id']]
        rows = []
        for row in samples:
            if row['sequence'] < start:
                continue
            rows.append(row)
            if row['mode'] == 'terminal':
                break
        require(rows and rows[-1]['mode'] == 'terminal'
                and not any(r['mode'] in ('reset_ready', 'resetting', 'preparing') for r in rows),
                'missing terminal local sample or crossed boundaries')
        add_frozen(out, ep, rows, pool[ep['opponent_model_manifest_sha256']], entries, frames,
                   validation=len(episodes) > 1 and i == len(episodes)-1)
    out.save(output)

def host(out, run):
    """One host view of each training episode. Split is synchronized to the partner."""
    summary = read(run/'run_summary.json')
    config = read(run/'configuration.json')
    require(summary['run_id'] == config['run_id'], 'foreign run configuration')
    episodes = optimized(summary, list(lines(run/'episodes.jsonl')))
    ids = {ep['episode_id'] for ep in episodes}
    ledger = defaultdict(list)
    for item in lines(run/'transitions.jsonl'):
        if item.get('event') == 'transition' and item['before']['episode_id'] in ids:
            before, action = item['before'], item['action']
            require(item['trainable'] and action['from_sample_id'] == before['sample_id'],
                    'unverified transition')
            ledger[before['episode_id']].append((int(before['sample_id'].rsplit(':', 1)[1]),
                before['sampled_at'], action, item['terminated']))
    _, _, _, execution, corrections = records(run/'events.jsonl')
    samples = iter(lines(run/'learner/samples.jsonl'))
    schema = base_schema(config['fixed_normalization'])
    frames = FrameData.load()
    for i, ep in enumerate(episodes):
        ts = ledger[ep['episode_id']]
        require(len(ts) == ep['steps'] and ts[-1][3], 'host episode boundary mismatch')
        rows = []
        for row in samples:
            if row['sequence'] >= ts[0][0]:
                rows.append(row)
            if row['sequence'] == ts[-1][0] + 1:
                break
        by_seq = {row['sequence']: row for row in rows}
        source, request, sequences = [], [], []
        for seq, stamp, action, _ in ts:
            if sum(action['actual_mask']) <= 3:
                continue
            row = by_seq[seq]
            require(row['read_ended'] == stamp and action['policy_version'] == ep['policy_version'],
                    'unverified host action or sample clock')
            check_action(action, execution[action['action_id']], row)
            source.append(action)
            request.append(action['action_id'])
            sequences.append(seq)
        add_view(out, ep, rows, sequences, request, source, 'recorded_host_decision', frames,
                 schema, corrections, 0, len(episodes) > 1 and i == len(episodes)-1)
        out.audit[-1].update(policy_version=ep['policy_version'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--practice-host', action='store_true')
    parser.add_argument('--host-only', action='store_true')
    args = parser.parse_args()
    if args.practice_host or args.host_only:
        output = Experience()
        for path in ([ROOT/'runs/live'/name for name in PRACTICE] if args.practice_host else [args.run]):
            host(output, path)
        output.save(args.output)
    elif args.run and args.folder:
        frozen(args.run, args.folder, args.output)
    else:
        parser.error('Provide --run and --folder for frozen observations')
