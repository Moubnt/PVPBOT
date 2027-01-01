"""Explicit, separate Roll-prior candidate. CUDA frozen forwards only, zero SGD.

Import and calibration/provenance helpers use only stdlib and NumPy. Main must
be invoked explicitly during a reserved GPU window; it never controls a game.
"""
from pathlib import Path
import argparse
from collections import Counter
import copy
import hashlib
import json
import math
import pickle
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
TOLERANCE = 3e-5


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def checked_hash(path, expected):
    actual = digest(path)
    if not isinstance(expected, str) or actual != expected:
        raise ValueError('Source hash mismatch: ' + str(path))
    return actual


def verify_preparer_source(root, run, expected):
    relative = 'scripts/audit_roll_input_dependency.py'
    current = root / relative
    if digest(current) == expected:
        return {'path': str(current), 'sha256': expected, 'source': 'current_exact_bytes'}
    # Ongoing development may have changed today's preparer. The immutable
    # run archive can prove the recorded historical bytes without executing it.
    snapshot = run / 'source_snapshot'
    if not (snapshot / 'manifest.json').is_file():
        raise ValueError('Recorded preparer SHA unavailable in current code and no original archive exists')
    manifest = json.loads((snapshot / 'manifest.json').read_text('utf-8'))
    if (manifest.get('complete') is not True
            or manifest['source_manifest_hashes'].get(relative) != expected):
        raise ValueError('Recorded preparer SHA unavailable in current code or original source archive')
    archive = (snapshot / manifest['archive']['file']).resolve()
    if archive.parent != snapshot.resolve():
        raise ValueError('Preparer source archive path escapes snapshot')
    archive_hash = checked_hash(archive, manifest['archive']['sha256'])
    with zipfile.ZipFile(archive) as source:
        member_hash = hashlib.sha256(source.read(relative)).hexdigest()
    if member_hash != expected:
        raise ValueError('Archived preparer member SHA mismatch')
    return {'path': str(archive), 'member': relative, 'sha256': expected,
            'archive_sha256': archive_hash, 'source': 'verified_original_run_archive',
            'current_preparer_sha256': digest(current), 'archived_code_executed': False}


def validate_prepared_arrays(info, observations, masks, actions, *, schema, policy_version, observation_shape):
    """Reject mismatched records/arrays before any model inference or mutation."""
    records = info['records']
    count = len(records)
    if (info.get('kind') != 'prepared_unvalidated_observation_reconstruction'
            or canonical(info['schema']) != canonical(schema)
            or type(info['policy_version']) is not int or info['policy_version'] != policy_version
            or count == 0 or count != info['samples']
            or observations.shape != (count, *observation_shape)
            or observations.dtype != np.float32 or not np.isfinite(observations).all()
            or masks.shape != (count, 16) or masks.dtype != np.bool_
            or actions.shape != (count, 3) or not np.issubdtype(actions.dtype, np.integer)):
        raise ValueError('Prepared SHA/schema/policy/array layout mismatch')
    episodes = info['episodes']
    if (not episodes or len({episode['episode_id'] for episode in episodes}) != len(episodes)
            or any(episode['stage'] != 'A_roll' or episode['policy_version'] != policy_version
                   for episode in episodes)):
        raise ValueError('Prepared episode identity/stage/version mismatch')
    index = 0
    seen = set()
    for episode in episodes:
        start, end = episode['started_at'], episode['ended_at']
        if not (math.isfinite(start) and math.isfinite(end) and end > start):
            raise ValueError('Invalid episode time interval')
        previous_time = None
        for step in range(episode['steps']):
            if index >= count:
                raise ValueError('Prepared records omit episode steps')
            row, mask, action = records[index], masks[index], actions[index]
            stamp, logp, value = row['sampled_at'], row['original_log_probability'], row['original_value']
            control = row.get('control', {})
            if (row['episode_id'] != episode['episode_id'] or row['step'] != step
                    or row['policy_version'] != policy_version or row['transition_id'] in seen
                    or not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                               and math.isfinite(v) for v in (stamp, logp, value))
                    or not start <= stamp < end or previous_time is not None and stamp <= previous_time
                    or step == 0 and stamp != start or logp > 1e-6
                    or row['done'] is not (step == episode['steps'] - 1)
                    or row['actual_mask'] != mask.tolist() or row['sampled_action'] != action.tolist()
                    or any(type(v) is not bool for v in row['actual_mask'])
                    or mask[:9].tolist() != [True] + [False] * 8
                    or mask[9:12].tolist() != [True, False, False]
                    or not mask[12] or mask[14:].any()
                    or action[:2].tolist() != [0, 0] or action[2] not in (0, 1)
                    or not mask[12 + action[2]]
                    or not mask[13] and abs(logp) > 1e-6
                    or control.get('control_available') is not True
                    or control.get('maintenance_active') is not False):
                raise ValueError('Invalid original A row/action/strict None-Roll mask contract')
            seen.add(row['transition_id'])
            previous_time = stamp
            index += 1
    if index != count:
        raise ValueError('Prepared records extend past declared episodes')


def verify_source_provenance(info, source, metadata, *, root=ROOT):
    """Recompute every available runtime hash using bounded selected prefixes.

    Legacy prepared.json has no reference-checkpoint path/hash. Bind the source
    to its recorded run candidate, or that run's explicit resume path; copied
    checkpoints must have identical manifest bytes. Forward validation remains
    mandatory and no unrecorded checkpoint link is silently invented.
    """
    root, source, run = Path(root).resolve(), Path(source).resolve(), Path(info['run']).resolve()
    config_path = run / 'configuration.json'
    config_hash = checked_hash(config_path, info['source_configuration_sha256'])
    preparer_source = verify_preparer_source(root, run, info['script_sha256'])
    config = json.loads(config_path.read_text('utf-8'))
    if (config['stage'] != 'A_roll'
            or canonical(config['fixed_normalization']['schema']) != canonical(info['schema'])
            or metadata['manifest']['policy_version'] != info['policy_version']):
        raise ValueError('Source run/schema/policy provenance mismatch')
    source_manifest_hash = digest(source / 'manifest.json')
    candidates = []
    resume = config.get('arguments', {}).get('resume')
    if resume:
        path = Path(resume)
        candidates.append((path if path.is_absolute() else root / path).resolve())
    if source.is_relative_to(run / 'candidates'):
        candidates.append(source)
    matching = [path for path in candidates if (path / 'manifest.json').is_file()
                and digest(path / 'manifest.json') == source_manifest_hash]
    if not matching:
        raise ValueError('Source checkpoint is not bound to the prepared run/resume or an exact checkpoint copy')
    files = metadata.get('files', {})
    if not {'model.zip', 'rng.pkl', 'extra_state.pkl'} <= files.keys():
        raise ValueError('Source checkpoint is incomplete')
    for name, expected in files.items():
        path = (source / name).resolve()
        if path.parent != source:
            raise ValueError('Source checkpoint file path escapes checkpoint')
        checked_hash(path, expected)
    if info.get('actuator_metadata_source') is not None:
        actuator_source = info['actuator_metadata_source']
        checked_hash(Path(actuator_source['path']), actuator_source['sha256'])
    first, last = info['episode_range']
    if type(first) is not int or type(last) is not int or first < 1 or last < first:
        raise ValueError('Invalid prepared episode range')
    episodes = []
    with (run / 'episodes.jsonl').open('rb') as stream:
        for index, line in enumerate(stream, 1):
            if index >= first:
                episodes.append(json.loads(line))
            if index == last:
                break
    if episodes != info['episodes']:
        raise ValueError('Prepared episode summaries do not match original run')
    selected = {row['episode_id']: row for row in episodes}
    last_id = episodes[-1]['episode_id']
    records = {row['transition_id']: row for row in info['records']}
    seen, sequences, times, actions_by_id = set(), set(), {}, {}
    baselines, previous, counts = {}, {}, Counter()
    transition_hash = hashlib.sha256()
    with (run / 'transitions.jsonl').open('rb') as stream:
        for line in stream:
            item = json.loads(line)
            episode = item.get('before', item.get('frame', {})).get('episode_id')
            if episode not in selected:
                continue
            transition_hash.update(line)
            if item['event'] == 'episode_baseline':
                if episode in baselines:
                    raise ValueError('Duplicate source baseline')
                baselines[episode] = item['frame']
                continue
            if item['event'] != 'transition':
                continue
            before, after, action = item['before'], item['after'], item['action']
            key = item['transition_id']
            if key in seen or key not in records:
                raise ValueError('Original transition ID absent/duplicated in prepared rows')
            row = records[key]
            if (not item['trainable'] or before != previous.get(episode, baselines.get(episode))
                    or before.get('external_gap') or after.get('external_gap')
                    or action['from_sample_id'] != before['sample_id']
                    or action['policy_version'] != info['policy_version']
                    or row['sampled_at'] != before['sampled_at']
                    or row['sequence'] != int(before['sample_id'].rsplit(':', 1)[1])
                    or row['sampled_action'] != action['sampled_action']
                    or row['actual_mask'] != action['actual_mask']
                    or row['original_log_probability'] != action['log_probability']
                    or row['original_value'] != action['value_estimate']
                    or row['reward'] != item['reward']
                    or row['done'] != bool(item['terminated'] or item['truncated'])
                    or row['step'] != counts[episode]):
                raise ValueError('Prepared record does not match the original trusted transition')
            actions_by_id[action['action_id']] = action
            previous[episode] = after
            counts[episode] += 1
            seen.add(key)
            for frame in (before, after):
                seq = int(frame['sample_id'].rsplit(':', 1)[1])
                sequences.add(seq)
                times[seq] = frame['sampled_at']
            if item['terminated'] or item['truncated']:
                if (counts[episode] != selected[episode]['steps']
                        or after['sampled_at'] != selected[episode]['ended_at']):
                    raise ValueError('Source terminal step/time mismatch')
                if episode == last_id:
                    transition_end = stream.tell()
                    break
        else:
            raise ValueError('Missing final source transition')
    if (seen != records.keys() or transition_hash.hexdigest() != info['source_selected_transitions_sha256']
            or any(counts[key] != value['steps'] for key, value in selected.items())):
        raise ValueError('Selected original transition SHA/count mismatch')
    raw_hash, raw_seen = hashlib.sha256(), set()
    with (run / 'learner/samples.jsonl').open('rb') as stream:
        for line in stream:
            row = json.loads(line)
            seq = row['sequence']
            if seq in sequences:
                if seq in raw_seen or row['read_ended'] != times[seq]:
                    raise ValueError('Raw sample timestamp/identity mismatch')
                raw_seen.add(seq)
                raw_hash.update(line)
            if seq >= max(sequences):
                raw_end = stream.tell()
                break
    if raw_seen != sequences or raw_hash.hexdigest() != info['source_selected_raw_rows_sha256']:
        raise ValueError('Selected raw observation SHA/coverage mismatch')
    mode, kinds, actuator_seen = None, {}, set()
    actuator_hash = hashlib.sha256()
    with (run / 'events.jsonl').open('rb') as stream:
        for line in stream:
            event = json.loads(line)
            if event['event'] == 'execution_mode':
                mode = event
            elif event['event'] == 'episode_started' and event['episode_id'] in selected:
                if mode is None or mode.get('mode') != 'evaluation' or mode.get('policy_kind') != 'model':
                    raise ValueError('Calibration source must be actual frozen model evaluation')
                kinds[event['episode_id']] = mode
            elif event['event'] == 'actuator_decision' and event.get('action_id', '').rsplit(':', 1)[0] in selected:
                action_id = event['action_id']
                if action_id in actuator_seen or action_id not in actions_by_id:
                    raise ValueError('Actuator event missing/duplicate original action')
                action = actions_by_id[action_id]
                if any(event[field] != action[field] for field in ('sampled_action', 'actual_mask', 'log_probability')):
                    raise ValueError('Actuator action evidence mismatch')
                actuator_seen.add(action_id)
                actuator_hash.update(line)
            if event['event'] == 'episode_closed' and event.get('episode_id') == last_id:
                event_end = stream.tell()
                break
        else:
            raise ValueError('Missing final episode_closed event')
    if kinds.keys() != selected.keys():
        raise ValueError('Missing selected frozen execution mode evidence')
    if 'source_selected_actuator_events_sha256' in info:
        if (actuator_seen != actions_by_id.keys()
                or actuator_hash.hexdigest() != info['source_selected_actuator_events_sha256']):
            raise ValueError('Selected actuator event SHA/coverage mismatch')
    return {'source': str(source), 'source_manifest_sha256': source_manifest_hash,
        'source_checkpoint_files': dict(files), 'source_run': str(run),
        'checkpoint_binding_path': str(matching[0]),
        'prepared_checkpoint_path_hash_was_recorded': False,
        'legacy_prepared_limitation': 'No reference checkpoint path/hash in prepared; bound to recorded run candidate/resume and mandatory original CUDA logp/value validation.',
        'verified_configuration_sha256': config_hash,
        'verified_selected_transitions_sha256': transition_hash.hexdigest(),
        'verified_selected_raw_rows_sha256': raw_hash.hexdigest(),
        'verified_selected_actuator_events_sha256': actuator_hash.hexdigest(),
        'read_end_offsets': {'transitions': transition_end, 'samples': raw_end, 'events': event_end},
        'verified_preparer_source': preparer_source,
        'prepared_script_hash_is_provenance_not_executed_code_equivalence': True}


def calibrate_reference(info, probabilities):
    """Median over real optional decisions >=5s within EACH declared episode."""
    probabilities = np.asarray(probabilities)
    if probabilities.shape != (len(info['records']), 4) or not np.isfinite(probabilities).all():
        raise ValueError('Forward probabilities shape/finiteness mismatch')
    starts = {episode['episode_id']: episode['started_at'] for episode in info['episodes']}
    indices, per_episode = [], {}
    for i, row in enumerate(info['records']):
        mask, action, p = row['actual_mask'], row['sampled_action'], probabilities[i]
        if (len(mask) != 16 or mask[:9] != [True] + [False] * 8
                or mask[9:12] != [True, False, False] or not mask[12]
                or mask[14:] != [False, False] or action[:2] != [0, 0]
                or action[2] not in (0, 1) or not mask[12 + action[2]]
                or not np.allclose(p.sum(), 1, atol=1e-6) or np.any(p < 0)
                or np.any(p[2:] != 0) or not mask[13] and p[1] != 0):
            raise ValueError('Calibration requires strict voluntary None/Roll probability contract')
        if row['sampled_at'] - starts[row['episode_id']] >= 5 and mask[13]:
            if (row.get('control', {}).get('control_available') is not True
                    or row.get('control', {}).get('maintenance_active') is not False
                    or not 0 < p[1] < 1 or not 0 < p[0] < 1):
                raise ValueError('Voluntary calibration probability/control unavailable')
            indices.append(i)
            per_episode.setdefault(row['episode_id'], []).append(float(p[1]))
    if set(per_episode) != set(starts):
        raise ValueError('Each episode must contain optional None/Roll decisions at elapsed >=5s')
    values = probabilities[indices, 1].astype(np.float64)
    return {'reference_probability': float(np.median(values)), 'method': 'pooled_decision_median',
        'elapsed_min_seconds': 5.0, 'selected_row_indices': indices, 'selected_decisions': len(indices),
        'per_episode': {key: {'decisions': len(value), 'median': float(np.median(value))}
                        for key, value in per_episode.items()},
        'target_scope': 'Target at the calibrated reference probability only; neither all-state target nor trajectory mean/floor/clamp.',
        'physical_life_independence_claim': False}


def rng_signature(state):
    def encode(value):
        if hasattr(value, 'detach'):
            array = value.detach().cpu().numpy()
            return ('tensor', str(array.dtype), array.shape, array.tobytes())
        if isinstance(value, np.ndarray):
            return ('ndarray', str(value.dtype), value.shape, value.tobytes())
        if isinstance(value, dict):
            return {key: encode(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(encode(item) for item in value)
        return value
    return hashlib.sha256(pickle.dumps(encode(state))).hexdigest()


def verify_shift(before, after, masks, delta):
    if any(not np.isfinite(value).all() for value in (*before.values(), *after.values())):
        raise RuntimeError('Nonfinite frozen forward output')
    if (not np.array_equal(before['values'], after['values'])
            or not np.array_equal(before['actor_first_activations'], after['actor_first_activations'])):
        raise RuntimeError('Bias-only migration changed critic or actor hidden output')
    optional = masks[:, 13]
    old, new = before['probabilities'][optional], after['probabilities'][optional]
    if not len(old) or np.any(old[:, :2] <= 0) or np.any(new[:, :2] <= 0):
        raise RuntimeError('Cannot verify finite original/new Roll odds')
    observed = np.log(new[:, 1].astype(float) / new[:, 0]) - np.log(old[:, 1].astype(float) / old[:, 0])
    error = float(np.max(np.abs(observed - delta)))
    if error > TOLERANCE:
        raise RuntimeError('Actual Roll/None log-odds do not match declared bias shift')
    if (not np.array_equal(before['probabilities'][~optional], after['probabilities'][~optional])
            or np.any(after['probabilities'][:, 2:] != 0)):
        raise RuntimeError('Unique None or closed attack probabilities changed')
    return {'maximum_log_odds_shift_error': error, 'critic_exactly_unchanged': True,
            'actor_hidden_exactly_unchanged': True, 'forced_none_exactly_unchanged': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'output', 'prepared'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--target-probability', required=True, type=float)
    args = parser.parse_args()
    if not math.isfinite(args.target_probability) or not 0 < args.target_probability < 1:
        parser.error('--target-probability must be strictly between zero and one')
    args.source, args.output, args.prepared = args.source.resolve(), args.output.resolve(), args.prepared.resolve()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.output.is_relative_to(args.source) or args.output.is_relative_to(args.prepared):
        raise ValueError('Output must be a separate new directory outside source/prepared')
    # No import below this point is used by pure CPU calibration tests.
    import torch
    from migrate_layernorm import forward
    from pvpbot2.action_prior import migrate_roll_prior
    from pvpbot2.boundary_ppo import BoundaryMaskablePPO
    from pvpbot2.checkpoint import load_checkpoint, save_checkpoint, capture_rng_state, restore_rng_state
    from pvpbot2.model_migration import optimizer_state_hashes, parameter_hashes
    from pvpbot2.source_snapshot import save_source_snapshot
    from train_live import source_manifest, checkpoint_artifacts
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; this tool never falls back to CPU migration')
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    stage = 'prepared_and_source_validation'
    try:
        sources = source_manifest(ROOT)
        archive = save_source_snapshot(ROOT, args.output / 'source_snapshot', sources)
        metadata = json.loads((args.source / 'manifest.json').read_text('utf-8'))
        info = json.loads((args.prepared / 'prepared.json').read_text('utf-8'))
        prepared_hash = digest(args.prepared / 'prepared.json')
        data_hash = checked_hash(args.prepared / 'observations.npz', info['observations_sha256'])
        with np.load(args.prepared / 'observations.npz', allow_pickle=False) as data:
            observations, masks, actions = data['original'], data['mask'], data['action']
        normalization = metadata['normalization']
        if normalization['kind'] != 'fixed':
            raise ValueError('Only fixed normalization is supported')
        schema = normalization['config']['schema']
        width = sum(math.prod(schema[key]) for key in ('short_shape', 'long_shape', 'candidate_shape'))
        validate_prepared_arrays(info, observations, masks, actions, schema=schema,
            policy_version=metadata['manifest']['policy_version'], observation_shape=(width,))
        provenance = verify_source_provenance(info, args.source, metadata)
        (args.output / 'prepared_validation.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
        stage = 'source_cuda_forward'
        generators = {'scenario': np.random.default_rng()}
        model, loaded_metadata, extra = load_checkpoint(args.source, env=None, device='cuda',
            model_class=BoundaryMaskablePPO, generators=generators)
        if (metadata != loaded_metadata or model.boundary_policy_version != info['policy_version']
                or model.observation_space.shape != (width,) or str(model.device) not in ('cuda', 'cuda:0')):
            raise ValueError('Loaded model does not match validated source/schema/CUDA device')
        model.policy.set_training_mode(False)
        saved_rng = capture_rng_state(generators)
        original_rng_signature = rng_signature(saved_rng)
        parameters = dict(model.policy.named_parameters())
        old_bias = model.policy.action_net.bias.detach().clone()
        old_hashes, old_adam = parameter_hashes(model), optimizer_state_hashes(model)
        counter_keys = ('num_timesteps', '_n_updates', '_episode_num', 'boundary_policy_version',
                        '_total_timesteps', '_current_progress_remaining')
        counters = {key: getattr(model, key) for key in counter_keys}
        before = forward(model, observations, masks, actions)
        errors = {'log_probability': float(np.max(np.abs(before['log_probabilities'] -
                    np.asarray([row['original_log_probability'] for row in info['records']])))),
                  'value': float(np.max(np.abs(before['values'].reshape(-1) -
                    np.asarray([row['original_value'] for row in info['records']]))))}
        if not all(math.isfinite(value) and value <= TOLERANCE for value in errors.values()):
            raise ValueError('Original log probability/value reconstruction mismatch')
        calibration = calibrate_reference(info, before['probabilities'])
        calibration.update(verified_by_caller=True, source=str(args.prepared), prepared_json_sha256=prepared_hash,
            observations_sha256=data_hash, original_reconstruction_errors=errors, provenance=provenance)
        if args.target_probability >= calibration['reference_probability']:
            raise ValueError('Explicit target must be lower than the calibrated reference median')
        (args.output / 'calibration.json').write_text(json.dumps(calibration, indent=2), encoding='utf-8')
        stage = 'bias_only_migration_and_verification'
        migration = migrate_roll_prior(model, reference_probability=calibration['reference_probability'],
            target_probability=args.target_probability, calibration_evidence=calibration)
        after = forward(model, observations, masks, actions)
        shift = verify_shift(before, after, masks, migration['actual_delta_in_parameter_dtype'])
        expected_bias = old_bias.clone()
        expected_bias[13] += migration['delta_logit']
        if (not torch.equal(model.policy.action_net.bias, expected_bias)
                or any(parameter_hashes(model)[key] != value for key, value in old_hashes.items() if key != 'action_net.bias')
                or any(dict(model.policy.named_parameters())[key] is not value for key, value in parameters.items())
                or optimizer_state_hashes(model) != old_adam
                or {key: getattr(model, key) for key in counter_keys} != counters
                or rng_signature(capture_rng_state(generators)) != original_rng_signature):
            raise RuntimeError('Only-bias/Adam/Parameter/counter/RNG preservation failed')
        manifest = copy.deepcopy(metadata['manifest'])
        manifest.update(policy_id=manifest['policy_id'] + ':roll_prior:' + migration['migration_id'],
            status='exploration_candidate_not_certified', resume_from=str(args.source),
            policy_variant=model.policy_variant, exploration_variant=model.exploration_variant,
            exploration_migration=migration, source_checkpoint_provenance=provenance,
            code_sha256=sources, source_snapshot=archive, no_new_training=True,
            best_verified_usage_version=None, migration_evidence=str(args.output))
        extra = {**(extra or {}), 'exploration_migration': migration['migration_id'],
                 'restart_requires_new_episode': True, 'new_SGD_updates': 0}
        stage = 'independent_checkpoint_save'
        restore_rng_state(saved_rng, generators)
        checkpoint = save_checkpoint(model, args.output / 'candidate', manifest=manifest,
            fixed_normalization=normalization['config'], generators=generators, extra_state=extra)
        stage = 'strict_checkpoint_reload'
        restored, restored_metadata, restored_extra = load_checkpoint(checkpoint, env=None, device='cuda',
            model_class=BoundaryMaskablePPO, generators=generators)
        restored.policy.set_training_mode(False)
        reloaded = forward(restored, observations, masks, actions)
        reload_errors = {key: float(np.max(np.abs(after[key] - reloaded[key]))) for key in after}
        if (any(reload_errors.values()) or parameter_hashes(restored) != parameter_hashes(model)
                or optimizer_state_hashes(restored) != old_adam
                or {key: getattr(restored, key) for key in counter_keys} != counters
                or restored_metadata['normalization'] != normalization
                or restored_metadata['manifest']['exploration_migration'] != migration
                or restored.exploration_migration_manifest != migration
                or rng_signature(restored_extra) != rng_signature(extra)
                or restored.get_env() is not None or restored._last_obs is not None
                or restored.rollout_buffer.pos != 0 or restored.rollout_buffer.full
                or rng_signature(capture_rng_state(generators)) != original_rng_signature):
            raise RuntimeError('Strict reload failed: outputs/Adam/counters/normalization/RNG/migration')
        verify_shift(before, reloaded, masks, migration['actual_delta_in_parameter_dtype'])
        checked_hash(args.source / 'manifest.json', provenance['source_manifest_sha256'])
        for name, expected in provenance['source_checkpoint_files'].items():
            checked_hash(args.source / name, expected)
        np.savez_compressed(args.output / 'forward.npz',
            **{'before_' + key: value for key, value in before.items()},
            **{'after_' + key: value for key, value in after.items()})
        result = {'status': 'migrated_saved_reloaded_no_SGD', 'source': str(args.source),
            'candidate': str(checkpoint), 'prepared': str(args.prepared), 'device': str(model.device),
            'prepared_json_sha256': prepared_hash, 'observations_sha256': data_hash,
            'no_game_control': True, 'new_SGD_updates': 0, 'counters': counters,
            'policy_variant': model.policy_variant, 'exploration_variant': model.exploration_variant,
            'reference_probability': calibration['reference_probability'],
            'target_probability_at_reference': args.target_probability,
            'original_reconstruction_errors': errors, 'reload_max_absolute_errors': reload_errors,
            'only_bias13_changed': True, 'Adam_RNG_counters_preserved': True, **shift,
            'function_preserved': False, 'new_episode_required': True,
            'claim_limit': 'One-time initialization, not clamp/floor/all-state target. Not certified; frozen live regression and native PPO comparison still required.'}
        (args.output / 'migration.json').write_text(json.dumps(migration, ensure_ascii=False, indent=2), encoding='utf-8')
        (args.output / 'verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(result, ensure_ascii=False))
    except BaseException as error:
        failure = {'status': 'failed_do_not_adopt_candidate', 'stage': stage,
                   'exception_class': type(error).__name__, 'message': str(error), 'new_SGD_updates': 0,
                   'artifacts': checkpoint_artifacts(args.output / 'candidate')}
        (args.output / 'failure.json').write_text(json.dumps(failure, ensure_ascii=False, indent=2), encoding='utf-8')
        raise


if __name__ == '__main__':
    main()
