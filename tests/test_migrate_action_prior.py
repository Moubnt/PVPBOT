"""Pure NumPy/JSON calibration/provenance tests; no model/GPU/SGD/game imports."""
import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/migrate_action_prior.py'
spec = importlib.util.spec_from_file_location('migrate_action_prior_cli', SCRIPT)
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


def fixture():
    schema = {'schema': 'synthetic', 'short_shape': [1, 2], 'long_shape': [1, 1], 'candidate_shape': [1, 1]}
    episodes, records = [], []
    for episode, start in [('synthetic:1', 100.), ('synthetic:2', 200.)]:
        episodes.append({'episode_id': episode, 'stage': 'A_roll', 'policy_version': 15,
                         'started_at': start, 'ended_at': start + 7, 'steps': 4})
        for step, offset in enumerate((0., 5., 5.5, 6.)):
            mask = [False] * 16
            for i in (0, 9, 12):
                mask[i] = True
            mask[13] = step != 2
            records.append({'episode_id': episode, 'step': step, 'policy_version': 15,
                'sequence': len(records), 'sampled_at': start + offset,
                'transition_id': episode + ':' + str(step), 'original_log_probability': -.5 if mask[13] else 0.,
                'original_value': -.2, 'sampled_action': [0, 0, 0], 'actual_mask': mask,
                'control': {'control_available': True, 'maintenance_active': False},
                'reward': 0., 'done': step == 3})
    info = {'kind': 'prepared_unvalidated_observation_reconstruction', 'schema': schema,
            'samples': 8, 'records': records, 'episodes': episodes, 'policy_version': 15, 'episode_range': [1, 2]}
    observations = np.zeros((8, 4), np.float32)
    masks = np.array([r['actual_mask'] for r in records], bool)
    actions = np.array([r['sampled_action'] for r in records], np.int64)
    p = np.array([.99, .6, 0., .8, .01, .7, 0., .9])
    probabilities = np.stack([1 - p, p, np.zeros(8), np.zeros(8)], axis=1)
    return info, observations, masks, actions, probabilities


def validate(info, observations, masks, actions):
    cli.validate_prepared_arrays(info, observations, masks, actions,
        schema={'schema': 'synthetic', 'short_shape': [1, 2], 'long_shape': [1, 1], 'candidate_shape': [1, 1]},
        policy_version=15, observation_shape=(4,))


def test_calibration_uses_each_episode_start_voluntary_rows_and_median():
    info, obs, masks, actions, probabilities = fixture()
    validate(info, obs, masks, actions)
    result = cli.calibrate_reference(info, probabilities)
    assert result['selected_row_indices'] == [1, 3, 5, 7]
    assert result['reference_probability'] == pytest.approx(.75)
    assert result['per_episode']['synthetic:1']['median'] == pytest.approx(.7)
    assert result['per_episode']['synthetic:2']['median'] == pytest.approx(.8)
    assert result['physical_life_independence_claim'] is False


@pytest.mark.parametrize('change', ['schema', 'policy', 'record_mask', 'record_action', 'nan_logp',
                                  'forced_logp', 'row_order', 'nan_observation', 'nonbool_mask', 'maintenance'])
def test_reject_invalid_prepared_contract(change):
    info, obs, masks, actions, _ = fixture()
    if change == 'schema': info['schema']['schema'] = 'wrong'
    elif change == 'policy': info['records'][1]['policy_version'] = 14
    elif change == 'record_mask': info['records'][1]['actual_mask'][14] = True
    elif change == 'record_action': info['records'][1]['sampled_action'][2] = 1
    elif change == 'nan_logp': info['records'][1]['original_log_probability'] = float('nan')
    elif change == 'forced_logp': info['records'][2]['original_log_probability'] = -.4
    elif change == 'row_order': info['records'][1], info['records'][2] = info['records'][2], info['records'][1]
    elif change == 'nan_observation': obs[0, 0] = float('nan')
    elif change == 'nonbool_mask': masks = masks.astype(int)
    elif change == 'maintenance': info['records'][1]['control']['maintenance_active'] = True
    with pytest.raises(ValueError): validate(info, obs, masks, actions)


def test_missing_late_voluntary_episode_and_nonfinite_probabilities_rejected():
    info, _, _, _, probabilities = fixture()
    probabilities[5, 1] = float('nan')
    with pytest.raises(ValueError): cli.calibrate_reference(info, probabilities)
    info, _, _, _, probabilities = fixture()
    for index in (5, 7):
        info['records'][index]['actual_mask'][13] = False
        probabilities[index] = [1, 0, 0, 0]
    with pytest.raises(ValueError, match='Each episode'):
        cli.calibrate_reference(info, probabilities)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def write_lines(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = b''.join((json.dumps(value) + '\n').encode() for value in values)
    path.write_bytes(payload)
    return cli.digest(path)


def source_fixture(root):
    info, obs, masks, actions, probabilities = fixture()
    source, run = root / 'checkpoint', root / 'run'
    source.mkdir()
    files = {}
    for name in ('model.zip', 'rng.pkl', 'extra_state.pkl'):
        (source / name).write_bytes(b'synthetic fixture, never loaded')
        files[name] = cli.digest(source / name)
    metadata = {'manifest': {'policy_version': 15}, 'files': files}
    write_json(source / 'manifest.json', metadata)
    config = {'stage': 'A_roll', 'fixed_normalization': {'schema': info['schema']},
              'arguments': {'resume': str(source)}}
    write_json(run / 'configuration.json', config)
    write_lines(run / 'episodes.jsonl', info['episodes'])
    script = root / 'scripts/audit_roll_input_dependency.py'
    script.parent.mkdir(); script.write_text('# synthetic source\n')
    info.update(run=str(run), script_sha256=cli.digest(script),
                source_configuration_sha256=cli.digest(run / 'configuration.json'))
    transitions, samples, events = [], [], []
    seq = 0
    for episode in info['episodes']:
        rows = [r for r in info['records'] if r['episode_id'] == episode['episode_id']]
        frames = []
        for stamp in [r['sampled_at'] for r in rows] + [episode['ended_at']]:
            frames.append({'sample_id': 'fixture:' + str(seq), 'sampled_at': stamp,
                           'episode_id': episode['episode_id'], 'external_gap': False})
            samples.append({'sequence': seq, 'read_ended': stamp}); seq += 1
        transitions.append({'event': 'episode_baseline', 'frame': frames[0]})
        events.extend([{'event': 'execution_mode', 'mode': 'evaluation', 'policy_kind': 'model'},
                       {'event': 'episode_started', 'episode_id': episode['episode_id']}])
        for i, row in enumerate(rows):
            row['sequence'] = int(frames[i]['sample_id'].rsplit(':', 1)[1])
            action = {'action_id': episode['episode_id'] + ':a' + str(i),
                      'from_sample_id': frames[i]['sample_id'], 'policy_version': 15,
                      'sampled_action': row['sampled_action'], 'actual_mask': row['actual_mask'],
                      'log_probability': row['original_log_probability'], 'value_estimate': row['original_value']}
            transitions.append({'event': 'transition', 'transition_id': row['transition_id'],
                'before': frames[i], 'after': frames[i + 1], 'action': action, 'trainable': True,
                'reward': 0., 'terminated': i == 3, 'truncated': False})
            events.append({'event': 'actuator_decision', **action})
        events.append({'event': 'episode_closed', 'episode_id': episode['episode_id']})
    info['source_selected_transitions_sha256'] = write_lines(run / 'transitions.jsonl', transitions)
    info['source_selected_raw_rows_sha256'] = write_lines(run / 'learner/samples.jsonl', samples)
    write_lines(run / 'events.jsonl', events)
    import hashlib
    info['source_selected_actuator_events_sha256'] = hashlib.sha256(b''.join(
        (json.dumps(event) + '\n').encode() for event in events if event['event'] == 'actuator_decision')).hexdigest()
    return info, source, metadata


def test_existing_source_hashes_checked_and_unselected_tail_not_parsed(tmp_path):
    info, source, metadata = source_fixture(tmp_path)
    run = Path(info['run'])
    for filename in ('transitions.jsonl', 'events.jsonl', 'learner/samples.jsonl'):
        with (run / filename).open('ab') as stream: stream.write(b'invalid unselected future tail')
    result = cli.verify_source_provenance(info, source, metadata, root=tmp_path)
    assert result['prepared_checkpoint_path_hash_was_recorded'] is False
    assert result['source_checkpoint_files'] == metadata['files']
    assert result['verified_selected_transitions_sha256'] == info['source_selected_transitions_sha256']


@pytest.mark.parametrize('change', ['config_hash', 'raw_hash', 'actuator_hash', 'record_value', 'preparer_hash', 'unbound_checkpoint'])
def test_source_provenance_rejects_mismatch(tmp_path, change):
    info, source, metadata = source_fixture(tmp_path)
    if change == 'config_hash': info['source_configuration_sha256'] = '0' * 64
    elif change == 'raw_hash': info['source_selected_raw_rows_sha256'] = '0' * 64
    elif change == 'actuator_hash': info['source_selected_actuator_events_sha256'] = '0' * 64
    elif change == 'record_value': info['records'][1]['original_value'] = .5
    elif change == 'preparer_hash': info['script_sha256'] = '0' * 64
    elif change == 'unbound_checkpoint':
        metadata = copy.deepcopy(metadata); metadata['manifest']['extra'] = 'different checkpoint'
        unbound = tmp_path / 'unbound'; unbound.mkdir()
        write_json(unbound / 'manifest.json', metadata); source = unbound
    with pytest.raises(ValueError): cli.verify_source_provenance(info, source, metadata, root=tmp_path)


def test_shift_verification_checks_native_odds_and_critic():
    info, _, masks, _, probabilities = fixture()
    before = {'probabilities': probabilities, 'values': np.ones((8, 1)),
              'actor_first_activations': np.ones((8, 3)), 'log_probabilities': np.zeros(8)}
    after = copy.deepcopy(before)
    delta = -.8
    odds = probabilities[:, 1] / probabilities[:, 0] * np.exp(delta)
    p = odds / (1 + odds)
    after['probabilities'] = np.stack([1 - p, p, np.zeros(8), np.zeros(8)], axis=1)
    assert cli.verify_shift(before, after, masks, delta)['critic_exactly_unchanged']
    after['values'][0, 0] += .001
    with pytest.raises(RuntimeError, match='critic'): cli.verify_shift(before, after, masks, delta)


def test_historical_preparer_requires_verified_original_archive(tmp_path):
    import zipfile
    info, source, metadata = source_fixture(tmp_path)
    relative = 'scripts/audit_roll_input_dependency.py'
    old = (tmp_path / relative).read_bytes()
    (tmp_path / relative).write_bytes(b'# edited current source')
    snapshot = Path(info['run']) / 'source_snapshot'; snapshot.mkdir()
    archive = snapshot / 'source.zip'
    with zipfile.ZipFile(archive, 'w') as stream: stream.writestr(relative, old)
    write_json(snapshot / 'manifest.json', {'complete': True,
        'source_manifest_hashes': {relative: info['script_sha256']},
        'archive': {'file': 'source.zip', 'sha256': cli.digest(archive)}})
    result = cli.verify_source_provenance(info, source, metadata, root=tmp_path)
    assert result['verified_preparer_source']['source'] == 'verified_original_run_archive'
    assert result['verified_preparer_source']['archived_code_executed'] is False
    with archive.open('ab') as stream: stream.write(b'changed archive')
    with pytest.raises(ValueError, match='hash mismatch'):
        cli.verify_source_provenance(info, source, metadata, root=tmp_path)
