"""Offline replay of the fixed 006 R1-4 -> forward-roll clock hiatus."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from pvpbot2 import full_pvp_env as env
from pvpbot2.frame_data import FrameData
from pvpbot2 import light_chain_clock_scope as scope

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / 'runs/analysis/symmetric_combat_001/light_advance006_scope_fix/actual_record.json'
SAMPLES = FIXTURE.parent / 'samples_subset.json'
FRAMES = FrameData.load()


def hole():
    return json.loads(FIXTURE.read_text(encoding='utf8'))


def review(record, describe=None):
    return scope.review_light_chain_clock_scope(record, record['after'],
        describe=describe or (lambda identity: FRAMES.describe(identity, None)))


def backend():
    result = env.FullPVPBackend.__new__(env.FullPVPBackend)
    result.root = ROOT
    result.frames = FRAMES
    result._description_cache = {}
    result.emit = lambda *args, **kwargs: None
    return result


def test_real_fixed_rows_are_exact_source_projections_and_resolve_without_phase_repair():
    record = hole()
    original = deepcopy(record)
    selected = {row['sequence']: row for row in json.loads(SAMPLES.read_text(encoding='utf8'))}
    for item in [record['before'], *record['missing'], record['after']]:
        source = selected[item['sequence']]
        assert item == env.FullPVPBackend._scope_observation(source, source['slots'][0])
    assert review(record)['method'] == scope.METHOD_FOURTH_R1_ROLL
    assert review(record)['accepted']
    assert record == original
    for field in ('phase_reconstructed', 'attack_completion_inferred', 'terminal_or_hp_completion_inferred'):
        assert review(record)[field] is False
    assert backend()._clock_scope_resolution(record, record['after']) == (scope.METHOD_FOURTH_R1_ROLL, None)
    assert record['additional_scope_evidence_sha256'] == scope.EVIDENCE_SHA256
    assert record['before'] == original['before'] and record['missing'] == original['missing']
    assert record['after'] == original['after']


@pytest.mark.parametrize('fault', (
    'other_attack', 'other_roll', 'reversed_public_channels', 'extra_public_id',
    'missing_public_handover', 'two_rows', 'four_rows', 'long_span', 'long_edge',
    'source_early', 'source_late', 'after_old_phase', 'after_bad_duration',
    'source_nan', 'source_clock', 'fabricated_missing_phase', 'fabricated_missing_duration', 'missing_body',
    'identity_change', 'stale', 'sequence_gap', 'hp_gap', 'external_gap', 'maintenance', 'speed',
))
def test_unreviewed_or_unreliable_handover_still_rejected(fault):
    record = hole()
    before, missing, after = record['before'], record['missing'], record['after']
    if fault == 'other_attack': before['slot']['animation_internal_id'] = 27032020
    elif fault == 'other_roll': after['slot']['animation_internal_id'] = 27111
    elif fault == 'reversed_public_channels':
        missing[-1]['slot'].update(animation_a=27110, animation_b=27032030)
    elif fault == 'extra_public_id': missing[1]['slot']['animation_a'] = 5002
    elif fault == 'missing_public_handover': missing[-1]['slot']['animation_b'] = 27032030
    elif fault == 'two_rows': missing.pop()
    elif fault == 'four_rows': missing.append(deepcopy(missing[-1]))
    elif fault == 'long_span': after['at'] += .02; after['slot']['sample_ended'] += .02
    elif fault == 'long_edge': missing[0]['at'] -= .03; missing[0]['slot']['sample_ended'] -= .03
    elif fault == 'source_early': before['slot']['animation_elapsed_seconds'] = .65
    elif fault == 'source_late': before['slot']['animation_elapsed_seconds'] = .75
    elif fault == 'after_old_phase': after['slot']['animation_elapsed_seconds'] = .4
    elif fault == 'after_bad_duration': after['slot']['animation_duration_seconds'] = .1
    elif fault == 'source_nan': before['slot']['animation_elapsed_seconds'] = float('nan')
    elif fault == 'source_clock': before['slot']['animation_clock_observed'] = False
    elif fault == 'fabricated_missing_phase': missing[0]['slot']['animation_elapsed_seconds'] = .75
    elif fault == 'fabricated_missing_duration': missing[0]['slot']['animation_duration_seconds'] = 1.6
    elif fault == 'missing_body': missing[0]['slot']['animation_internal_id'] = 27110
    elif fault == 'identity_change': missing[0]['slot']['local_id'] += 1
    elif fault == 'stale': missing[0]['slot']['sample_ended'] -= .1
    elif fault == 'sequence_gap': missing[0]['sequence'] -= 1
    elif fault == 'hp_gap': missing[0]['hp_micro_complete'] = False
    elif fault == 'external_gap': missing[0]['external_gap'] = True
    elif fault == 'maintenance': missing[0]['mode'] = 'maintenance'
    elif fault == 'speed': missing[0]['slot']['animation_speed'] = .9
    assert not review(record)['accepted']


@pytest.mark.parametrize('fault', ('source_bullet', 'target_bullet', 'target_other', 'target_attack',
                                  'target_unknown', 'source_window', 'dodge_window', 'version'))
def test_catalog_changes_do_not_pass(fault):
    def describe(identity):
        result = deepcopy(FRAMES.describe(identity, None))
        if fault == 'source_bullet' and identity == 27032030: result['bullet_spawn_windows'] = [{}]
        elif identity == 27110:
            if fault == 'target_bullet': result['bullet_spawn_windows'] = [{}]
            elif fault == 'target_other': result['other_event_windows'] = [{}]
            elif fault == 'target_attack': result['attack_windows'] = [{}]
            elif fault == 'target_unknown': result['animation_known'] = False
            elif fault == 'version': result['version'] = '1.14.1'
        elif identity == 27032030:
            if fault == 'source_window': result['attack_windows'][0]['end_tae'] += 1
            elif fault == 'dodge_window':
                next(x for x in result['cancels'] if x['kind'] == 'Dodge')['regular']['start_tae'] += 1
        return result
    assert not review(hole(), describe)['accepted']


def test_reliable_damage_is_preserved_not_mistaken_for_invalid_scope_or_settled_hp():
    record = hole()
    for item in [*record['missing'][1:], record['after']]: item['slot']['hp'] -= 100
    record['missing'][1]['hp_micro_events'].append({'actor': 'self', 'kind': 'damage', 'old': 2612,
        'new': 2512, 'max_hp': 2612, 'identity': record['before']['slot']['local_id'],
        'at': record['missing'][1]['at'], 'reliable_interval': True})
    original = deepcopy(record)
    proof = review(record)
    assert proof['accepted'] and not proof['terminal_or_hp_completion_inferred']
    assert record == original


def test_hash_bound_combined_evidence_retains_previous_two_shapes_and_fixed_scope():
    assert hashlib.sha256((ROOT / scope.EVIDENCE).read_bytes()).hexdigest() == scope.EVIDENCE_SHA256
    assert hashlib.sha256((ROOT / scope.ACTUAL_RECORDS).read_bytes()).hexdigest() == scope.ACTUAL_RECORDS_SHA256
    certificate = json.loads((ROOT / scope.EVIDENCE).read_text(encoding='utf8'))
    records = json.loads((ROOT / scope.ACTUAL_RECORDS).read_text(encoding='utf8'))['records']
    assert [review(r)['method'] for r in records] == [scope.METHOD_BLEND, scope.METHOD_RESIDUE, scope.METHOD_FOURTH_R1_ROLL]
    assert certificate['new_clock_scope_ids'] == certificate['new_attack_ids'] == certificate['new_projectile_ids'] == []
    assert scope.R1_IDS == frozenset((27032000, 27032010, 27032020))
    assert set(certificate['exact_endpoint_internal_ids']) <= env.CLOCK_SCOPE_IDS
    b = backend()
    base = json.loads((ROOT / env.SCOPE_EVIDENCE).read_text(encoding='utf8'))
    b.game_semantics = {'verified': True, 'profile_sha256': base['game_profile_sha256']}
    b._verify_scope_configuration()
