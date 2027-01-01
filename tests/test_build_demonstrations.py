import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "runs/analysis/full_tactics_001/build_demonstrations.py"
spec = importlib.util.spec_from_file_location("build_full_tactic_demonstrations", SCRIPT)
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


def row(sequence, at, *, held=("w", "space"), pending=None, gap=False):
    return {"sequence": sequence, "read_ended": at, "mode": "combat_probe", "external_gap": gap,
            "input": {"enabled": True, "control_owner": "policy", "held": list(held),
                      "pending": {} if pending is None else pending},
            "slots": [{"valid": True, "animation_clock_observed": True}]}


def test_running_keep_requires_two_adjacent_reliable_physical_hold_rows_without_requests():
    proof = builder.running_keep_proof(row(10, 1.), row(11, 1.05), {9, 12})
    assert proof["one_control_tick_only"] and proof["not_original_sampled_action"]
    assert proof["does_not_extend_none"] and proof["interval_s"] == pytest.approx(.05)
    assert builder.running_keep_proof(row(10, 1.), row(11, 1.05), {11}) is None
    assert builder.running_keep_proof(row(10, 1.), row(11, 1.05, held=("w",)), set()) is None
    assert builder.running_keep_proof(row(10, 1.), row(11, 1.05, gap=True), set()) is None


def sequence_fixture(jump_id=10202030, *, jumping=True):
    rows = {}
    heavy_id = 27033250 if jump_id == 10202030 else 27033230
    for seq in range(10, 21):
        at = 1. + (seq - 10) * .05
        aid = (10000000 if seq < 12 else 10020210 if seq < 15 else
               jump_id if jumping and seq < 19 else heavy_id if jumping else 27032210)
        rows[seq] = row(seq, at, held=() if seq == 10 else ("w", "space"))
        rows[seq]["slots"][0].update(animation_internal_id=aid, sample_ended=at-.001,
                                    animation_elapsed_seconds=.2, animation_duration_seconds=3.)
    roles = [("run_start", 10, [1, 1, 0])]
    if jumping:
        roles += [("jump", 14, [1, 0, 12]), ("jump_heavy", 18, [1, 0, 3])]
    else:
        roles += [("run_heavy", 14, [1, 0, 3])]
    requests, events = [], {}
    for role, seq, action in roles:
        request_id = "fixture:" + role
        requests.append(dict(role=role, source_sequence=seq, action=action, request_id=request_id))
        events[request_id] = dict(event="action_sampled", event_seq=seq,
            monotonic=rows[seq]["read_ended"]+.005,
            request=dict(request_id=request_id, direction=action[0], sprint=action[1], tactic=action[2]))
    case = dict(name="running_jump_heavy" if jumping else "run_heavy_observed",
                status="completed", requests=requests, observations=[dict(sequence=seq) for seq in rows],
                running_probe=dict(status='observed_expected_heavy',
                    expected_heavy_animation_id=heavy_id if jumping else 27032210,
                    heavy_observed_id=heavy_id if jumping else 27032210))
    return case, rows, events


def test_direction_labels_match_production_not_circular_order():
    from pvpbot2.input_runtime import DIRECTIONS
    assert builder.DIRECTION_FROM_HELD == {frozenset(held): i for i, held in enumerate(DIRECTIONS)}
    for held, expected in ((('a',), 2), (('d',), 4), (('w', 'd'), 8)):
        action, _ = builder.reset_wait_proof(row(10, 1., held=held), row(11, 1.05, held=held),
            {}, expected_endpoint='guard_hold_and_sprint', kind='attack_to_guard')
        assert action == [expected, 0, 0]


def test_explicit_probe_sources_replace_legacy_and_reject_duplicates(tmp_path, monkeypatch):
    monkeypatch.setattr(builder, "ROOT", tmp_path)
    probe = tmp_path / "runs/live/new_probe"
    probe.mkdir(parents=True)
    assert builder.probe_sources([probe], True) == [("new_probe", probe)]
    with pytest.raises(ValueError, match="Duplicate"):
        builder.probe_sources([probe, probe], True)
    with pytest.raises(ValueError, match="inside runs"):
        builder.probe_sources([tmp_path], False)
    assert len(builder.probe_sources(None, False)) == 3


@pytest.mark.parametrize("jump_id", [10202000, 10202010, 10202030])
def test_running_jump_sequence_includes_initial_request_and_every_real_keep_tick(jump_id):
    case, rows, events = sequence_fixture(jump_id)
    result = builder.observed_sequence_labels(case, rows, events)
    assert set(result['labels']) == set(range(10, 19))
    assert result['labels'][10][0] == [1, 1, 0]
    assert result['labels'][14][0] == [1, 0, 12]
    assert result['labels'][18][0] == [1, 0, 3]
    assert result['confirmations']['jump']['observed_animation_id'] == jump_id
    assert result['confirmations']['jump_heavy']['observed_animation_id'] == (
        27033250 if jump_id == 10202030 else 27033230)
    assert result['complete_observed_keep_coverage'] and result['not_PPO']
    for seq in (11, 12, 13, 15, 16, 17):
        action, label = result['labels'][seq]
        assert action == [1, 0, 0]
        assert label['derived_proof']['does_not_extend_none']
        assert label['derived_proof']['interval_s'] == pytest.approx(.05)
    # A genuine new request is after the following observation; this last keep
    # is a real single tick, not an artificial extra command or prolonged None.
    assert result['labels'][13][1]['derived_proof']['next_boundary_expected_request_id'] == 'fixture:jump'
    assert result['labels'][17][1]['derived_proof']['next_boundary_expected_request_id'] == 'fixture:jump_heavy'


def test_running_heavy_sequence_has_no_implicit_jump_label():
    case, rows, events = sequence_fixture(jumping=False)
    result = builder.observed_sequence_labels(case, rows, events)
    assert set(result['labels']) == set(range(10, 15))
    assert result['confirmations']['run_heavy']['observed_animation_id'] == 27032210
    assert {r['role'] for _, r in result['labels'].values()} == {'run_start', 'derived_sequence_keep', 'run_heavy'}


def test_short_forward_jump_does_not_borrow_standing_jump_heavy_confirmation():
    case, rows, events = sequence_fixture(10202030)
    for seq in (19, 20): rows[seq]['slots'][0]['animation_internal_id'] = 27033230
    with pytest.raises(ValueError, match='sequence_animation_not_observed_after_jump_heavy'):
        builder.observed_sequence_labels(case, rows, events)


def test_running_probe_metadata_must_agree_with_finite_source_mapping_and_actual_outcome():
    case, rows, events = sequence_fixture(10202030)
    case['running_probe']['expected_heavy_animation_id'] = 27033230
    with pytest.raises(ValueError, match='sequence_running_probe_outcome_or_mapping_mismatch'):
        builder.observed_sequence_labels(case, rows, events)


@pytest.mark.parametrize('defect,reason', [
    ('failed_case', 'sequence_not_completed'),
    ('no_heavy', 'sequence_animation_not_observed_after_jump_heavy'),
    ('unknown_jump', 'sequence_animation_not_observed_after_jump'),
    ('mismatch_action', 'sequence_input_event_action_mismatch_jump'),
    ('intervening_request', 'sequence_intervening_request_before_jump_confirmation'),
    ('stale_source', 'sequence_unreliable_source_clock_jump'),
    ('future_request', 'sequence_physical_request_outside_source_tick_jump'),
])
def test_sequence_requires_completed_exact_physical_requests_and_new_reliable_animations(defect, reason):
    case, rows, events = sequence_fixture()
    if defect == 'failed_case': case['status'] = 'failed'
    elif defect == 'no_heavy':
        for seq in (19, 20): rows[seq]['slots'][0]['animation_internal_id'] = 10202030
    elif defect == 'unknown_jump':
        for seq in range(15, 19): rows[seq]['slots'][0]['animation_internal_id'] = 99999999
    elif defect == 'mismatch_action': events['fixture:jump']['request']['tactic'] = 2
    elif defect == 'intervening_request':
        events['other'] = dict(monotonic=rows[14]['read_ended']+.025, request=dict(request_id='other'))
    elif defect == 'stale_source': rows[14]['slots'][0]['sample_ended'] -= .1
    elif defect == 'future_request': events['fixture:jump']['monotonic'] += .1
    with pytest.raises(ValueError, match=reason):
        builder.observed_sequence_labels(case, rows, events)


def test_unknown_keep_tick_is_not_filled_or_called_complete():
    case, rows, events = sequence_fixture()
    rows[16]['external_gap'] = True
    result = builder.observed_sequence_labels(case, rows, events)
    assert 15 not in result['labels'] and 16 not in result['labels']
    assert set(result['required_endpoint_request_ids']) == set(events)
    assert not result['complete_observed_keep_coverage']
    assert {r['sequence'] for r in result['missing_keep_ticks']} == {15, 16}


def install_fake_replay(tmp_path, monkeypatch):
    """Test orchestration using a deterministic gate; never construct devices."""
    monkeypatch.setattr(builder, 'ROOT', tmp_path)
    here = tmp_path / 'runs/analysis/full_tactics_001'
    here.mkdir(parents=True)
    monkeypatch.setattr(builder, 'HERE', here)
    (here/'configuration_001.json').write_text(json.dumps({'job': 'runs/job.json'}))
    (tmp_path/'runs/job.json').write_text('{}')
    backend = SimpleNamespace(schema={'fixture': True}, _frame=lambda row: SimpleNamespace(
        observation=np.array([row['sequence'], row['slots'][0]['animation_internal_id']], dtype=np.float32)))
    monkeypatch.setattr(builder, 'make_backend', lambda cfg: (backend, {}))
    monkeypatch.setattr(builder, 'reset_replay', lambda *args: None)
    monkeypatch.setattr(builder, 'offline_mask', lambda *args: np.ones(27, dtype=bool))
    monkeypatch.setattr(builder, 'apply_recorded_request', lambda *args, **kwargs: None)
    probe = tmp_path / 'runs/live/new_probe'
    (probe/'learner').mkdir(parents=True)
    case, rows, events = sequence_fixture()
    (probe/'probe_result.json').write_text(json.dumps({'cases': [case]}))
    (probe/'probe_events.jsonl').write_text('')
    (probe/'learner/samples.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows.values()))
    (probe/'learner/input_events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events.values()))
    return probe, here/'new_dataset'


def test_explicit_cli_exports_only_selected_probe_and_checks_joint_gate(tmp_path, monkeypatch):
    probe, output = install_fake_replay(tmp_path, monkeypatch)
    checked = []
    def gate(backend, obs, mask, action):
        checked.append((int(obs[0]), list(action)))
        return True, {'head_mask_allowed': True, 'conditional_blocked': False}
    monkeypatch.setattr(builder, 'joint_action_allowed', gate)
    builder.main(['--probe-path', str(probe), '--output', str(output), '--include-reset-waits'])
    manifest = json.loads((output/'manifest.json').read_text())
    with np.load(output/'dataset.npz') as dataset:
        assert dataset['actions'].shape == (9, 3)
        assert dataset['masks'].shape == (9, 27)
    assert manifest['initialization_scope'] == 'explicit_probe_sources_only'
    assert manifest['legacy_datasets_implicitly_merged'] is False
    assert manifest['immutable_base_subset']['required'] is False
    assert manifest['sequence_audits'][0]['complete_sequence_exported']
    assert manifest['derived_sequence_keep']['labels'] == 6
    assert {seq for seq, _ in checked} == set(range(10, 19))
    assert {r['probe'] for r in manifest['accepted']} == {'new_probe'}
    assert all(r['sequence_confirmation']['request_id'] == r['physical_request_id']
               for r in manifest['accepted'] if r['physical_request_id'])


def test_joint_forbidden_endpoint_removes_entire_chain_including_run_start(tmp_path, monkeypatch):
    probe, output = install_fake_replay(tmp_path, monkeypatch)
    monkeypatch.setattr(builder, 'joint_action_allowed', lambda backend, obs, mask, action:
        (action[2] != 12, {'head_mask_allowed': True, 'conditional_blocked': action[2] == 12}))
    with pytest.raises(RuntimeError, match='dataset shape'):
        builder.main(['--probe-path', str(probe), '--output', str(output)])
    assert not (output/'dataset.npz').exists()
    report = json.loads((output/'rejection_report.json').read_text())
    assert report['trusted_labels'] is False
    assert report['sequence_audits'][0]['missing_legal_endpoint_ids'] == ['fixture:jump']
    assert report['sequence_audits'][0]['complete_sequence_exported'] is False
