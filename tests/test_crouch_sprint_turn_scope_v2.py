"""Actual saved lifecycle rows and bounded counterexamples; no device IO."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from pvpbot2.frame_data import FrameData
from pvpbot2 import full_pvp_env as env

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'runs/analysis/close_mixed_attacks_001/scope_crouch_sprint_turn_002'


def actual_rows():
    return json.loads((EVIDENCE / 'real_trace.json').read_text(encoding='utf-8'))['rows']


def scope_record(rows):
    scoped = [env.FullPVPBackend._scope_observation(row, row['slots'][1]) for row in rows]
    return dict(before=scoped[0], missing=scoped[1:-1]), scoped[-1]


@pytest.fixture(scope='module')
def backend():
    b = env.FullPVPBackend.__new__(env.FullPVPBackend)
    b.root = ROOT
    b.frames = FrameData.load()
    b._description_cache = {}
    b.emit = lambda *args, **kwargs: None
    return b


FAULTS = ('unknown_public', 'reviewed_attack', 'ordinary_movement', 'wrong_before', 'wrong_after',
          'changed_actor', 'missing_hp', 'external_gap', 'sequence_gap', 'edge_over_75ms',
          'stale_slot', 'invalid_slot', 'missing_endpoint_clock', 'nonunit_speed',
          'endpoint_span_over_bound', 'nine_missing_rows')


def fault_rows(fault):
    rows = actual_rows()
    slot = rows[4]['slots'][1]
    if fault in ('unknown_public', 'reviewed_attack', 'ordinary_movement'):
        slot['animation_b'] = dict(unknown_public=987654321, reviewed_attack=27032000,
                                   ordinary_movement=10020110)[fault]
    elif fault == 'wrong_before': rows[0]['slots'][1]['animation_internal_id'] = 10320110
    elif fault == 'wrong_after': rows[-1]['slots'][1]['animation_internal_id'] = 10020110
    elif fault == 'changed_actor': slot['local_id'] += 1
    elif fault == 'missing_hp': rows[4]['hp_micro']['complete'] = False
    elif fault == 'external_gap': rows[4]['external_gap'] = True
    elif fault == 'sequence_gap': rows[4]['sequence'] += 1
    elif fault == 'edge_over_75ms': rows[4]['read_ended'] = rows[3]['read_ended'] + .076
    elif fault == 'stale_slot': slot['sample_ended'] = rows[4]['read_ended'] - .101
    elif fault == 'invalid_slot': slot['valid'] = False
    elif fault == 'missing_endpoint_clock': rows[-1]['slots'][1]['animation_clock_observed'] = False
    elif fault == 'nonunit_speed': slot['animation_speed'] = .9
    elif fault in ('endpoint_span_over_bound', 'nine_missing_rows'):
        if fault == 'nine_missing_rows':
            rows = [rows[0], *[deepcopy(rows[2]) for _ in range(9)], rows[-1]]
        step = (.409 / (len(rows) - 1) if fault == 'endpoint_span_over_bound' else .035)
        for i, row in enumerate(rows):
            row['sequence'] = 16990 + i
            row['read_ended'] = rows[0]['read_ended'] + i * step
            for s in row['slots']:
                s['sample_ended'] = row['read_ended']
    else: raise AssertionError(fault)
    return rows


def test_actual_trace_resolves_without_rewriting_clock_or_completing_death(backend):
    rows = actual_rows()
    saved = deepcopy(rows)
    backend._clear_round_state()
    for row in rows:
        backend._observe_coverage(row)
    assert backend._coverage_gaps == {}
    hole = next(h for h in backend._coverage_clock_holes if h['actor'] == 'enemy')
    assert hole['method'] == 'public_crouch_sprint_turn_hiatus_phase_unknown'
    assert hole['resolved'] and hole['original_phase_replaced'] is False
    assert backend._death_instances == {} and backend._tail_active is False
    assert rows == saved
    assert all(r['slots'][1]['animation_elapsed_seconds'] is None for r in rows[1:-1])


@pytest.mark.parametrize('fault', FAULTS)
def test_long_family_bridge_rejects_counterexamples(backend, fault):
    rows = fault_rows(fault)
    saved = deepcopy(rows)
    method, reason = backend._clock_scope_resolution(*scope_record(rows))
    assert method is None and reason, (fault, method, reason)
    assert rows == saved


def test_generic_five_row_budget_unchanged_and_short_family_case_still_works(backend):
    assert env.MAX_PUBLIC_CLOCK_HIATUS_ROWS == 5
    assert env.MAX_PUBLIC_CLOCK_HIATUS_SPAN_S == .21
    rows = actual_rows()
    for row in rows:
        row['slots'][1].update(animation_a=10020110, animation_b=10020110)
    rows[0]['slots'][1].update(animation_internal_id=10020110, animation_elapsed_seconds=.1)
    rows[-1]['slots'][1].update(animation_internal_id=10020110, animation_elapsed_seconds=.1)
    assert backend._clock_scope_resolution(*scope_record(rows))[0] is None
    rows = actual_rows()[:5] + actual_rows()[-1:]
    rows[-1]['sequence'] = rows[-2]['sequence'] + 1
    rows[-1]['read_ended'] = rows[-2]['read_ended'] + .05
    for slot in rows[-1]['slots']: slot['sample_ended'] = rows[-1]['read_ended']
    assert backend._clock_scope_resolution(*scope_record(rows))[0] == 'public_hiatus_scope_phase_unknown'


def test_hash_bound_certificate_and_static_budget_match_production(backend):
    path = ROOT / env.SCOPE_EVIDENCE
    assert hashlib.sha256(path.read_bytes()).hexdigest() == env.SCOPE_EVIDENCE_SHA256
    certificate = json.loads(path.read_text(encoding='utf-8'))
    amendment = certificate['amendment_crouch_sprint_turn_v2']
    assert amendment['exact_added_nonemitting_ids'] == [10320010]
    assert amendment['bounds']['max_endpoint_span_s'] == env.MAX_CROUCH_SPRINT_TURN_HIATUS_SPAN_S
    assert amendment['bounds']['max_missing_rows'] == env.MAX_CROUCH_SPRINT_TURN_HIATUS_ROWS
    backend.game_semantics = dict(verified=True, profile_sha256=certificate['game_profile_sha256'])
    backend._verify_scope_configuration()
    assert backend._scope_reason(10320010) is None
    # Both old negative sentinels acquired separate finite certificates after
    # this v2 bridge test was written. That does not expand this bridge's IDs.
    assert 10320011 in env.UNNAMED_NONATTACK_ADDED_CLOCK_IDS
    assert backend._scope_reason(10320011) is None
    assert 10320011 not in env.CROUCH_SPRINT_TURN_PUBLIC_IDS
    assert certificate['left_thrust_jump_lifecycle_amendment']['added_direct_melee_ids']==[27033040]
    assert backend._scope_reason(27033040) is None
    assert 27033040 not in env.CROUCH_SPRINT_TURN_PUBLIC_IDS
    assert backend._scope_reason(987654321) is not None
    for identifier in (10320011,27033040):
        rows=actual_rows();rows[4]['slots'][1]['animation_b']=identifier
        assert backend._clock_scope_resolution(*scope_record(rows))[0] is None
