"""Fixture coverage for the offline local mixed-attack diagnostic."""
from __future__ import annotations

import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "runs" / "analysis" / "close_mixed_attacks_001" / "analyze_local.py"
SPEC = importlib.util.spec_from_file_location("local_mixed_attack_analysis", SCRIPT)
assert SPEC and SPEC.loader
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


class _Frames:
    def describe(self, animation_id, elapsed):
        if animation_id in (27110, 27111, 27112, 27113):
            return {
                "animation_known": True, "attacks_known": False, "attack_windows": [],
                "iframes_known": True,
                "iframes": [{"active_now": elapsed is not None and 0.0 <= elapsed <= .433,
                             "optional": False, "start_seconds": 0.0, "end_seconds": .433}],
            }
        if animation_id != 900:
            return {"animation_known": True, "attacks_known": True, "attack_windows": [], "iframes_known": False, "iframes": []}
        return {
            "animation_known": True,
            "attacks_known": True,
            "attack_windows": [{"active_now": elapsed is not None and elapsed >= 0.1}],
            "iframes_known": False, "iframes": [],
        }


class _EarlyWindowFrames(_Frames):
    def describe(self, animation_id, elapsed):
        if animation_id != 900:
            return super().describe(animation_id, elapsed)
        return {
            "animation_known": True,
            "attacks_known": True,
            "attack_windows": [{"active_now": elapsed is not None and .10 <= elapsed < .15}],
            "iframes_known": False, "iframes": [],
        }


class _LateWindowFrames(_Frames):
    def describe(self, animation_id, elapsed):
        if animation_id != 900:
            return super().describe(animation_id, elapsed)
        return {
            "animation_known": True, "attacks_known": True,
            "attack_windows": [{"active_now": elapsed is not None and elapsed >= .25}],
            "iframes_known": False, "iframes": [],
        }


def _row(sequence: int, at: float, *, self_id: int = 100, internal_id: int = 900, public_id: int = 900, duration: float = 3.0, iframe: bool = False, hp_events=None):
    return {
        "sequence": sequence,
        "read_ended": at,
        "mode": "combat",
        "external_gap": False,
        "input": {"enabled": False, "held": [], "pending": {}},
        "hp_micro": {
            "complete": True, "source_error": None, "invalid_ranges": [], "events": hp_events or [],
            "start": {"self": {"valid": True}}, "end": {"self": {"valid": True}},
        },
        "slots": [
            {"valid": True, "animation_clock_observed": True, "animation_internal_id": self_id,
             "animation_elapsed_seconds": at, "roll_iframe_effect_observed": True,
             "roll_iframe_effect_present": iframe, "position_x": 0.0, "position_z": 0.0},
            {"valid": True, "animation_clock_observed": True, "animation_a": public_id, "animation_b": public_id,
             "animation_a_observed": True, "animation_b_observed": True, "animation_internal_id": internal_id,
             "animation_elapsed_seconds": at, "animation_duration_seconds": duration, "sample_ended": at, "position_x": 1.0, "position_z": 0.0,
             "facing_x": -1.0, "facing_z": 0.0, "local_id": 2, "read_errors": {}},
        ],
    }


def test_clean_opening_chain_and_internal_instance_accounting_are_separate():
    samples = [_row(index, index * .05, self_id=27110 if index else 100, iframe=index in (1, 2)) for index in range(42)]
    transitions = []
    for index, row in enumerate(samples):
        transitions.append({
            "before": {"episode_id": "e1", "sampled_at": row["read_ended"], "observation_ref": f"learner/samples.jsonl:sequence={index}"},
            "action": {"action_id": "r0" if index == 0 else f"r{index}", "sampled_at": .01 if index == 0 else row["read_ended"], "sampled_action": [0, 0, 1] if index == 0 else [0, 0, 0]},
            "hp_events": [],
        })
    result = analysis.analyze_records(
        [{"episode_id": "e1", "started_at": 0.0, "ended_at": 2.05, "truncated": True}],
        samples, transitions,
        [{"event": "key_event", "operation": "press", "key": "space", "request_id": "r0", "monotonic": .02}],
        _Frames(),
    )
    assert result["clean_opening_result"] == {
        "local_clean_opening_reactive_iframe_observed": 1, "no_damage_observed": 1, "damage_observed": 0,
        "unknown": 0, "formal_DF_v3_successes_changed": False,
    }
    account = result["animation_id_accounting"]
    assert account[0]["animation_id"] == 900
    assert account[0]["observed_instances"] == 1
    assert account[0]["direct_attack_window_observed_instances"] == 1
    assert account[0]["complete_no_damage_followups"] == 1
    response = result["instance_response_accounting"][0]
    assert response["observed_instances"] == 1
    assert response["near_effective_threat_instances"] == 1
    assert response["reactive_iframe_no_damage_observed"] == 1
    assert response["unknown_response_near_threat_instances"] == 0
    assert result["episode_animation_response_accounting"][0]["episode_id"] == "e1"


def test_incomplete_episode_set_is_refused():
    try:
        analysis.analyze_records([{"episode_id": "e1"}], [], [], [], _Frames())
    except ValueError as error:
        assert "incomplete" in str(error)
    else:
        raise AssertionError("open episode must not be analyzed")


def test_reliable_internal_direct_attack_is_a_clean_opening_source_when_ab_is_not():
    samples = [_row(index, index * .05, self_id=27110 if index else 100, public_id=100, iframe=index in (1, 2)) for index in range(42)]
    transitions = [
        {
            "before": {"episode_id": "e1", "sampled_at": row["read_ended"], "observation_ref": f"learner/samples.jsonl:sequence={index}"},
            "action": {"action_id": "r0" if index == 0 else f"r{index}", "sampled_at": .01 if index == 0 else row["read_ended"], "sampled_action": [0, 0, 1] if index == 0 else [0, 0, 0]},
            "hp_events": [],
        }
        for index, row in enumerate(samples)
    ]
    result = analysis.analyze_records(
        [{"episode_id": "e1", "started_at": 0.0, "ended_at": 2.05, "truncated": True}], samples, transitions,
        [{"event": "key_event", "operation": "press", "key": "space", "request_id": "r0", "monotonic": .02}], _Frames(),
    )
    assert result["clean_opening_result"]["local_clean_opening_reactive_iframe_observed"] == 1
    assert result["clean_opening_cases"][0]["opening_source"]["source_kind"] == "animation_internal_id"


def test_invalid_internal_duration_is_not_a_clean_opening_source():
    samples = [_row(index, index * .05, public_id=100, duration=0.0) for index in range(42)]
    transitions = [
        {
            "before": {"episode_id": "e1", "sampled_at": row["read_ended"], "observation_ref": f"learner/samples.jsonl:sequence={index}"},
            "action": {"action_id": f"r{index}", "sampled_at": row["read_ended"], "sampled_action": [0, 0, 0]},
            "hp_events": [],
        }
        for index, row in enumerate(samples)
    ]
    result = analysis.analyze_records(
        [{"episode_id": "e1", "started_at": 0.0, "ended_at": 2.05, "truncated": True}], samples, transitions, [], _Frames(),
    )
    assert result["clean_opening_cases"][0]["status"] == "unknown"
    assert result["clean_opening_cases"][0]["reason"] == "no_reliable_A_or_B_or_internal_direct_attack"


def test_hp_micro_and_trajectory_amounts_mark_damage_instead_of_zero():
    micro_event = {"actor": "self", "kind": "damage", "at": .50, "old": 2470, "new": 2232, "event_seq": 73, "reliable_interval": True}
    samples = [_row(index, index * .05, self_id=27110 if index else 100, iframe=index in (1, 2), hp_events=[micro_event] if index == 10 else []) for index in range(42)]
    transitions = [
        {
            "before": {"episode_id": "e1", "sampled_at": row["read_ended"], "observation_ref": f"learner/samples.jsonl:sequence={index}"},
            "action": {"action_id": "r0" if index == 0 else f"r{index}", "sampled_at": .01 if index == 0 else row["read_ended"], "sampled_action": [0, 0, 1] if index == 0 else [0, 0, 0]},
            "hp_events": [{"actor": "self", "kind": "damage", "amount": 238, "event_sequence": 73, "interval_start": .495, "interval_end": .50, "scope": "combat"}] if index == 10 else [],
        }
        for index, row in enumerate(samples)
    ]
    result = analysis.analyze_records(
        [{"episode_id": "e1", "started_at": 0.0, "ended_at": 2.05, "truncated": True}], samples, transitions,
        [{"event": "key_event", "operation": "press", "key": "space", "request_id": "r0", "monotonic": .02}], _Frames(),
    )
    assert result["clean_opening_cases"][0]["status"] == "local_clean_opening_reactive_iframe_damage_observed"
    assert result["clean_opening_cases"][0]["two_second_local_followup"]["self_damage"] == 238
    assert result["animation_id_accounting"][0]["damage_observed_followups"] == 1


def test_missing_trajectory_event_is_unknown_not_zero_damage():
    micro_event = {"actor": "self", "kind": "damage", "at": .50, "old": 2470, "new": 2232, "event_seq": 73, "reliable_interval": True}
    samples = [_row(index, index * .05, self_id=27110 if index else 100, iframe=index in (1, 2), hp_events=[micro_event] if index == 10 else []) for index in range(42)]
    transitions = [
        {
            "before": {"episode_id": "e1", "sampled_at": row["read_ended"], "observation_ref": f"learner/samples.jsonl:sequence={index}"},
            "action": {"action_id": "r0" if index == 0 else f"r{index}", "sampled_at": .01 if index == 0 else row["read_ended"], "sampled_action": [0, 0, 1] if index == 0 else [0, 0, 0]},
            "hp_events": [],
        }
        for index, row in enumerate(samples)
    ]
    result = analysis.analyze_records(
        [{"episode_id": "e1", "started_at": 0.0, "ended_at": 2.05, "truncated": True}], samples, transitions,
        [{"event": "key_event", "operation": "press", "key": "space", "request_id": "r0", "monotonic": .02}], _Frames(),
    )
    case = result["clean_opening_cases"][0]
    assert case["status"] == "unknown"
    assert case["reason"] == "hp_micro_trajectory_event_mismatch"
    assert case["two_second_local_followup"]["self_damage"] is None


def test_roll_already_active_before_space_is_not_counted_as_reactive():
    samples = [_row(index, index * .05, self_id=27110, iframe=True) for index in range(42)]
    transitions = [
        {
            "before": {"episode_id": "e1", "sampled_at": row["read_ended"], "observation_ref": f"learner/samples.jsonl:sequence={index}"},
            "action": {"action_id": "r0" if index == 0 else f"r{index}", "sampled_at": .01 if index == 0 else row["read_ended"], "sampled_action": [0, 0, 1] if index == 0 else [0, 0, 0]},
            "hp_events": [],
        }
        for index, row in enumerate(samples)
    ]
    result = analysis.analyze_records(
        [{"episode_id": "e1", "started_at": 0.0, "ended_at": 2.05, "truncated": True}], samples, transitions,
        [{"event": "key_event", "operation": "press", "key": "space", "request_id": "r0", "monotonic": .02}], _Frames(),
    )
    response = result["instance_response_accounting"][0]["responses"][0]
    assert response["response_status"] == "unknown"
    assert response["reason"] == "no_new_observed_roll"


def test_late_roll_after_observed_attack_window_is_unconfirmed_not_no_damage_success():
    samples = [_row(index, index * .05, self_id=27110 if index >= 5 else 100, iframe=index == 5) for index in range(42)]
    transitions = [
        {
            "before": {"episode_id": "e1", "sampled_at": row["read_ended"], "observation_ref": f"learner/samples.jsonl:sequence={index}"},
            "action": {"action_id": f"r{index}", "sampled_at": row["read_ended"], "sampled_action": [0, 0, 1] if index == 4 else [0, 0, 0]},
            "hp_events": [],
        }
        for index, row in enumerate(samples)
    ]
    result = analysis.analyze_records(
        [{"episode_id": "e1", "started_at": 0.0, "ended_at": 2.05, "truncated": True}], samples, transitions,
        [{"event": "key_event", "operation": "press", "key": "space", "request_id": "r4", "monotonic": .22}], _EarlyWindowFrames(),
    )
    response = result["instance_response_accounting"][0]["responses"][0]
    assert response["response_status"] == "unknown"
    assert response["reason"] == "unconfirmed_attack_window_coverage"
    summary = result["instance_response_accounting"][0]
    assert summary["reactive_iframe_no_damage_observed"] == 0
    assert summary["unconfirmed_attack_window_coverage_near_threat_instances"] == 1


def test_episode_hp_ledger_includes_closed_death_draining_tail_only_for_reconciliation():
    tail_event = {"actor": "self", "kind": "damage", "at": .05, "old": 2470, "new": 2212, "event_seq": 88, "reliable_interval": True}
    combat = _row(0, 0.0)
    draining = _row(1, .05, hp_events=[tail_event])
    draining["mode"] = "death_draining"
    transitions = [{
        "before": {"episode_id": "e1", "sampled_at": 0.0, "observation_ref": "learner/samples.jsonl:sequence=0"},
        "action": {"action_id": "r0", "sampled_at": .01, "sampled_action": [0, 0, 0]},
        "hp_events": [{"actor": "self", "kind": "damage", "amount": 258, "event_sequence": 88, "interval_start": .045, "interval_end": .05, "scope": "combat"}],
    }]
    result = analysis.analyze_records(
        [{"episode_id": "e1", "started_at": 0.0, "ended_at": .1, "truncated": True, "damage_taken": 258}],
        [combat, draining], transitions, [], _Frames(),
    )
    ledger = result["episode_hp_ledger"][0]
    assert ledger["hp_micro_trajectory_reconciled"] is True
    assert ledger["reconciled_combat_damage"] == 258
    assert ledger["matches_declared_damage_taken"] is True


def test_second_roll_with_observed_overlap_is_selected_without_hiding_first_attempt():
    samples = [_row(index, index * .05, self_id=27110 if index else 100, iframe=index in (1, 5, 6)) for index in range(42)]
    samples[5]["slots"][0]["animation_elapsed_seconds"] = .01
    samples[6]["slots"][0]["animation_elapsed_seconds"] = .06
    transitions = [
        {
            "before": {"episode_id": "e1", "sampled_at": row["read_ended"], "observation_ref": f"learner/samples.jsonl:sequence={index}"},
            "action": {"action_id": f"r{index}", "sampled_at": row["read_ended"], "sampled_action": [0, 0, 1] if index in (0, 4) else [0, 0, 0]},
            "hp_events": [],
        }
        for index, row in enumerate(samples)
    ]
    result = analysis.analyze_records(
        [{"episode_id": "e1", "started_at": 0.0, "ended_at": 2.05, "truncated": True}], samples, transitions,
        [
            {"event": "key_event", "operation": "press", "key": "space", "request_id": "r0", "monotonic": .02},
            {"event": "key_event", "operation": "press", "key": "space", "request_id": "r4", "monotonic": .22},
        ], _LateWindowFrames(),
    )
    response = result["instance_response_accounting"][0]["responses"][0]
    assert response["roll_attempt_count"] == 2
    assert response["selected_attempt_index"] == 1
    assert response["response_status"] == "reactive_iframe_no_damage_observed"
    assert response["roll_attempts"][0]["status"] == "unconfirmed_attack_window_coverage"
    assert response["roll_attempts"][1]["status"] == "attack_window_iframe_overlap_observed"


def test_jump_family_link_rejects_a_local_gap():
    head, landing = _row(0, 0.0, internal_id=27033030), _row(1, .2, internal_id=27033070)
    head_instance = {"animation_id": 27033030, "row_index": 0, "row": head}
    landing_instance = {"animation_id": 27033070, "row_index": 1, "row": landing}
    assert analysis._continuous_segment_link([head, landing], head_instance, landing_instance) is False


def test_cached_iframe_effect_after_mandatory_roll_window_does_not_prove_iframe():
    active_without_cached_effect = _row(0, .10, self_id=27110, iframe=False)
    active_proof = analysis._mandatory_roll_iframe_proof(_Frames(), active_without_cached_effect, 27110)
    assert active_proof is not None
    assert active_proof["cached_roll_iframe_effect_present_auxiliary"] is False
    row = _row(1, .50, self_id=27110, iframe=True)
    proof = analysis._mandatory_roll_iframe_proof(_Frames(), row, 27110)
    assert proof is None


def test_active_attack_window_geometry_qualifies_a_backstep_that_started_far_and_away():
    samples = [_row(index, index * .05, self_id=27110 if index else 100, iframe=index in (1, 2)) for index in range(42)]
    source_enemy = samples[0]["slots"][1]
    source_enemy.update(position_x=2.8, position_z=0.0, facing_x=1.0, facing_z=0.0)
    transitions = [
        {
            "before": {"episode_id": "e1", "sampled_at": row["read_ended"], "observation_ref": f"learner/samples.jsonl:sequence={index}"},
            "action": {"action_id": "r0" if index == 0 else f"r{index}", "sampled_at": .01 if index == 0 else row["read_ended"], "sampled_action": [0, 0, 1] if index == 0 else [0, 0, 0]},
            "hp_events": [],
        }
        for index, row in enumerate(samples)
    ]
    result = analysis.analyze_records(
        [{"episode_id": "e1", "started_at": 0.0, "ended_at": 2.05, "truncated": True}], samples, transitions,
        [{"event": "key_event", "operation": "press", "key": "space", "request_id": "r0", "monotonic": .02}], _Frames(),
    )
    response = result["instance_response_accounting"][0]["responses"][0]
    assert response["source"]["near_and_facing"] is False
    assert response["geometry_evidence"]["active_attack_window"]["first_active_near_and_facing"]["sequence"] == 2
    assert response["threat_geometry_basis"] == "active_attack_window"
    assert response["response_status"] == "reactive_iframe_no_damage_observed"


def test_all_observed_active_rows_far_or_away_remain_non_near():
    source = _row(0, 0.0)
    active = _row(1, .1)
    for row in (source, active):
        row["slots"][1].update(position_x=2.8, position_z=0.0, facing_x=1.0, facing_z=0.0)
    evidence = analysis._instance_geometry_evidence(_Frames(), 900, source, [source, active])
    assert evidence["source"]["near_and_facing"] is False
    assert evidence["active_attack_window"]["active_window_near_and_facing_rows"] == 0
    assert evidence["disposition"] == "not_near_or_not_facing"
