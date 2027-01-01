from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from pvpbot2.full_pvp_env import FullPVPBackend
from pvpbot2.public29108_clock_scope import (
    EVIDENCE,
    EVIDENCE_SHA256,
    FRAME_MANIFEST,
    FRAME_MANIFEST_SHA256,
    METHOD_BODY,
    METHOD_NO_FP,
    NO_FP_MOVE_OPEN_S,
    review_public29108_clock_scope,
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def evidence():
    return json.loads((ROOT / EVIDENCE).read_text(encoding="utf8"))


def _scope_row(row):
    result = deepcopy(row)
    error = (result["slot"].pop("read_errors", {}) or {}).get("animation_clock")
    if error:
        result["slot"]["animation_clock_pair_error"] = error
    micro = result.pop("hp_micro")
    result.update(
        hp_micro_complete=micro["complete"],
        hp_micro_events=micro["events"],
        hp_micro_from_at=micro["from_at"],
        hp_micro_through_at=micro["through_at"],
        zero_hp_observed_actors=micro["zero_hp_observed_actors"],
    )
    return result


def _case(evidence, index):
    rows = [_scope_row(row) for row in evidence["cases"][index]["rows"]]
    return dict(actor="self", before=rows[0], missing=rows[1:-1]), rows[-1]


def _describe(evidence):
    return lambda identity: evidence["frame_descriptions"][str(identity)]


def _review(evidence, index, record=None, after=None):
    if record is None:
        record, after = _case(evidence, index)
    return review_public29108_clock_scope(record, after, describe=_describe(evidence))


def test_evidence_and_frame_manifest_are_hash_bound():
    assert hashlib.sha256((ROOT / EVIDENCE).read_bytes()).hexdigest() == EVIDENCE_SHA256
    assert hashlib.sha256((ROOT / FRAME_MANIFEST).read_bytes()).hexdigest() == FRAME_MANIFEST_SHA256


@pytest.mark.parametrize("index,missing_index,head", [(0, 1, 10020112), (1, 1, 10020113)])
def test_scope_projection_retains_only_the_exact_raw_pair_audit_evidence(
        evidence, index, missing_index, head):
    raw = deepcopy(evidence["cases"][index]["rows"][missing_index])
    source = dict(sequence=raw["sequence"], read_ended=raw["at"], mode=raw["mode"],
                  external_gap=raw["external_gap"], slots=[raw["slot"]],
                  input=raw["input"], hp_micro=raw["hp_micro"])
    projected = FullPVPBackend._scope_observation(source, source["slots"][0])
    assert f"head={head}, companion=10029108" in projected["slot"]["animation_clock_pair_error"]
    source["slots"][0]["read_errors"]["animation_clock"] = (
        source["slots"][0]["read_errors"]["animation_clock"].replace(str(head), "10020114"))
    assert "animation_clock_pair_error" not in FullPVPBackend._scope_observation(
        source, source["slots"][0])["slot"]


@pytest.mark.parametrize("index,method,sequences", [
    (0, METHOD_BODY, [4071, 4072, 4073]),
    (1, METHOD_NO_FP, [4205, 4206, 4207, 4208]),
])
def test_two_real_058_chains_are_accepted_without_reconstructing_or_mutating(
        evidence, index, method, sequences):
    record, after = _case(evidence, index)
    for row in record["missing"]:
        row["actual_mask"] = {"light": False, "roll": False, "guard": False}
    snapshot = deepcopy((record, after))
    result = _review(evidence, index, record, after)
    assert result["accepted"] and result["method"] == method
    assert result["observation_sequences"] == sequences
    for key in ("phase_reconstructed", "public_AB_used_as_internal_clock",
                "missing_row_decision_masks_reopened", "attack_completion_inferred",
                "terminal_or_hp_completion_inferred", "damage_owner_inferred"):
        assert result[key] is False
    assert result["recorded_hp_micro_events_retained"] is True
    assert (record, after) == snapshot
    for row in record["missing"]:
        assert row["slot"]["animation_internal_id"] is None
        assert row["slot"]["animation_elapsed_seconds"] is None
        assert row["actual_mask"] == {"light": False, "roll": False, "guard": False}


def test_reliable_damage_ledger_is_retained_not_used_as_clock_or_owner(evidence):
    record, after = _case(evidence, 0)
    event = dict(actor="self", at=record["missing"][0]["at"] - .01,
                 old=883, new=800, max_hp=2612, identity=record["before"]["slot"]["local_id"],
                 kind="damage", reliable_interval=True)
    record["missing"][0]["hp_micro_events"] = [event]
    snapshot = deepcopy(record)
    result = _review(evidence, 0, record, after)
    assert result["accepted"]
    assert result["damage_owner_inferred"] is False
    assert record == snapshot and record["missing"][0]["hp_micro_events"] == [event]


@pytest.mark.parametrize("fault", [
    "wrong_raw_pair", "wrong_public_shape", "invented_phase", "hp_incomplete",
    "hp_interval_gap", "unreliable_hp_event", "external_gap", "actor_changed",
    "sequence_gap", "edge_too_large", "endpoint_clock_missing", "static_track_changed",
])
def test_body_contract_fails_closed_at_key_boundaries(evidence, fault):
    local = deepcopy(evidence)
    record, after = _case(local, 0)
    middle = record["missing"][0]
    if fault == "wrong_raw_pair":
        middle["slot"]["animation_clock_pair_error"] = middle["slot"]["animation_clock_pair_error"].replace("10020112", "10020113")
    elif fault == "wrong_public_shape":
        middle["slot"]["animation_b"] = 10020111
    elif fault == "invented_phase":
        middle["slot"]["animation_elapsed_seconds"] = .4
    elif fault == "hp_incomplete":
        middle["hp_micro_complete"] = False
    elif fault == "hp_interval_gap":
        middle["hp_micro_from_at"] += .001
    elif fault == "unreliable_hp_event":
        middle["hp_micro_events"] = [{"reliable_interval": False}]
    elif fault == "external_gap":
        middle["external_gap"] = True
    elif fault == "actor_changed":
        middle["slot"]["local_id"] += 1
    elif fault == "sequence_gap":
        after["sequence"] += 1
    elif fault == "edge_too_large":
        middle["at"] = record["before"]["at"] + .076
    elif fault == "endpoint_clock_missing":
        after["slot"]["animation_clock_observed"] = False
    else:
        local["frame_descriptions"]["10029108"]["attack_windows"] = [{"start_tae": 1, "end_tae": 2}]
    assert not _review(local, 0, record, after)["accepted"]


@pytest.mark.parametrize("fault", [
    "early_skill", "one_missing", "third_missing", "wrong_raw_pair", "wrong_endpoint",
    "wrong_public_shape", "span_too_large", "changed_move_window",
])
def test_no_fp_contract_requires_exact_settled_two_row_shape(evidence, fault):
    local = deepcopy(evidence)
    record, after = _case(local, 1)
    if fault == "early_skill":
        record["before"]["slot"]["animation_elapsed_seconds"] = NO_FP_MOVE_OPEN_S - .001
    elif fault == "one_missing":
        record["missing"] = record["missing"][:1]
        after["sequence"] = record["missing"][0]["sequence"] + 1
        after["at"] = record["missing"][0]["at"] + .05
        after["hp_micro_from_at"] = record["missing"][0]["at"]
    elif fault == "third_missing":
        extra = deepcopy(record["missing"][-1])
        extra["sequence"] += 1
        extra["at"] += .05
        extra["slot"]["sample_ended"] += .05
        extra["hp_micro_from_at"] = record["missing"][-1]["at"]
        extra["hp_micro_through_at"] = extra["at"]
        record["missing"].append(extra)
        after["sequence"] += 1
        after["at"] += .05
        after["slot"]["sample_ended"] += .05
        after["hp_micro_from_at"] = extra["at"]
        after["hp_micro_through_at"] = after["at"]
    elif fault == "wrong_raw_pair":
        record["missing"][1]["slot"]["animation_clock_pair_error"] = "unverified: head=10020113, companion=10029109"
    elif fault == "wrong_endpoint":
        after["slot"]["animation_internal_id"] = 10020112
    elif fault == "wrong_public_shape":
        record["missing"][0]["slot"]["animation_b"] = 10029108
    elif fault == "span_too_large":
        after["at"] = record["before"]["at"] + .202
    else:
        for cancel in local["frame_descriptions"]["884040006"]["cancels"]:
            if cancel["kind"] == "Move":
                cancel["regular"]["start_seconds"] += .01
    assert not _review(local, 1, record, after)["accepted"]


class _Frames:
    def __init__(self, evidence):
        self.descriptions = evidence["frame_descriptions"]

    def describe(self, identity):
        return self.descriptions[str(identity)]


@pytest.mark.parametrize("index,method", [(0, METHOD_BODY), (1, METHOD_NO_FP)])
def test_environment_optin_uses_proof_without_changing_record(evidence, index, method):
    backend = FullPVPBackend.__new__(FullPVPBackend)
    backend.frames = _Frames(evidence)
    backend._description_cache = {}
    backend.full_tactics = True
    backend.full_tactic_manager = SimpleNamespace(
        config={"public29108_clock_hiatus_scope": {"version": "test-bound"}})
    record, after = _case(evidence, index)
    snapshot = deepcopy((record, after))
    assert backend._clock_scope_resolution(record, after) == (method, None)
    proof = record.pop("additional_scope_proof")
    assert record.pop("additional_scope_evidence_sha256") == EVIDENCE_SHA256
    assert (record, after) == snapshot
    assert proof["phase_reconstructed"] is False
    assert proof["missing_row_decision_masks_reopened"] is False
