from copy import deepcopy
import json
from pathlib import Path

import pytest

from pvpbot2.frame_data import FrameData
from pvpbot2.light_chain_clock_scope import METHOD_BLEND, METHOD_RESIDUE, review_light_chain_clock_scope

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "runs/analysis/symmetric_combat_001/animation_combat_gpu001_scope_fix/evidence.json"
FRAMES = FrameData.load()

def describe(identity): return FRAMES.describe(identity, None)
def item(sequence, at, internal, a, b, phase, *, observed=True):
    return {"sequence": sequence, "at": at, "mode": "combat", "external_gap": False, "hp_micro_complete": True, "slot": {"valid": True, "local_id": 9, "sample_ended": at - .001, "animation_clock_observed": observed, "animation_internal_id": internal, "animation_a": a, "animation_b": b, "animation_elapsed_seconds": phase, "animation_speed": 1.0}}
def record(kind):
    if kind == "blend":
        before=item(1661,10.,27032010,27032010,27032010,.566664); missing=[item(1662+i,10.05+.05*i,None,27032010,27032020,None,observed=False) for i in range(3)]; after=item(1665,10.2,27032020,27032010,27032020,.183333)
    else:
        before=item(1700,10.,27032000,5002,27032000,.216666); missing=[item(1701,10.05,None,5002,27032000,None,observed=False),item(1702,10.10,None,27032000,27032000,None,observed=False),item(1703,10.15,None,27032000,27032000,None,observed=False)]; after=item(1704,10.2,27032000,27032000,27032000,.416665)
    return {"before": before, "missing": missing}, after

@pytest.mark.parametrize(("kind", "method"), [("blend", METHOD_BLEND), ("residue", METHOD_RESIDUE)])
def test_two_reviewed_three_row_shapes_preserve_unknown_phase(kind, method):
    hole, after = record(kind); original = deepcopy(hole)
    result = review_light_chain_clock_scope(hole, after, describe=describe)
    assert result["accepted"] and result["method"] == method
    assert not result["phase_reconstructed"] and not result["attack_completion_inferred"]
    assert hole == original

@pytest.mark.parametrize("fault", ("unknown", "gap", "hp", "identity", "speed", "long", "endpoint", "four_rows", "bullet"))
def test_rejects_extra_uncertainty_or_catalog_effect_tracks(fault):
    hole, after = record("blend")
    if fault == "unknown": after["slot"]["animation_internal_id"] = 999999
    elif fault == "gap": hole["missing"][1]["external_gap"] = True
    elif fault == "hp": hole["missing"][1]["hp_micro_complete"] = False
    elif fault == "identity": hole["missing"][1]["slot"]["local_id"] = 10
    elif fault == "speed": hole["missing"][1]["slot"]["animation_speed"] = .9
    elif fault == "long": after["at"] += .02; after["slot"]["sample_ended"] += .02
    elif fault == "endpoint": after["slot"]["animation_clock_observed"] = False
    elif fault == "four_rows": hole["missing"].append(deepcopy(hole["missing"][-1]))
    elif fault == "bullet":
        def unsafe(identity):
            value = describe(identity)
            return dict(value, bullet_spawn_windows=[{}]) if identity == 27032010 else value
        assert not review_light_chain_clock_scope(hole, after, describe=unsafe)["accepted"]; return
    assert not review_light_chain_clock_scope(hole, after, describe=describe)["accepted"]

def test_rejects_hurt_residue_when_catalog_reports_an_effect_track():
    hole, after = record("residue")
    def unsafe(identity):
        value = describe(identity)
        return dict(value, other_event_windows=[{}]) if identity == 5002 else value
    assert not review_light_chain_clock_scope(hole, after, describe=unsafe)["accepted"]

def test_same_instance_clause_requires_the_observed_short_hurt_residue_shape():
    hole, after = record("residue")
    hole["missing"][0]["slot"]["animation_a"] = 27032000
    assert not review_light_chain_clock_scope(hole, after, describe=describe)["accepted"]

def test_evidence_binds_two_exact_source_records_and_sha():
    evidence = json.loads(EVIDENCE.read_text(encoding="utf8"))
    assert evidence["source_sha256"] == "e571bc379d7e78577951a6ef790c712b9b2879f550303220f45b25a79a78c2a4"
    assert [x["key"] for x in evidence["records"]] == ["enemy:1662", "enemy:1701"]
