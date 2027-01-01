"""Replay saved candidate evidence only; imports no live game/node runtime."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pvpbot2.live_candidates import (LIGHT_EVIDENCE, LIGHT_EVIDENCE_SHA256,
                                     VERSION, resolve_candidates)
from pvpbot2.observation_runtime import ControlObservation


def main():
    evidence_bytes = (ROOT / LIGHT_EVIDENCE).read_bytes()
    if hashlib.sha256(evidence_bytes).hexdigest() != LIGHT_EVIDENCE_SHA256:
        raise ValueError("evidence changed; update the explicit mapping version after review")
    evidence = json.loads(evidence_bytes)
    records = []
    sources = []
    for run in evidence["runs"]:
        meta = next(item for item in run["sources"] if item["path"].endswith("samples.jsonl"))
        path = ROOT / "runs" / run["run"] / "learner/samples.jsonl"
        prefix = path.read_bytes()[:meta["complete_prefix_bytes"]]
        digest = hashlib.sha256(prefix).hexdigest()
        if digest != meta["complete_prefix_sha256"]:
            raise ValueError(f"saved evidence prefix changed: {path}")
        sources.append(dict(path=str(path), complete_prefix_bytes=len(prefix), sha256=digest))
        rows = {row["sequence"]: row for row in map(json.loads, prefix.splitlines())}
        for item in run["records"]:
            row = rows[item["input_before_request"]["sample_sequence"]]
            state = row["input"]
            control = ControlObservation(held_keys=frozenset(state["held"]), held_keys_observed=True,
                pending=frozenset(state["pending"]), pending_observed=True,
                control_available=state["enabled"] is True)
            result = resolve_candidates(row["slots"][0], now=item["request"]["monotonic"],
                control=control, configuration_matches_evidence=True, roll_execution="forward_pulse")
            binding = result.bindings["light"]
            records.append(dict(run=run["run"], request_id=item["request"]["request"]["request_id"],
                sample_sequence=row["sequence"], source_id=row["slots"][0]["animation_internal_id"],
                phase_s=row["slots"][0]["animation_elapsed_seconds"], target_id=binding.animation_id,
                realized_id=item["realized_internal_id"], mapping_valid=binding.verified,
                matched=binding.verified and binding.animation_id == item["realized_internal_id"],
                diagnostics=result.diagnostics["candidates"]["light"]))
    report = dict(created_wall=time.time(), resolver_version=VERSION, evidence=LIGHT_EVIDENCE,
        evidence_sha256=LIGHT_EVIDENCE_SHA256, sources=sources,
        module_sha256=hashlib.sha256((ROOT / "pvpbot2/live_candidates.py").read_bytes()).hexdigest(),
        requests=len(records), resolved=sum(row["mapping_valid"] for row in records),
        matched=sum(row["matched"] for row in records), records=records,
        live_input=False, node_contact=False, inference_scope="implementation replay of its own mapping evidence; not held-out generalization")
    output = ROOT / "runs/live_candidates_audit/replay.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "requests": report["requests"], "resolved": report["resolved"],
                      "matched": report["matched"]}))
    if not report["requests"] == report["resolved"] == report["matched"] == 23:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
