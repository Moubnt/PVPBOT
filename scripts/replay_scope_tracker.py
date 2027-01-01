"""CPU/stdlib scope replay only. No production registry, HP edits or terminal proof.

scope_frames JSONL uses dataclasses in pvpbot2.scope_tracker. The restricted
predeath_transitions adapter accepts an existing native ledger, reads its first
episode once and stops BEFORE its first latched original-life death. Thus it
does not invent identities for post-death/refill animations. Tail replay needs
explicitly prepared scope_frames with actual original-life bindings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pvpbot2.scope_tracker import (InstanceScopeTracker, ScopeFrame,
                                 ScopeObservation, ScopeRegistry)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_evidence(registry, root):
    result = {}
    root = root.resolve()
    for name, item in registry.manifest()["evidence_files"].items():
        path = (root / item["path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("registry evidence must stay within the explicit root")
        actual = sha256(path)
        if actual != item["sha256"]:
            raise ValueError(f"registry evidence SHA mismatch: {name}")
        result[name] = dict(path=item["path"], sha256=actual)
    return result


def native_predeath_frame(raw, sequence):
    observations = []
    for actor in ("self", "enemy"):
        c = raw.get(f"{actor}_animation_clock") or {}
        observations.append(ScopeObservation(actor=actor,
            original_life_id=f"{raw['episode_id']}:baseline-original:{actor}",
            identity=raw[f"{actor}_identity"], observed_at=c.get("sampled_at", raw["sampled_at"]),
            internal_id=c.get("internal_id"), elapsed_s=c.get("elapsed_s"),
            duration_s=c.get("duration_s"), speed=c.get("speed"),
            clock_reliable=raw.get("valid") is True and c.get("observed") is True and c.get("status") == "observed",
            public_ids=(c.get("animation_a"), c.get("animation_b")),
            public_observed=c.get("animation_a_observed") is True and type(c.get("animation_b")) is int))
    return ScopeFrame(raw["sample_id"], sequence, raw["sampled_at"], tuple(observations),
                      external_gap=raw.get("external_gap") is True)


def replay(source, registry, output, *, root, configuration_id, format="scope_frames", max_frames=None):
    verified = verify_evidence(registry, root)
    tracker = InstanceScopeTracker(registry, configuration_id=configuration_id)
    output.mkdir(parents=True, exist_ok=False)
    prefix = hashlib.sha256()
    count, lines, last_sample, episode, stop = 0, 0, None, None, "source_end"
    with source.open("rb") as stream, (output / "events.jsonl").open("w", encoding="utf-8") as events:
        for encoded in stream:
            prefix.update(encoded)
            lines += 1
            row = json.loads(encoded)
            if format == "scope_frames":
                raw = dict(row)
                raw["observations"] = tuple(ScopeObservation(**o) for o in raw["observations"])
                frame = ScopeFrame(**raw)
            elif row.get("event") == "episode_baseline":
                if episode is not None:
                    stop = "first_episode_end"
                    break
                episode = row["frame"]["episode_id"]
                frame = native_predeath_frame(row["frame"], count)
            elif row.get("event") == "transition" and episode is not None:
                if row["before"]["episode_id"] != episode or row["before"]["sample_id"] != last_sample:
                    raise ValueError("native replay is not a continuous first-episode chain")
                if any(row.get("dead_latched", [])) or any(row.get("newly_dead", [])):
                    stop = "before_first_original_life_death_no_tail_binding_inferred"
                    break
                frame = native_predeath_frame(row["after"], count)
            else:
                continue
            for event in tracker.observe(frame):
                events.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
            count += 1
            last_sample = frame.sample_id
            if max_frames is not None and count >= max_frames:
                stop = "explicit_frame_limit"
                break
    state = tracker.snapshot()
    (output / "state.json").write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    report = dict(source=str(source.resolve()), source_lines_read=lines, consumed_prefix_sha256=prefix.hexdigest(),
        source_fully_consumed=stop == "source_end", frames=count, stop=stop, format=format,
        registry_sha256=registry.sha256, registry=registry.manifest(), verified_evidence=verified,
        counts={status: sum(r["status"] == status for r in state["records"])
                for status in ("pending", "resolved", "covered_nonemitting")},
        no_production_registry_changes=True, no_devices_or_gpu=True, terminal_proof=False,
        hp_rewards_and_native_ledger="not_modified_or_recomputed",
        limitation="Empty/pending scope is diagnostic only; no clock-bridge, input-stop, HP-tail or receipt proof.",
        code_sha256={str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p) for p in
                     (ROOT / "pvpbot2/scope_tracker.py", Path(__file__).resolve())})
    (output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--registry", type=Path, required=True)
    p.add_argument("--configuration-id", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--format", choices=("scope_frames", "predeath_transitions"), default="scope_frames")
    p.add_argument("--max-frames", type=int)
    args = p.parse_args()
    if args.max_frames is not None and args.max_frames < 1:
        p.error("max-frames must be positive")
    registry = ScopeRegistry(json.loads(args.registry.read_text(encoding="utf-8-sig")))
    result = replay(args.source, registry, args.output, root=args.root,
                    configuration_id=args.configuration_id, format=args.format, max_frames=args.max_frames)
    print(json.dumps({k: result[k] for k in ("frames", "stop", "counts", "terminal_proof")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
