"""Summarize saved resource scans and already recorded Light/Roll probes."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/stamina_audit"
SOURCE = "https://raw.githubusercontent.com/vswarte/fromsoftware-rs/16d266146bcc7e896ac0d9a2c020e0d4c07baf52/crates/eldenring/src/cs/chr_ins/module/data.rs"


def load(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    result = {"created_utc": datetime.now(timezone.utc).isoformat(), "probes": {}}
    for run in ("light_001", "roll_001"):
        path = ROOT / "runs/p0" / run / "local/samples.jsonl"
        rows = load(path)
        first = rows[0]["monotonic"]
        sequence = [(row["monotonic"] - first, row["slots"][0]["stamina_raw"],
                     row["slots"][0]["animation_internal_id"]) for row in rows]
        changes = [{"time_s": t, "raw": raw, "animation": animation} for i, (t, raw, animation) in enumerate(sequence)
                   if i == 0 or raw != sequence[i - 1][1]]
        result["probes"][run] = {"source": str(path), "samples": len(rows), "duration_s": rows[-1]["monotonic"] - first,
            "stamina_raw_min": min(v[1] for v in sequence), "stamina_raw_max": max(v[1] for v in sequence),
            "raw_changes": changes, "animations": sorted({v[2] for v in sequence if v[2] is not None}),
            "opponent_hp_first": rows[0]["slots"][1]["hp"], "opponent_hp_last": rows[-1]["slots"][1]["hp"]}
    path = OUT / "resource_scan_001/samples.jsonl"
    rows = load(path)
    scan = {"samples": len(rows), "first_monotonic": rows[0]["monotonic"], "last_monotonic": rows[-1]["monotonic"],
            "duration_s": rows[-1]["monotonic"] - rows[0]["monotonic"],
            "stop": "shortened_by_parent_instruction_after_roll_evidence; read-only process stopped; flushed rows retained", "slots": {}}
    for slot in (0, 1):
        matching = [row["slots"][slot] for row in rows if "resource_values" in row["slots"][slot]]
        fields = {}
        for offset in range(0x138, 0x174, 4):
            key = hex(offset)
            ints = [row["resource_values"][key]["i32"] for row in matching]
            floats = [row["resource_values"][key]["f32"] for row in matching if row["resource_values"][key]["f32"] is not None]
            fields[key] = {"i32_min": min(ints), "i32_max": max(ints), "i32_unique": len(set(ints)),
                           "f32_min": min(floats), "f32_max": max(floats),
                           "reader_stamina_equal_fraction": sum(row["resource_values"][key]["i32"] == row["snapshot"]["stamina_raw"] for row in matching) / len(matching)}
        scan["slots"][str(slot)] = {"fields": fields, "valid_samples": len(matching),
            "owner_always_matches": all(row["owner_matches"] for row in matching),
            "animations": sorted({row["snapshot"]["animation_internal_id"] for row in matching
                                  if row["snapshot"]["animation_internal_id"] is not None})}
    result["scan"] = scan
    source_path = OUT / "fromsoftware_rs_pinned_data.rs"
    if not source_path.exists():
        with urllib.request.urlopen(SOURCE, timeout=20) as response:
            source_path.write_bytes(response.read())
    result["layout_source"] = {"url": SOURCE, "sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "kind": "community reverse-engineered structure; not official game/mod certification",
        "hp_offset": "0x138", "fp_offset": "0x148", "base_fp_offset": "0x150", "stamina_offset": "0x154",
        "max_stamina_offset": "0x158", "base_stamina_offset": "0x15c"}
    (OUT / "audit_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"probes": result["probes"], "scan_samples": scan["samples"], "scan_duration_s": scan["duration_s"],
                      "scan_0x154": {slot: data["fields"]["0x154"] for slot, data in scan["slots"].items()}}, indent=2))


if __name__ == "__main__":
    main()
