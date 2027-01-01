"""Offline frame-data integration checks against the downloaded 1.17 records."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pvpbot2.frame_data import FrameData


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/frame_data_20260916/verification.json")
    args = parser.parse_args()
    table = FrameData.load()
    checks = []

    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        checks.append(name)

    check("all_15078_animations_parse", len(table.catalog.entries) == 15078)
    check("all_entries_declare_1_17", all(row["version"] == "1.17" for row in table.raw_entries.values()))
    check("memory_id_bridge", table.table_id(27032000) == "a027_032000")
    light = table.describe(27032000, 0.45)
    check("light_current_window_is_preserved", len(light["attack_windows"]) == 1
          and light["attack_windows"][0]["active_now"]
          and light["attack_windows"][0]["time_to_start"] < 0)
    check("light_13_to_17_tae", [[w["start_tae"], w["end_tae"]] for w in light["attack_windows"]] == [[13, 17]])
    check("end_is_exclusive", not table.describe(27032000, 17 / 30)["attack_windows"])
    check("cancel_kinds_stay_separate", next(w for w in light["cancels"] if w["kind"] == "RightAttack")["regular"]["start_tae"] == 18
          and next(w for w in light["cancels"] if w["kind"] == "Dodge")["regular"]["start_tae"] == 22)
    multihit = table.describe("a020_034000", 0)
    check("all_three_attack_segments", len(multihit["attack_windows"]) == 3)
    first_end = min(w["end_seconds"] for w in multihit["attack_windows"])
    raw_remaining = [w for w in multihit["attack_windows"] if w["end_seconds"] > first_end]
    check("later_segments_survive_first_end", len(table.describe("a020_034000", first_end)["attack_windows"]) == len(raw_remaining) > 0)
    roll = table.describe("a000_027110", 0)
    check("conditional_iframes_not_mandatory", [(w["start_tae"], w["end_tae"], w["optional"]) for w in roll["iframes"]]
          == [(0, 13, False), (13, 16, True)])
    after_spawn = table.describe("a884_040301", 0.5)
    check("ended_spawn_retains_history", not after_spawn["bullet_spawn_windows"] and bool(after_spawn["bullet_spawn_history"])
          and not after_spawn["persistent_effect_state_known"])
    check("unknown_not_zero_threat", not table.describe(999999999, 0)["animation_known"]
          and not table.describe(999999999, 0)["attacks_known"])
    check("negative_memory_id_invalid", table.lookup(-27032000) is None)
    check("unknown_clock_not_zero", not table.describe(27032000, None)["phase_known"]
          and table.describe(27032000, None)["attack_windows"][0]["time_to_start"] is None)
    check("nonfinite_clock_invalid", not table.describe(27032000, float("nan"))["phase_known"])
    check("weapon_record_available", any(row["id"] == 5010000 for row in table.find_weapons("Cleanrot")))
    summary = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "passed": True,
               "checks": checks, "catalog_sha256": table.manifest["catalog"]["sha256"],
               "animation_count": len(table.catalog.entries),
               "source_bytes": sum(row["bytes"] for row in table.manifest["sources"]),
               "game_mod_match": table.manifest["game_mod_match"],
               "tested_in_game": False,
               "light_example": light, "multihit_example": multihit, "roll_example": roll}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": True, "check_count": len(checks), "report": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
