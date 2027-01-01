"""Summarize existing P0 Light/Roll files; this script never opens the game."""
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pvpbot2.trajectory import CombatFrame, hp_events


def load(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    output = ROOT / "runs/trajectory_audit"
    output.mkdir(parents=True, exist_ok=True)
    reports = {}
    for run in ("light_001", "roll_001"):
        directory = ROOT / "runs/p0" / run / "local"
        samples = load(directory / "samples.jsonl")
        inputs = load(directory / "input_events.jsonl")
        request = next(event for event in inputs if event.get("event") == "action_sampled")
        request_at = request["monotonic"]
        edges, changes = [], []
        previous = None
        previous_state = None
        for sample in samples:
            frame = CombatFrame.from_sample(sample, episode_id=run, mode="combat")
            if previous is not None:
                events = hp_events(previous, frame, scope="combat")
                edges.append({"from_sample_id": previous.sample_id, "to_sample_id": frame.sample_id,
                              "start_after_request_s": previous.sampled_at - request_at,
                              "end_after_request_s": frame.sampled_at - request_at,
                              "elapsed_s": frame.sampled_at - previous.sampled_at,
                              "hp_events": [asdict(event) for event in events]})
            own, enemy = sample["slots"]
            state = {"animation_internal_id": own["animation_internal_id"], "animation_a": own["animation_a"],
                     "animation_b": own["animation_b"], "self_hp": own["hp"], "enemy_hp": enemy["hp"],
                     "stamina_raw": own["stamina_raw"], "stamina_max": own["max_stamina"],
                     "bit1_observed": own["action_modifier_flags_observed"], "bit1": own["dodging_action_flag"]}
            if state != previous_state:
                changes.append({"sample_id": frame.sample_id, "observed_after_request_s": frame.sampled_at - request_at,
                                "animation_elapsed_seconds": own["animation_elapsed_seconds"], **state})
            previous, previous_state = frame, state
        damage_edges = [edge for edge in edges if edge["hp_events"]]
        active = [i for i, sample in enumerate(samples) if sample["slots"][0]["action_modifier_flags_observed"]
                  and sample["slots"][0]["dodging_action_flag"]]
        bit1 = None
        if active:
            first, last = active[0], active[-1]
            stamp = lambda index: samples[index]["slots"][0]["sample_ended"]
            bit1 = {"first_true_after_request_s": stamp(first) - request_at,
                    "last_true_after_request_s": stamp(last) - request_at,
                    "first_false_after_request_s": stamp(last + 1) - request_at if last + 1 < len(samples) else None,
                    "duration_lower_s": max(0, stamp(last) - stamp(first)),
                    "duration_upper_s": stamp(last + 1) - stamp(first - 1) if first > 0 and last + 1 < len(samples) else None}
        summary = {"source_directory": str(directory), "samples": len(samples), "request": request,
                   "timing_reference": "action_sampled.monotonic on this local machine; HP detection bounded by adjacent sample endpoints",
                   "total_observed_damage_dealt": sum(event["amount"] for edge in edges for event in edge["hp_events"]
                                                       if event["actor"] == "enemy" and event["kind"] == "damage"),
                   "total_observed_damage_taken": sum(event["amount"] for edge in edges for event in edge["hp_events"]
                                                       if event["actor"] == "self" and event["kind"] == "damage"),
                   "damage_edges": damage_edges, "state_changes": changes, "bit1": bit1,
                   "stamina_raw_min": min(sample["slots"][0]["stamina_raw"] for sample in samples),
                   "stamina_raw_max": max(sample["slots"][0]["stamina_raw"] for sample in samples),
                   "action_events": [event for event in inputs if event.get("event") in
                                     ("action_sampled", "key_event", "action_dispatched", "pulse_timing")],
                   "ppo_training_eligible": False,
                   "reason_not_ppo_data": "Mechanical probes have no saved PPO sampling probabilities/masks; do not invent them."}
        reports[run] = summary
        (output / f"{run}_timeline.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        with (output / f"{run}_hp_edges.jsonl").open("w", encoding="utf-8") as stream:
            for edge in edges:
                stream.write(json.dumps(edge, ensure_ascii=False) + "\n")
    small = {run: {key: value[key] for key in ("samples", "total_observed_damage_dealt", "total_observed_damage_taken", "damage_edges", "bit1", "stamina_raw_min", "stamina_raw_max")}
             for run, value in reports.items()}
    print(json.dumps(small, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
