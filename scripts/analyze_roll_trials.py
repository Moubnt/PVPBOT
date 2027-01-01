"""Offline A-trial measurements; never starts a game, node, policy, or optimizer.

Animation events use the observed internal clock. A/B are diagnostics only;
their delayed updates cannot add another roll or attack. Unknown/gapped clocks
remain censored instead of becoming no-roll/no-attack successes.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as error:
                    raise ValueError(f"Incomplete/malformed JSONL: {path}:{line_number}; analyze a stable saved run") from error


def stats(values):
    values = [float(value) for value in values if finite(value)]
    return {"n": len(values), "min": min(values) if values else None,
            "mean": statistics.fmean(values) if values else None,
            "median": statistics.median(values) if values else None,
            "max": max(values) if values else None}


def distance(row):
    slots = row.get("slots", [])
    if len(slots) != 2 or not all(slot.get("valid") is True for slot in slots):
        return None
    coordinates = [slot.get(key) for slot in slots for key in ("position_x", "position_z")]
    return math.hypot(coordinates[0] - coordinates[2], coordinates[1] - coordinates[3]) if all(map(finite, coordinates)) else None


class AnimationEvents:
    def __init__(self, *, max_gap_s=.075, restart_drop_s=.025):
        self.previous = None
        self.max_gap_s = max_gap_s
        self.restart_drop_s = restart_drop_s

    def observe(self, slot, now):
        identifier, phase, duration, stamp = (slot.get(key) for key in
            ("animation_internal_id", "animation_elapsed_seconds", "animation_duration_seconds", "sample_ended"))
        valid = (slot.get("valid") is True and slot.get("animation_clock_observed") is True
                 and slot.get("animation_clock_status") in (None, "observed")
                 and isinstance(slot.get("local_id"), int) and not isinstance(slot.get("local_id"), bool)
                 and 0 < slot["local_id"] < 2**64 - 1
                 and isinstance(identifier, int) and not isinstance(identifier, bool) and identifier >= 0
                 and finite(phase) and finite(duration) and 0 <= phase < duration
                 and finite(stamp) and 0 <= now - stamp <= .1)
        previous = self.previous
        if not valid:
            self.previous = None
            return {"known": False, "onset": False, "censored": True}
        current = dict(id=identifier, phase=phase, at=now, identity=slot.get("local_id"))
        continuous = (previous is not None and 0 < now - previous["at"] <= self.max_gap_s
                      and previous["identity"] == current["identity"])
        restarted = bool(continuous and identifier == previous["id"] and phase + self.restart_drop_s < previous["phase"])
        entered = bool(continuous and identifier != previous["id"])
        self.previous = current
        return {"known": True, "id": identifier, "phase": phase, "onset": entered or restarted,
                "kind": "same_id_restart" if restarted else "animation_entry" if entered else None,
                "censored": not continuous, "public_clock_match": identifier in (slot.get("animation_a"), slot.get("animation_b")),
                "identity_changed": previous is not None and previous["identity"] != current["identity"],
                "at": now, "slot_sampled_at": stamp}


def analyze_window(rows, frames, *, roll_ids=(27110,), max_gap_s=.075):
    detectors = [AnimationEvents(max_gap_s=max_gap_s), AnimationEvents(max_gap_s=max_gap_s)]
    cache, roll_events, attack_events, distances = {}, [], [], defaultdict(list)
    raw_stamina, stamina_fraction = [], []
    invalid_clocks = [0, 0]
    censored_target = [0, 0]
    unknown_enemy_semantics = 0
    public_clock_mismatches = [0, 0]
    identity_changes = [0, 0]
    gaps = []
    previous_time = None
    for row in rows:
        now = row["read_ended"]
        if previous_time is not None and (now - previous_time > max_gap_s or now <= previous_time or row.get("external_gap")):
            gaps.append({"from_at": previous_time, "through_at": now})
        previous_time = now
        slots = row.get("slots", [])
        if len(slots) != 2:
            raise ValueError("Every sample needs the local self and enemy slots")
        states = [detector.observe(slot, now) for detector, slot in zip(detectors, slots)]
        for index, state in enumerate(states):
            invalid_clocks[index] += not state["known"]
            public_clock_mismatches[index] += state["known"] and not state["public_clock_match"]
            identity_changes[index] += state.get("identity_changed", False)
        own, enemy = states
        separation = distance(row)
        if own["known"] and own["id"] in roll_ids:
            if own["onset"]:
                roll_events.append({**own, "sequence": row.get("sequence"), "distance": separation})
            elif own["censored"]:
                censored_target[0] += 1
        stage = "unknown"
        if enemy["known"]:
            identifier = enemy["id"]
            if identifier not in cache:
                cache[identifier] = frames.describe(identifier, 0.)
            description = cache[identifier]
            windows = description.get("attack_windows", []) + description.get("bullet_spawn_windows", [])
            attack_animation = bool(windows or "Attack" in description.get("labels", []))
            if not description.get("animation_known"):
                unknown_enemy_semantics += 1
            elif attack_animation:
                if enemy["onset"]:
                    attack_events.append({**enemy, "sequence": row.get("sequence"), "distance": separation,
                                          "table_id": description.get("table_id")})
                elif enemy["censored"]:
                    censored_target[1] += 1
                phase = enemy["phase"]
                valid_windows = [window for window in windows if finite(window.get("start_seconds")) and finite(window.get("end_seconds"))]
                if valid_windows:
                    if any(window["start_seconds"] <= phase < window["end_seconds"] for window in valid_windows):
                        stage = "active_or_projectile_spawn"
                    elif phase < min(window["start_seconds"] for window in valid_windows):
                        stage = "startup"
                    elif phase >= max(window["end_seconds"] for window in valid_windows):
                        stage = "recovery"
                    else:
                        stage = "between_attack_segments"
            else:
                stage = "no_current_attack_animation"
        if separation is not None:
            distances[stage].append(separation)
        raw, maximum = slots[0].get("stamina_raw"), slots[0].get("max_stamina")
        if slots[0].get("valid") is True and finite(raw) and finite(maximum) and maximum > 0 and 0 <= raw <= maximum:
            raw_stamina.append(raw)
            stamina_fraction.append(raw / maximum)
    duration = rows[-1]["read_ended"] - rows[0]["read_ended"] if len(rows) > 1 else 0.
    rolls = [event["at"] for event in roll_events]
    attacks = [event["at"] for event in attack_events]
    observable = bool(rows and not gaps and not any(invalid_clocks) and not any(censored_target)
                      and not any(identity_changes) and not unknown_enemy_semantics)
    return {"sample_count": len(rows), "sample_start": rows[0]["read_ended"] if rows else None,
            "sample_end": rows[-1]["read_ended"] if rows else None, "sample_seconds": duration,
            "roll_onsets": roll_events, "actual_roll_count": len(roll_events),
            "enemy_attack_onsets": attack_events, "enemy_attack_count": len(attack_events),
            "enemy_blank_observation": "no_new_attack_observed" if observable and not attacks else "attack_observed" if attacks else "unknown",
            "actual_roll_rate_per_second": len(rolls) / duration if duration else None,
            "actual_roll_intervals_seconds": [b - a for a, b in zip(rolls, rolls[1:])],
            "enemy_attack_intervals_seconds": [b - a for a, b in zip(attacks, attacks[1:])],
            "roll_minus_nearest_attack_onset_seconds": [time - min(attacks, key=lambda attack: abs(attack-time)) for time in rolls] if attacks else [],
            "distance_initial": distance(rows[0]) if rows else None, "distance_final": distance(rows[-1]) if rows else None,
            "distance_by_enemy_phase": {key: stats(value) for key, value in distances.items()},
            "distance_missing_frames": len(rows) - sum(len(value) for value in distances.values()),
            "stamina_raw": {**stats(raw_stamina), "initial": raw_stamina[0] if raw_stamina else None,
                            "final": raw_stamina[-1] if raw_stamina else None},
            "stamina_fraction": stats(stamina_fraction), "stamina_missing_frames": len(rows) - len(raw_stamina),
            "stamina_source": "local self stamina_raw; legacy corrected stamina is not used",
            "invalid_clock_frames": invalid_clocks, "censored_roll_or_attack_entries": censored_target,
            "public_clock_mismatch_frames": public_clock_mismatches, "unknown_enemy_semantics_frames": unknown_enemy_semantics,
            "identity_changes": identity_changes,
            "gaps": gaps, "animation_observation_complete": observable,
            "threat_distance_caveat": "Attack/spawn phase and distance do not prove collision or a hittable target; persistent effects may remain."}


def ledger_summary():
    return {"transitions": 0, "trainable_transitions": 0, "untrainable_transitions": 0, "roll_requests": 0,
            "roll_request_times": [], "damage_taken": 0., "damage_dealt": 0., "damage_sources": Counter(),
            "first_before_at": None, "last_after_at": None, "duplicate_transition_ids": 0, "_seen": set()}


def load_trials(run):
    modes, started, context = {}, {}, {"mode": "unknown", "policy_kind": "unknown", "execution_block": None}
    block = 0
    for event in jsonl(run / "events.jsonl"):
        if event.get("event") == "execution_mode":
            block += 1
            context = {key: event.get(key) for key in ("mode", "policy_kind", "policy_version", "evaluation_seed", "deterministic", "batch")}
            context["execution_block"] = block
        elif event.get("event") == "episode_started":
            identifier = event["episode_id"]
            modes[identifier] = dict(context)
            started[identifier] = event
    episodes = list(jsonl(run / "episodes.jsonl"))
    if len({episode["episode_id"] for episode in episodes}) != len(episodes):
        raise ValueError("Duplicate completed episode ID")
    ledgers = defaultdict(ledger_summary)
    for transition in jsonl(run / "transitions.jsonl"):
        if transition.get("event") != "transition":
            continue
        identifier = transition["before"]["episode_id"]
        ledger = ledgers[identifier]
        key = transition["transition_id"]
        if key in ledger["_seen"]:
            ledger["duplicate_transition_ids"] += 1
            continue
        ledger["_seen"].add(key)
        ledger["transitions"] += 1
        trusted = transition.get("trainable") is True
        ledger["trainable_transitions" if trusted else "untrainable_transitions"] += 1
        if ledger["first_before_at"] is None:
            ledger["first_before_at"] = transition["before"]["sampled_at"]
        ledger["last_after_at"] = transition["after"]["sampled_at"]
        action = transition["action"]
        if isinstance(action.get("sampled_action"), (list, tuple)) and action["sampled_action"][2] == 1:
            ledger["roll_requests"] += 1
            ledger["roll_request_times"].append(action["sampled_at"])
        if trusted:
            for event in transition.get("hp_events", []):
                if event.get("kind") == "damage" and event.get("scope") == "combat":
                    ledger["damage_taken" if event["actor"] == "self" else "damage_dealt"] += event["amount"]
                    ledger["damage_sources"][event.get("source", "unspecified")] += event["amount"]
    trials = []
    for episode in sorted(episodes, key=lambda item: item["started_at"]):
        identifier = episode["episode_id"]
        ledger = ledgers[identifier]
        if not finite(episode.get("ended_at")) or episode["ended_at"] <= episode["started_at"]:
            raise ValueError(f"Invalid completed trial time range: {identifier}")
        ledger = {key: value for key, value in ledger.items() if key != "_seen"}
        trials.append({"episode": episode, "execution": modes.get(identifier, dict(mode="unknown", policy_kind="unknown", execution_block=None)),
                       "ledger": ledger})
    closed = {episode["episode_id"] for episode in episodes}
    incomplete = [{"episode_id": identifier, "execution": modes[identifier], "started_at": event["started_at"],
                   "recorded_transitions": ledgers[identifier]["transitions"],
                   "untrainable_transitions": ledgers[identifier]["untrainable_transitions"]}
                  for identifier, event in started.items() if identifier not in closed]
    return trials, incomplete


def finalize_trial(trial, rows, frames, roll_ids):
    episode, ledger = trial["episode"], trial["ledger"]
    observed = analyze_window(rows, frames, roll_ids=roll_ids)
    trial["observed"] = observed
    duration = episode["ended_at"] - episode["started_at"]
    same_time = lambda left, right: finite(left) and finite(right) and abs(left-right) <= 1e-6
    complete = (ledger["transitions"] == episode.get("steps") and ledger["transitions"] > 0
                and not ledger["untrainable_transitions"] and not ledger["duplicate_transition_ids"]
                and same_time(ledger["first_before_at"], episode["started_at"])
                and same_time(ledger["last_after_at"], episode["ended_at"]))
    coverage = (same_time(observed["sample_start"], episode["started_at"])
                and same_time(observed["sample_end"], episode["ended_at"])
                and observed["sample_count"] == episode.get("steps", -1) + 1)
    requests_agree = ledger["roll_requests"] == episode.get("roll_requests")
    damage_agrees = abs(ledger["damage_taken"] - episode.get("damage_taken", float("inf"))) < 1e-6
    trial.update(combat_seconds=duration, damage_complete=complete, raw_sample_coverage_complete=coverage,
                 comparable=bool(complete and coverage and observed["animation_observation_complete"]
                                 and not observed["distance_missing_frames"] and requests_agree and damage_agrees
                                 and trial["execution"].get("mode") == "evaluation"),
                 no_damage_observed=ledger["damage_taken"] == 0 if complete else None,
                 roll_request_rate_per_second=ledger["roll_requests"] / duration,
                 request_count_matches_episode=requests_agree,
                 damage_matches_episode=damage_agrees,
                 roll_request_basis="saved sampled tactic in trajectory; request is not proof of execution")


def group_trials(trials):
    buckets = defaultdict(list)
    for trial in trials:
        execution, episode = trial["execution"], trial["episode"]
        key = (episode.get("stage"), execution.get("mode"), execution.get("policy_kind"),
               execution.get("execution_block"), episode.get("policy_version"))
        buckets[key].append(trial)
    groups = []
    for key, rows in buckets.items():
        valid = [row for row in rows if row["comparable"]]
        attack = [row for row in valid if row["observed"]["enemy_attack_count"] > 0]
        duration = sum(row["combat_seconds"] for row in valid)
        actual = sum(row["observed"]["actual_roll_count"] for row in valid)
        requested = sum(row["ledger"]["roll_requests"] for row in valid)
        groups.append({"stage": key[0], "mode": key[1], "policy_kind": key[2], "execution_block": key[3], "policy_version": key[4],
                       "execution": rows[0]["execution"], "trial_count": len(rows), "comparable_trials": len(valid),
                       "excluded_trials": len(rows)-len(valid), "attack_trials": len(attack), "observed_blank_trials": len(valid)-len(attack),
                       "zero_damage_attack_trials": sum(row["no_damage_observed"] for row in attack),
                       "damage_taken_per_trial": stats([row["ledger"]["damage_taken"] for row in valid]),
                       "damage_taken_per_attack_trial": stats([row["ledger"]["damage_taken"] for row in attack]),
                       "actual_rolls": actual, "roll_requests": requested,
                       "actual_roll_rate_per_second": actual/duration if duration else None,
                       "request_rate_per_second": requested/duration if duration else None,
                       "distance_initial_per_trial": stats([row["observed"]["distance_initial"] for row in valid]),
                       "active_phase_mean_distance_per_trial": stats([row["observed"]["distance_by_enemy_phase"].get("active_or_projectile_spawn", {}).get("mean") for row in attack]),
                       "minimum_stamina_fraction_per_trial": stats([row["observed"]["stamina_fraction"]["min"] for row in valid]),
                       "roll_intervals_seconds": stats([gap for row in valid for gap in row["observed"]["actual_roll_intervals_seconds"]]),
                       "roll_minus_nearest_attack_seconds": stats([gap for row in valid for gap in row["observed"]["roll_minus_nearest_attack_onset_seconds"]]),
                       "statistical_unit": "trial; animation/frame distributions are descriptive, not independent success samples"})
    return groups


def analyze_run(run, frames, *, roll_ids=(27110,)):
    trials, incomplete = load_trials(run)
    for left, right in zip(trials, trials[1:]):
        if left["episode"]["ended_at"] >= right["episode"]["started_at"]:
            raise ValueError("Overlapping trial windows")
    index, window = 0, []
    for row in jsonl(run / "learner/samples.jsonl"):
        now = row["read_ended"]
        while index < len(trials) and now > trials[index]["episode"]["ended_at"] + 1e-6:
            finalize_trial(trials[index], window, frames, roll_ids)
            index += 1
            window = []
        if index < len(trials) and now >= trials[index]["episode"]["started_at"] - 1e-6:
            window.append(row)
    while index < len(trials):
        finalize_trial(trials[index], window, frames, roll_ids)
        index += 1
        window = []
    return {"kind": "A_trial_development_measurements", "trials": trials, "groups": group_trials(trials),
            "incomplete_episodes": incomplete,
            "comparability": {"grouping": "stage + execution_mode + policy_kind + execution_block + policy_version",
                "rhythm_frequency_match": "not_assumed; compare actual animation rates, request rates, attack/blank mix, spacing and stamina",
                "request_frequency_alone_proves_match": False, "animation_reaction_learned": "not_concluded",
                "zero_damage_caveat": "Blank trials and distance whiffs can produce zero damage without animation-conditioned rolling."}}


def chinese_report(result):
    if result["kind"] == "animation_detection_diagnostic":
        observed = result["observed"]
        return (f"仅动作识别诊断：观察到 {observed['actual_roll_count']} 次实际翻滚新起/同 ID 重启，"
                f"敌方攻击新起 {observed['enemy_attack_count']} 次。\n"
                "没有训练或看滚评估结果，不能据此判断学会闪避。\n")
    lines = ["A 看滚离线测量；统计单位为试次。"]
    for group in result["groups"]:
        lines.append(f"{group['mode']}/{group['policy_kind']}，版本 {group['policy_version']}，块 {group['execution_block']}："
                     f"可比 {group['comparable_trials']}/{group['trial_count']} 局，出手 {group['attack_trials']} 局，"
                     f"观察空白 {group['observed_blank_trials']} 局，实际滚 {group['actual_rolls']} / 请求 {group['roll_requests']}，"
                     f"每局平均承伤 {group['damage_taken_per_trial']['mean']}。")
    lines.append(f"未结束试次 {len(result['incomplete_episodes'])}；不计入可比成功率。")
    lines.append("仅请求频率相近不能证明节奏匹配；需比较实际滚频率、攻击/空白比例、威胁阶段距离和精力。")
    lines.append("零承伤可能来自空白或距离挥空；本报告不自动宣称模型看懂动画。")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--samples-only", type=Path, help="Explicit animation-only diagnostic, not invented trial/evaluation data")
    parser.add_argument("--roll-id", type=int, action="append", help="Verified roll animation ID; default 27110")
    args = parser.parse_args(argv)
    from pvpbot2.frame_data import FrameData
    frames = FrameData.load()
    run = args.run.resolve()
    roll_ids = tuple(args.roll_id or [27110])
    if args.samples_only:
        sample_path = args.samples_only.resolve()
        result = {"kind": "animation_detection_diagnostic", "samples_path": str(sample_path),
                  "observed": analyze_window(list(jsonl(sample_path)), frames, roll_ids=roll_ids)}
    else:
        result = analyze_run(run, frames, roll_ids=roll_ids)
    result.update(run=str(run), generated_utc=datetime.now(timezone.utc).isoformat(), roll_ids=roll_ids,
                  analysis_schema="pvpbot2_roll_trial_analysis_v1",
                  analyzer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  frame_version=frames.version, frame_catalog_sha256=frames.manifest["catalog"]["sha256"],
                  reads_current_game=False, learning_claim=False)
    output = (args.output or run / "roll_analysis" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")).resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    (output / "报告.md").write_text(chinese_report(result), encoding="utf-8")
    print(json.dumps({"output": str(output), "kind": result["kind"], "learning_claim": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
