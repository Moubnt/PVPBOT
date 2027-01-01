"""Offline completed-run analysis and seeded review clips; never imports game IO.

Example: python scripts/analyze_live_run.py runs/live/RUN runs/p0/light_001
Only completed/stopped logs are accepted. Raw observations are never counted as
PPO training samples. This script never loads a policy or contacts either node.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics


ROOT = Path(__file__).resolve().parents[1]
FINAL_STATUSES = {"stopped_after_bounded_run", "failed_or_interrupted", "validated_without_device_start"}
CATEGORY_LABELS = {"attack_damage_observed": "攻击后观测伤害",
    "attack_no_damage_observed": "观测到攻击但未造成伤害",
    "defense_damage_observed": "防守承伤",
    "defense_no_damage_attack_observed": "敌方出手且未承伤（未证明看滚）",
    "blank_trial_not_success": "确认空白（不计成功）",
    "no_attack_observed_not_success": "未观测攻击（不计成功）"}


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def distribution(values, scale=1):
    values = sorted(float(v) * scale for v in values if finite(v))
    if not values:
        return {"count": 0, "p50": None, "p95": None, "p99": None, "max": None, "mean": None}
    def quantile(q):
        index = (len(values) - 1) * q
        lower = int(index)
        return values[lower] + (values[min(lower + 1, len(values) - 1)] - values[lower]) * (index - lower)
    return {"count": len(values), "p50": quantile(.5), "p95": quantile(.95),
            "p99": quantile(.99), "max": values[-1], "mean": statistics.fmean(values)}


def read_json(path, warnings):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        warnings.append(f"{path}: {type(exc).__name__}: {exc}")
        return None


def read_jsonl(path, warnings):
    if not path.exists():
        return
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError("JSONL row is not an object")
                yield value
            except ValueError as exc:
                warnings.append(f"{path}:{number}: ignored malformed row: {exc}")


def timestamp(row):
    return next((row.get(key) for key in ("read_ended", "sampled_at", "monotonic", "at")
                 if finite(row.get(key))), None)


def current_animation(slot):
    internal = slot.get("animation_internal_id")
    if slot.get("animation_clock_observed") is True and internal in (slot.get("animation_a"), slot.get("animation_b")):
        return internal, slot.get("animation_elapsed_seconds")
    return slot.get("animation_a"), None


def compact_samples(path, warnings):
    """Read once; retain only offline timing/HP/animation evidence, not big raw rows."""
    rows, intervals, durations, slot_ages = [], [], [], []
    previous = None
    gaps = Counter()
    for row in read_jsonl(path, warnings):
        at = timestamp(row)
        if at is None:
            gaps["rows_without_timestamp"] += 1
            continue
        slots = row.get("slots", [])
        gap = row.get("external_gap") is True
        if gap:
            gaps["external_gap_rows"] += 1
        if len(slots) != 2 or not all(s.get("valid") is True for s in slots):
            gaps["invalid_pair_rows"] += 1
        if finite(row.get("missed_slots")):
            gaps["reported_missed_slots"] += row["missed_slots"]
        if previous is not None:
            difference = at - previous["at"]
            if difference <= 0:
                gaps["nonincreasing_timestamp_rows"] += 1
            interval = row.get("interval_s", difference)
            if finite(interval) and interval >= 0:
                intervals.append(interval)
                if interval > .075:
                    gaps["interval_over_75ms"] += 1
                    gap = True
            if isinstance(row.get("sequence"), int) and isinstance(previous.get("sequence"), int):
                if row["sequence"] != previous["sequence"] + 1:
                    gaps["nonconsecutive_sequence_rows"] += 1
                    gap = True
        started = row.get("monotonic", row.get("read_started"))
        if finite(started) and at >= started:
            durations.append(at - started)
        for slot in slots:
            end = slot.get("sample_ended", slot.get("read_ended"))
            if finite(end) and 0 <= at - end:
                slot_ages.append(at - end)
        compact = {"at": at, "sequence": row.get("sequence"), "gap": gap,
                   "valid": len(slots) == 2 and all(s.get("valid") is True for s in slots),
                   "hp": [s.get("hp") for s in slots],
                   "animations": [current_animation(s) for s in slots]}
        rows.append(compact)
        previous = compact
    stats = {"source": str(path), "raw_rows": len(rows), "interval_ms": distribution(intervals, 1000),
             "read_duration_ms": distribution(durations, 1000), "slot_age_at_pair_completion_ms": distribution(slot_ages, 1000),
             "gaps": dict(gaps), "clock_scope": "this file's node only; do not subtract clocks across nodes"}
    return rows, stats


def animation_evidence(rows, slot_index, identifiers):
    starts = []
    active = False
    previous_elapsed = None
    observed_rows = 0
    active_at_first = False
    for row in rows:
        if len(row["animations"]) <= slot_index or not row["valid"]:
            active, previous_elapsed = False, None
            continue
        identifier, elapsed = row["animations"][slot_index]
        matched = identifier in identifiers
        if matched:
            observed_rows += 1
            restart = (active and finite(elapsed) and finite(previous_elapsed) and elapsed < previous_elapsed - .02)
            if not active or restart:
                starts.append({"at": row["at"], "sequence": row["sequence"], "animation_id": identifier,
                               "basis": "same_id_phase_restart" if restart else "observed_entry"})
                if row is rows[0]:
                    active_at_first = True
        active = matched
        previous_elapsed = elapsed if matched else None
    return {"observed_entries": len(starts) if rows else None, "observed_rows": observed_rows,
            "observation_timeline_available": bool(rows),
            "continuous_valid_coverage": bool(rows) and all(row["valid"] and not row["gap"] for row in rows),
            "already_active_at_first_row": active_at_first, "entries": starts,
            "animation_ids_checked": sorted(identifiers),
            "interpretation": "observed animation entries, not guaranteed one-to-one request confirmations"}


def collect_evaluations(run, summary, warnings):
    blocks = list((summary or {}).get("evaluations", []))
    seen = {(block.get("label"), block.get("policy_version")) for block in blocks}
    for path in sorted((run / "evaluations").glob("*.json")):
        block = read_json(path, warnings)
        if isinstance(block, dict) and (block.get("label"), block.get("policy_version")) not in seen:
            blocks.append(block)
            seen.add((block.get("label"), block.get("policy_version")))
    return blocks


def trial_category(trial):
    dealt, taken = trial.get("damage_dealt"), trial.get("damage_taken")
    stage = trial.get("stage")
    if stage == "A_roll":
        if finite(taken) and taken > 0:
            return "defense_damage_observed"
        if trial.get("blank_status") == "confirmed_blank":
            return "blank_trial_not_success"
        if finite(taken) and taken == 0 and (trial["enemy_attack_animation"]["observed_entries"] or 0) > 0:
            return "defense_no_damage_attack_observed"
        return "no_attack_observed_not_success"
    if finite(dealt) and dealt > 0:
        return "attack_damage_observed"
    if finite(dealt) and dealt == 0 and (trial["self_attack_animation"]["observed_entries"] or 0) > 0:
        return "attack_no_damage_observed"
    return "no_attack_observed_not_success"


def safe_status(summary, legacy):
    if summary:
        return {key: summary.get(key) for key in ("run_id", "status", "stage", "mode", "error", "wall_seconds",
                    "latest_recoverable_candidate", "best_verified_usage_version")}
    return {"run_id": (legacy or {}).get("run_id", (legacy or {}).get("name")),
            "status": "legacy_completed" if (legacy or {}).get("complete") else "legacy_stopped_or_failed",
            "mode": (legacy or {}).get("kind", "scripted_P0"), "stage": "P0_scripted",
            "error": (legacy or {}).get("error"), "best_verified_usage_version": None}


def hp_measurement_summary(rows):
    """Separate observed loss from explicit mod settlement; never sum healing."""
    totals = {actor: {"observed_loss_hp": 0., "terminal_settlement_hp": 0., "unspecified_source_loss_hp": 0.}
              for actor in ("self", "enemy")}
    evidence = []
    unknown_rows = sum(not row.get("hp_events_known", False) for row in rows)
    ignored_post_terminal_loss = 0.
    untrainable_combat_loss = 0.
    for row in rows:
        for event in row.get("hp_events", []):
            actor, amount = event.get("actor"), event.get("amount")
            if event.get("kind") != "damage" or actor not in totals or not finite(amount):
                continue
            if event.get("scope") == "post_terminal":
                ignored_post_terminal_loss += amount
                continue
            if event.get("scope") != "combat":
                continue
            source = event.get("source")
            category = ("terminal_settlement_hp" if source == "terminal_settlement" else
                        "observed_loss_hp" if source in {"hp_micro", "control_endpoints"} else "unspecified_source_loss_hp")
            totals[actor][category] += amount
            if row.get("trainable") is not True:
                untrainable_combat_loss += amount
            if source == "terminal_settlement":
                proof = event.get("proof") or {}
                evidence.append({"actor": actor, "amount": amount, "at": row.get("at"),
                                 "mechanism_id": proof.get("mechanism_id"), "settlement_id": proof.get("settlement_id"),
                                 "observed_zero": proof.get("observed_zero"), "raw_micro_event": proof.get("raw_micro_event")})
    available = bool(rows) and unknown_rows == 0
    return {"complete_transition_event_fields": available, "unknown_transition_rows": unknown_rows,
            "by_actor": totals if available else None, "partial_known_event_totals": totals if not available else None,
            "terminal_settlements": evidence, "excluded_post_terminal_damage_hp": ignored_post_terminal_loss,
            "untrainable_combat_loss_hp": untrainable_combat_loss,
            "meaning": "recorded combat HP measurements, not optimizer sample count; effective terminal settlement is not sampled HP zero"}


def analyze_run(run, *, roll_ids, attack_ids):
    warnings = []
    summary = read_json(run / "run_summary.json", warnings)
    legacy = read_json(run / "summary.json", warnings) or read_json(run / "result.json", warnings)
    if not ((summary and summary.get("status") in FINAL_STATUSES)
            or (legacy and finite(legacy.get("ended_wall")))):
        raise ValueError(f"{run}: no final stopped-run marker; analyze only after the run has finished")
    result = {"source_run": str(run), "status": safe_status(summary, legacy), "warnings": warnings}
    events = list(read_jsonl(run / "events.jsonl", warnings))
    lifecycle = list(read_jsonl(run / "lifecycle.jsonl", warnings))
    episodes = {row["episode_id"]: dict(row) for row in read_jsonl(run / "episodes.jsonl", warnings) if row.get("episode_id")}
    episode_modes = {}
    execution = {"mode": "unknown"}
    for event in events:
        if event.get("event") == "execution_mode":
            execution = {key: event.get(key) for key in ("mode", "policy_kind", "policy_version", "batch")}
        elif event.get("event") == "episode_started":
            episode_modes[event["episode_id"]] = dict(execution)
        elif event.get("event") == "episode_closed" and event.get("episode_id") not in episodes:
            episodes[event["episode_id"]] = dict(event)
    evaluation_blocks = collect_evaluations(run, summary, warnings)
    eval_rows = {}
    for block in evaluation_blocks:
        for policy in block.get("results", []):
            for row in policy.get("rows", []):
                identifier = row.get("episode_id")
                if identifier:
                    eval_rows[identifier] = {"label": block.get("label"), "policy_version": block.get("policy_version"),
                        "policy_kind": policy.get("policy_kind"), "decision": policy.get("decision"),
                        "seed": policy.get("seed"), "return": row.get("return"), "steps": row.get("steps"),
                        "trial_index": row.get("trial"), "tactic_requests": row.get("tactic_requests"),
                        "metrics": row.get("actual_metrics", {})}
                    episodes.setdefault(identifier, {"episode_id": identifier, **row.get("actual_metrics", {})})
                    episode_modes[identifier] = {"mode": "evaluation", "policy_kind": policy.get("policy_kind")}

    transitions = defaultdict(list)
    timing_ages, timing_intervals = [], []
    transition_counts = Counter()
    for row in read_jsonl(run / "transitions.jsonl", warnings):
        if row.get("event") != "transition":
            continue
        identifier = row.get("before", {}).get("episode_id")
        mode = episode_modes.get(identifier, {}).get("mode", "unknown")
        transition_counts["recorded_transitions"] += 1
        if row.get("trainable") is True:
            transition_counts["trainable_transitions"] += 1
            transition_counts[f"trainable_{mode}"] += 1
        else:
            transition_counts["untrainable_transitions"] += 1
        before, after, action = row.get("before", {}), row.get("after", {}), row.get("action", {})
        if finite(action.get("sampled_at")) and finite(before.get("sampled_at")):
            timing_ages.append(action["sampled_at"] - before["sampled_at"])
        if finite(after.get("sampled_at")) and finite(before.get("sampled_at")):
            timing_intervals.append(after["sampled_at"] - before["sampled_at"])
        transitions[identifier].append({"at": after.get("sampled_at"), "trainable": row.get("trainable"),
            "action": action.get("sampled_action"), "reward": row.get("reward"), "hp_events": row.get("hp_events", []),
            "hp_events_known": isinstance(row.get("hp_events"), list)})
    result["hp_measurements"] = hp_measurement_summary([row for values in transitions.values() for row in values])

    batches = (summary or {}).get("training_batches", [])
    completed_rollouts = [b.get("rollout", {}) for b in batches if b.get("rollout", {}).get("optimizer_completed") is True]
    optimized = (sum(b["actual_steps"] for b in completed_rollouts)
                 if all(finite(b.get("actual_steps")) for b in completed_rollouts) else None)
    eligible = sum(b.get("rollout", {}).get("eligible_for_training_steps", 0) for b in batches)
    result["samples"] = {**dict(transition_counts), "effective_ppo_samples_with_completed_optimizer": optimized,
        "eligible_boundary_batch_steps": eligible, "collector_steps_reported_this_run": sum(b.get("sampled_steps", 0) for b in batches),
        "cumulative_model_timesteps_not_local_sample_count": (summary or {}).get("num_timesteps"),
        "frozen_evaluation_steps": max(sum(row.get("steps", 0) for row in eval_rows.values()), transition_counts["trainable_evaluation"]),
        "frozen_evaluation_steps_complete_result_blocks": sum(row.get("steps", 0) for row in eval_rows.values()),
        "frozen_evaluation_recorded_trainable_steps_including_partial_blocks": transition_counts["trainable_evaluation"],
        "policy_read_age_ms": distribution(timing_ages, 1000), "recorded_transition_interval_ms": distribution(timing_intervals, 1000),
        "counting_basis": "sum unique per-batch rollout.actual_steps only when optimizer_completed=true; excludes evaluation/raw frames/failed prefixes",
        "training_telemetry_available": summary is not None,
        "scripted_no_ppo_run": summary is None and (not transitions or (legacy or {}).get("kind") == "scripted_p0_no_policy_training")}
    if not summary and transitions and (legacy or {}).get("kind") != "scripted_p0_no_policy_training":
        result["samples"]["effective_ppo_samples_with_completed_optimizer"] = None
        warnings.append("No train_live summary: optimizer-consumed sample count is unknown.")

    sample_paths = sorted(run.rglob("samples.jsonl"))
    preferred = [run / "learner/samples.jsonl", run / "local/samples.jsonl", run / "samples.jsonl"]
    primary = next((path for path in preferred if path.exists()), None)
    sample_stats, primary_rows = [], []
    for path in sample_paths:
        rows, stats = compact_samples(path, warnings)
        sample_stats.append(stats)
        if path == primary:
            primary_rows = rows
    result["raw_sampling"] = sample_stats
    result["primary_sample_source"] = None if primary is None else str(primary)
    times = [row["at"] for row in primary_rows]
    result["raw_animation_evidence"] = {
        "self_roll": animation_evidence(primary_rows, 0, roll_ids),
        "self_attack": animation_evidence(primary_rows, 0, attack_ids),
        "enemy_attack": animation_evidence(primary_rows, 1, attack_ids)}

    input_requests = []
    result["primary_input_log_available"] = primary is not None and (primary.parent / "input_events.jsonl").exists()
    if primary is not None:
        for row in read_jsonl(primary.parent / "input_events.jsonl", warnings):
            if row.get("event") == "action_sampled":
                input_requests.append({"at": row.get("monotonic"), "tactic": row.get("request", {}).get("tactic"),
                                       "request_id": row.get("request", {}).get("request_id")})
    result["raw_input_requests"] = dict(Counter(str(row["tactic"]) for row in input_requests))

    for index, fight in enumerate((legacy or {}).get("rounds", [])):
        if not finite(fight.get("started")) or not finite(fight.get("terminal_at")):
            continue
        identifier = f"{run.name}:scripted_fight:{fight.get('fight', index)}"
        episodes[identifier] = {"episode_id": identifier, "stage": "P0_scripted", "started_at": fight["started"],
            "ended_at": fight["terminal_at"], "damage_dealt": fight.get("damage_dealt"), "damage_taken": fight.get("damage_taken"),
            "light_requests": fight.get("attacks"), "physical_probe_only": True, "window_complete": True,
            "terminal": True, "outcome": "simultaneous_death" if len(fight.get("dead_slots", [])) == 2 else
                "loss" if 0 in fight.get("dead_slots", []) else "win" if 1 in fight.get("dead_slots", []) else None}

    # Old P0 pulse diagnostics contain no PPO episodes. Build a clearly marked
    # physical probe only for the actual observed attack/roll window, not reset.
    if not episodes and primary_rows and legacy:
        for index, request in enumerate(input_requests):
            if request["tactic"] not in (1, 2) or not finite(request["at"]):
                continue
            end = min(request["at"] + 3.0, primary_rows[-1]["at"])
            # Multiple attacks in a lifecycle script are not independent trials.
            if len(input_requests) > 1:
                break
            window = primary_rows[max(0, bisect_left(times, request["at"]) - 1):bisect_right(times, end)]
            damage = [0., 0.]
            trustworthy = bool(window) and all(row["valid"] and not row["gap"] for row in window)
            for previous, following in zip(window, window[1:]):
                for slot in (0, 1):
                    if len(previous["hp"]) > slot and len(following["hp"]) > slot and finite(previous["hp"][slot]) and finite(following["hp"][slot]):
                        damage[slot] += max(0, previous["hp"][slot] - following["hp"][slot])
            identifier = f"{run.name}:physical_probe:{index}"
            episodes[identifier] = {"episode_id": identifier, "stage": "P0_scripted", "started_at": request["at"],
                "ended_at": end, "damage_dealt": damage[1] if trustworthy else None,
                "damage_taken": damage[0] if trustworthy else None, "roll_requests": int(request["tactic"] == 1),
                "light_requests": int(request["tactic"] == 2), "physical_probe_only": True,
                "window_complete": primary_rows[-1]["at"] >= request["at"] + 3.0}

    trials = []
    for identifier, episode in episodes.items():
        start, end = episode.get("started_at"), episode.get("ended_at")
        window = primary_rows[bisect_left(times, start):bisect_right(times, end)] if finite(start) and finite(end) else []
        rows = transitions.get(identifier, [])
        evaluation = eval_rows.get(identifier)
        counts = Counter(row["action"][2] for row in rows if isinstance(row.get("action"), list) and len(row["action"]) == 3)
        trial = {key: episode.get(key) for key in ("episode_id", "stage", "policy_version", "started_at", "ended_at",
                    "damage_dealt", "damage_taken", "distance_initial", "distance_final", "outcome", "terminal", "steps",
                    "physical_probe_only", "window_complete")}
        trial.update(mode=episode_modes.get(identifier, {}).get("mode", "scripted_diagnostic" if legacy else "unknown"),
            evaluation=None if evaluation is None else {k: v for k, v in evaluation.items() if k != "metrics"},
            roll_requests=counts.get(1, 0) if rows else episode.get("roll_requests"),
            light_requests=counts.get(2, 0) if rows else episode.get("light_requests"),
            trainable_steps=sum(row["trainable"] is True for row in rows),
            self_roll_animation=animation_evidence(window, 0, roll_ids),
            self_attack_animation=animation_evidence(window, 0, attack_ids),
            enemy_attack_animation=animation_evidence(window, 1, attack_ids),
            raw_window_rows=len(window), raw_window_has_gaps=any(row["gap"] or not row["valid"] for row in window))
        trial["hp_measurements"] = hp_measurement_summary(rows)
        explicit_blank = episode.get("blank_trial", episode.get("opponent_blank"))
        trial["blank_status"] = ("confirmed_blank" if explicit_blank is True else
            "attack_observed" if trial["enemy_attack_animation"]["observed_entries"] else "unknown_no_attack_observed")
        trial["category"] = trial_category(trial)
        if trial["category"] == "defense_no_damage_attack_observed":
            trial["interpretation"] = "Observed attack and no HP loss; distance whiff/timed rolling not excluded, not proof of animation-reactive defense."
        elif trial["category"] in {"blank_trial_not_success", "no_attack_observed_not_success"}:
            trial["interpretation"] = "No confirmed incoming attack; blank, failed execution, mapping coverage or sampling gaps remain possible. Not defensive success."
        trials.append(trial)
    result["trials"] = sorted(trials, key=lambda row: row.get("started_at") or 0)

    reset_rows = [{"seconds": e["seconds"], "at": e.get("at"), "scope": "full_pair_reset",
                   "round": e.get("round")} for e in events if e.get("event") == "paired_reset_complete" and finite(e.get("seconds"))]
    reset_rows += [{"seconds": e["death_to_reset_s"], "at": e.get("at"), "scope": "death_to_pair_reset"}
                   for e in lifecycle if e.get("event") == "death_to_reset_elapsed" and finite(e.get("death_to_reset_s"))]
    e123_rows = [{"seconds": e["local_reset"]["seconds"], "at": e.get("at"), "scope": "local_E123_only"}
                 for e in lifecycle if e.get("event") == "paired_reset_ready" and finite(e.get("local_reset", {}).get("seconds"))]
    updates = [{"seconds": e["seconds"], "policy_version": e.get("policy_version"), "at": e.get("at")}
               for e in events if e.get("event") == "GPU_update_complete" and finite(e.get("seconds"))]
    result["durations"] = {"paired_refresh": {"rows": reset_rows, "seconds": distribution(e["seconds"] for e in reset_rows)},
        "local_E123_only": {"rows": e123_rows, "seconds": distribution(e["seconds"] for e in e123_rows)},
        "optimizer_updates": {"rows": updates, "seconds": distribution(e["seconds"] for e in updates)},
        "training_batch_total_seconds": distribution(b.get("seconds") for b in batches)}
    result["faults"] = [{key: e.get(key) for key in ("event", "at", "reason", "error")} for e in events + lifecycle
                        if e.get("event") in {"failure", "external_interrupt", "paired_stop_requested"}]
    result["evaluation_comparisons"] = summarize_evaluations(result["trials"])
    bases, deltas = {}, []
    for group in result["evaluation_comparisons"]:
        key = (group["policy_kind"], group["decision"], group["seed"])
        if key not in bases:
            bases[key] = group
            continue
        base = bases[key]
        deltas.append({"baseline_label": base["label"], "candidate_label": group["label"],
            "policy_kind": group["policy_kind"], "versions": [base["policy_version"], group["policy_version"]],
            "damage_dealt_mean_delta": (group["damage_dealt"]["mean"] - base["damage_dealt"]["mean"]
                if all(finite(g["damage_dealt"]["mean"]) for g in (group, base)) else None),
            "damage_taken_mean_delta": (group["damage_taken"]["mean"] - base["damage_taken"]["mean"]
                if all(finite(g["damage_taken"]["mean"]) for g in (group, base)) else None),
            "interpretation": "descriptive independent-trial comparison only; no significance or causal claim"})
    result["evaluation_deltas"] = deltas
    result["limits"] = ["Development validation, not sealed testing or proof of broad PVP ability.",
        "No damage does not by itself prove seeing an attack or avoiding by a roll; blank trials remain separate.",
        "Animation IDs are verified mappings supplied to this analyzer, not a complete attack/roll taxonomy.",
        "Requests, observed animation entries, raw frames and optimizer-consumed samples are different counts.",
        "Missing consumer timestamps leave observation read-age unknown; read duration is reported separately."]
    return result


def summarize_evaluations(trials):
    def component(trial, actor, category):
        return ((trial.get("hp_measurements", {}).get("by_actor") or {}).get(actor) or {}).get(category)

    groups = defaultdict(list)
    for trial in trials:
        evaluation = trial.get("evaluation")
        if evaluation:
            key = (evaluation["label"], evaluation["policy_version"], evaluation["policy_kind"], evaluation["decision"], evaluation["seed"])
            groups[key].append(trial)
    result = []
    for (label, version, kind, decision, seed), rows in groups.items():
        result.append({"label": label, "policy_version": version, "policy_kind": kind, "decision": decision, "seed": seed,
            "trials": len(rows), "episode_ids": [r["episode_id"] for r in rows],
            "damage_dealt": distribution(r.get("damage_dealt") for r in rows),
            "damage_taken": distribution(r.get("damage_taken") for r in rows),
            "observed_damage_dealt": distribution(component(r, "enemy", "observed_loss_hp") for r in rows),
            "observed_damage_taken": distribution(component(r, "self", "observed_loss_hp") for r in rows),
            "terminal_settlement_dealt": distribution(component(r, "enemy", "terminal_settlement_hp") for r in rows),
            "terminal_settlement_taken": distribution(component(r, "self", "terminal_settlement_hp") for r in rows),
            "roll_requests": sum(r.get("roll_requests") or 0 for r in rows),
            "roll_animation_entries": (sum(r["self_roll_animation"]["observed_entries"] for r in rows)
                                       if all(r["self_roll_animation"]["observed_entries"] is not None for r in rows) else None),
            "categories": dict(Counter(r["category"] for r in rows)),
            "same_seed_is_not_paired_world_state": True})
    return result


def extract_clips(report, output, *, seed, per_category, max_seconds):
    primary = report["primary_sample_source"]
    if primary is None:
        return {"status": "no_local_observation_timeline", "selected": []}
    source = Path(primary).parent / "review.mp4"
    index_path = source.with_name("video_index.jsonl")
    if not source.exists() or not index_path.exists():
        return {"status": "video_or_timestamp_index_missing", "selected": []}
    index = list(read_jsonl(index_path, report["warnings"]))
    mapping = []
    for row in index:
        at = row.get("capture_arrived_at")
        basis = "capture_arrived_at"
        if not finite(at):
            at, basis = row.get("read_at"), "read_at_fallback"
        if finite(at) and isinstance(row.get("video_frame"), int):
            mapping.append({**row, "mapped_at": at, "mapping_basis": basis})
    if not mapping:
        return {"status": "no_usable_same_node_timestamp_mapping", "selected": []}
    categories = defaultdict(list)
    for trial in report["trials"]:
        if finite(trial.get("started_at")) and finite(trial.get("ended_at")):
            categories[trial["category"]].append(trial)
    selected = []
    run_key = int.from_bytes(hashlib.sha256(report["source_run"].encode()).digest()[:8], "big")
    rng = random.Random(seed ^ run_key)
    for category in sorted(categories):
        rows = sorted(categories[category], key=lambda row: row["episode_id"])
        selected.extend((category, row) for row in rng.sample(rows, min(per_category, len(rows))))
    if not selected:
        return {"status": "no_completed_attack_or_defense_trial_to_select", "selected": []}
    import cv2  # Offline video decode only; never imported by --help or no-video reports.
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        return {"status": "video_decode_unavailable", "selected": []}
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not finite(fps) or fps <= 0:
        capture.release()
        return {"status": "unknown_video_fps", "selected": []}
    destination = output / "clips" / (re.sub(r"[^A-Za-z0-9_.-]", "_", Path(report["source_run"]).name) + f"_{run_key:x}"[-9:])
    destination.mkdir(parents=True, exist_ok=True)
    clips = []
    try:
        for number, (category, trial) in enumerate(selected, 1):
            start, end = trial["started_at"] - .25, trial["ended_at"] + .25
            if end - start > max_seconds:
                end = start + max_seconds
            candidates = [row for row in mapping if start <= row["mapped_at"] <= end]
            item = {"category": category, "episode_id": trial["episode_id"], "source_video": str(source),
                    "source_index": str(index_path), "source_samples": primary, "selection_seed": seed,
                    "trial_window_monotonic": [trial["started_at"], trial["ended_at"]],
                    "requested_clip_window_monotonic": [start, end], "blank_status": trial["blank_status"],
                    "interpretation": trial.get("interpretation"), "clip": None}
            if not candidates:
                item["status"] = "no_timestamp_overlap"
                clips.append(item)
                continue
            first = min(row["video_frame"] for row in candidates)
            last = max(row["video_frame"] for row in candidates)
            capture.set(cv2.CAP_PROP_POS_FRAMES, first)
            writer = None
            written = 0
            target = destination / f"{number:02d}_{category}.mp4"
            try:
                for _frame in range(first, last + 1):
                    ok, frame = capture.read()
                    if not ok:
                        break
                    if writer is None:
                        writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                                 (frame.shape[1], frame.shape[0]))
                        if not writer.isOpened():
                            raise RuntimeError(f"cannot write {target}")
                    writer.write(frame)
                    written += 1
            finally:
                if writer is not None:
                    writer.release()
            item.update(status="saved" if written == last - first + 1 else "partial_decode", clip=str(target) if written else None,
                        source_frame_range_inclusive=[first, last], frames_written=written,
                        video_seconds=[first / fps, (first + written) / fps], fps=fps,
                        mapped_observation_sequences=[row.get("observation_sequence") for row in candidates],
                        mapped_capture_time_range=[min(r["mapped_at"] for r in candidates), max(r["mapped_at"] for r in candidates)],
                        capture_age_ms=distribution((r.get("capture_age_s") for r in candidates), 1000),
                        mapping_bases=sorted({r["mapping_basis"] for r in candidates}),
                        bounded_clip_may_cover_partial_trial=end < trial["ended_at"])
            clips.append(item)
    finally:
        capture.release()
    return {"status": "completed", "fixed_seed": seed, "per_category_limit": per_category, "selected": clips}


def display(value, digits=2):
    return "未知" if value is None else f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def chinese_report(reports):
    text = ["# 已结束运行离线摘要", "", "有效PPO样本只计算明确完成优化的批次；原始读取帧、冻结评估及中断前缀另计。未知字段不当作零。", ""]
    for report in reports:
        status, samples = report["status"], report["samples"]
        text += [f"## {Path(report['source_run']).name}", "", f"来源：`{report['source_run']}`。状态：{display(status.get('status'))}；阶段：{display(status.get('stage'))}。",
                 f"有效PPO样本：{display(samples['effective_ppo_samples_with_completed_optimizer'])}；冻结评估步数：{samples['frozen_evaluation_steps']}；记录的可训练转移：{samples.get('trainable_transitions', 0)}。",
                 f"最新可恢复候选：{display(status.get('latest_recoverable_candidate'))}；最佳已验证使用版本：{display(status.get('best_verified_usage_version'))}。", ""]
        if status.get("error"):
            text += [f"主要故障：{status['error']}", ""]
        measurements = report["hp_measurements"]
        if measurements["by_actor"] is not None:
            own, enemy = (measurements["by_actor"][actor] for actor in ("self", "enemy"))
            text += [f"战斗账本实测 HP 损失：输出 {display(enemy['observed_loss_hp'])}、承伤 {display(own['observed_loss_hp'])}；"
                     f"已验证 mod 终局有效剩余 HP 结算：输出 {display(enemy['terminal_settlement_hp'])}、承伤 {display(own['terminal_settlement_hp'])}。"
                     "终局结算不表示实际采到了 HP0；回血与复位不计伤害。",
                     f"来源未明确的战斗损失：输出 {display(enemy['unspecified_source_loss_hp'])}、承伤 {display(own['unspecified_source_loss_hp'])}；"
                     f"上述损失中不可训练转移的总量 {display(measurements['untrainable_combat_loss_hp'])}。", ""]
        else:
            text += ["实际 HP 损失与终局有效结算分项：未知（完整转移事件字段不足）；不从总奖励反推伤害。", ""]
        for key, label in (("paired_refresh", "双端刷新"), ("local_E123_only", "本地E123（不等同完整刷新）"), ("optimizer_updates", "优化更新")):
            stats = report["durations"][key]["seconds"]
            text.append(f"{label}：已记录{stats['count']}次；平均 {display(stats['mean'])} s，P95 {display(stats['p95'])} s，最大 {display(stats['max'])} s。")
        text += ["", "| 数据源/项目 | 数量 | P50 ms | P95 ms | P99 ms | 最大 ms |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for node in report["raw_sampling"]:
            for key, label in (("interval_ms", "采样间隔"), ("read_duration_ms", "读取耗时")):
                stats = node[key]
                text.append(f"| {Path(node['source']).parent.name}/{label} | {stats['count']} | {display(stats['p50'])} | {display(stats['p95'])} | {display(stats['p99'])} | {display(stats['max'])} |")
        stats = samples["policy_read_age_ms"]
        text.append(f"| 策略采样时读数年龄 | {stats['count']} | {display(stats['p50'])} | {display(stats['p95'])} | {display(stats['p99'])} | {display(stats['max'])} |")
        text += [""]
        raw_rolls = report["raw_input_requests"].get("1", 0) if report["primary_input_log_available"] else None
        observed_rolls = report["raw_animation_evidence"]["self_roll"]["observed_entries"]
        text.append(f"本机原始执行日志的翻滚请求：{display(raw_rolls)}；观察到的翻滚动画进入：{display(observed_rolls)}。两者不强行逐一归属。")
        for node in report["raw_sampling"]:
            text.append(f"`{node['source']}`：原始{node['raw_rows']}帧，缺口/异常 {json.dumps(node['gaps'], ensure_ascii=False)}。")
        text += ["", "| 冻结考卷 | 版本/策略 | 试次 | 平均输出伤害 | 平均承伤 | 翻滚请求/观察动画进入 |", "| --- | --- | ---: | ---: | ---: | ---: |"]
        for group in report["evaluation_comparisons"]:
            text.append(f"| {group['label']} | {group['policy_version']}/{group['policy_kind']} | {group['trials']} | {display(group['damage_dealt']['mean'])} | {display(group['damage_taken']['mean'])} | {group['roll_requests']}/{display(group['roll_animation_entries'])} |")
        if not report["evaluation_comparisons"]:
            text.append("| 未知：无完整冻结评估记录 | — | — | — | — | — |")
        else:
            text.append("")
            for group in report["evaluation_comparisons"]:
                text.append(f"{group['label']}/{group['policy_kind']}：每试次实测输出/承伤 "
                            f"{display(group['observed_damage_dealt']['mean'])}/{display(group['observed_damage_taken']['mean'])}；"
                            f"终局有效结算输出/承伤 {display(group['terminal_settlement_dealt']['mean'])}/{display(group['terminal_settlement_taken']['mean'])}。")
        if report["evaluation_deltas"]:
            text.append("")
            for delta in report["evaluation_deltas"]:
                text.append(f"{delta['policy_kind']} {delta['candidate_label']} 相对 {delta['baseline_label']}：平均输出伤害变化 {display(delta['damage_dealt_mean_delta'])}，平均承伤变化 {display(delta['damage_taken_mean_delta'])}；仅为描述性比较。")
        text += ["", "逐试次数据与动作/动画证据见同目录 analysis.json 的 trials；相同随机种子不自动保证双方实际状态完全配对。", ""]
        clips = report.get("clips", {})
        text.append(f"随机录像：{clips.get('status', '未抽取')}。")
        for clip in clips.get("selected", []):
            text.append(f"- {CATEGORY_LABELS.get(clip['category'], clip['category'])} / `{clip['episode_id']}`：" + (f"[片段](<{Path(clip['clip']).as_posix()}>)" if clip.get("clip") else clip["status"]))
        if report["warnings"]:
            text += ["", "缺失或解析问题："] + [f"- {warning}" for warning in report["warnings"][:20]]
        text += ["", "空白或未观测出手试次不计作看滚成功；有攻击且零承伤也未排除距离挥空、节奏乱滚。此报告不据损失下降或单场胜负认证模型。", ""]
    return "\n".join(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=90311)
    parser.add_argument("--clips-per-category", type=int, default=2)
    parser.add_argument("--max-clip-seconds", type=float, default=10)
    parser.add_argument("--no-clips", action="store_true")
    parser.add_argument("--roll-animation-ids", type=int, nargs="+", default=[27110])
    parser.add_argument("--attack-animation-ids", type=int, nargs="+", default=[27032000])
    args = parser.parse_args(argv)
    if not 1 <= args.clips_per_category <= 2 or not 1 <= args.max_clip_seconds <= 30:
        parser.error("select 1–2 clips per category and 1–30 seconds per clip")
    output = (args.output or ROOT / "runs/analysis" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")).resolve()
    if output.exists():
        parser.error("use a new output directory; previous review evidence is retained")
    reports = [analyze_run(path.resolve(), roll_ids=set(args.roll_animation_ids), attack_ids=set(args.attack_animation_ids)) for path in args.runs]
    output.mkdir(parents=True)
    for report in reports:
        try:
            report["clips"] = ({"status": "disabled_by_cli", "selected": []} if args.no_clips else
                               extract_clips(report, output, seed=args.seed, per_category=args.clips_per_category, max_seconds=args.max_clip_seconds))
        except Exception as exc:
            report["clips"] = {"status": "clip_export_failed_metrics_retained", "error": repr(exc), "selected": []}
            report["warnings"].append(f"Offline clip export failed: {exc!r}")
    payload = {"schema": "pvpbot2_offline_live_analysis_v1", "created_utc": datetime.now(timezone.utc).isoformat(),
               "selection_seed": args.seed, "analysis_only_no_game_access": True, "runs": reports}
    (output / "analysis.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    (output / "报告.md").write_text(chinese_report(reports), encoding="utf-8")
    print(json.dumps({"output": str(output), "runs": len(reports), "report": str(output / "报告.md"),
                      "clips": sum(len(r["clips"].get("selected", [])) for r in reports)}, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
