"""CPU-only closed-evaluation defense metrics; no game/control/model imports."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics


RUN_IDS = {10020200, 10020210, 10020220}
ROLL_IDS = {27110, 27111, 27112, 27113}


def analyze(run):
    run = Path(run)
    summary = json.loads((run / "run_summary.json").read_text(encoding="utf-8"))
    trials = []
    for path in sorted((run / "evaluations").glob("*.json")):
        evaluation = json.loads(path.read_text(encoding="utf-8"))
        for result in evaluation["results"]:
            for row in result["rows"]:
                metrics = row["actual_metrics"]
                end = metrics["ended_at"] - metrics.get("drain_seconds", 0.)
                trials.append(dict(label=evaluation["label"], version=evaluation["policy_version"],
                    policy=result["policy_kind"], trial=row["trial"], episode_id=metrics["episode_id"],
                    start=metrics["started_at"], end=end, damage_taken=metrics["damage_taken"],
                    boundary_kind=metrics.get("boundary_kind"), control_profile=metrics.get("control_profile"),
                    roll_requests=metrics["roll_requests"], rows=0, run_rows=0, roll_rows=0,
                    roll_entries=0, observed_seconds=0., distance_integral=0., far_seconds=0.,
                    longest_far_seconds=0., first_sustained_far_seconds=None,
                    _previous_at=None, _previous_roll=False, _far_streak=0.))
    trials.sort(key=lambda t: t["start"])
    index = 0
    if trials:
        with (run / "learner/samples.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                now = row["read_ended"]
                while index < len(trials) and now > trials[index]["end"]:
                    index += 1
                if index == len(trials):
                    break
                t = trials[index]
                if now < t["start"]:
                    continue
                slots = row.get("slots", [])
                if len(slots) != 2 or not all(s.get("valid") for s in slots):
                    t["_previous_at"] = None
                    t["_far_streak"] = 0.
                    continue
                own, enemy = slots
                coords = [(s.get("position_x"), s.get("position_z")) for s in slots]
                if not all(isinstance(v, (float, int)) and math.isfinite(v) for c in coords for v in c):
                    continue
                distance = math.dist(*coords)
                animation = own.get("animation_internal_id")
                rolling = animation in ROLL_IDS
                t["rows"] += 1
                t["run_rows"] += int(animation in RUN_IDS)
                t["roll_rows"] += int(rolling)
                t["roll_entries"] += int(rolling and not t["_previous_roll"])
                dt = now - t["_previous_at"] if t["_previous_at"] is not None else 0.
                if not 0 <= dt <= .075:
                    dt = 0.
                    t["_far_streak"] = 0.
                t["observed_seconds"] += dt
                t["distance_integral"] += distance * dt
                if distance > 3:
                    t["far_seconds"] += dt
                    t["_far_streak"] += dt
                    t["longest_far_seconds"] = max(t["longest_far_seconds"], t["_far_streak"])
                    if t["_far_streak"] >= 1. and t["first_sustained_far_seconds"] is None:
                        t["first_sustained_far_seconds"] = now - t["start"]
                else:
                    t["_far_streak"] = 0.
                t["_previous_at"], t["_previous_roll"] = now, rolling
    for trial in trials:
        for key in list(trial):
            if key.startswith("_"):
                del trial[key]
    groups = []
    for key in sorted({(t["label"], t["version"], t["policy"]) for t in trials}):
        selected = [t for t in trials if (t["label"], t["version"], t["policy"]) == key]
        total_rows = sum(t["rows"] for t in selected)
        seconds = sum(t["observed_seconds"] for t in selected)
        groups.append(dict(label=key[0], version=key[1], policy=key[2], trials=len(selected),
            mean_damage_taken=statistics.mean(t["damage_taken"] for t in selected),
            deaths=sum(t["boundary_kind"] == "death" for t in selected),
            mean_distance=sum(t["distance_integral"] for t in selected)/seconds if seconds else None,
            run_animation_fraction=sum(t["run_rows"] for t in selected)/total_rows if total_rows else None,
            roll_animation_fraction=sum(t["roll_rows"] for t in selected)/total_rows if total_rows else None,
            far_time_fraction=sum(t["far_seconds"] for t in selected)/seconds if seconds else None,
            trials_far_for_one_second=sum(t["longest_far_seconds"] >= 1. for t in selected),
            mean_longest_far_seconds=statistics.mean(t["longest_far_seconds"] for t in selected),
            mean_actual_roll_entries=statistics.mean(t["roll_entries"] for t in selected),
            mean_roll_requests=statistics.mean(t["roll_requests"] for t in selected)))
    updates = []
    for batch in summary.get("training_batches", []):
        if not batch.get("rollout", {}).get("optimizer_completed"):
            continue
        updates.append(dict(version=batch["policy_version"], optimized_steps=batch["sampled_steps"],
            optimizer_seconds=next(e["optimizer_wall_seconds"] for e in reversed(batch["recent_collector_events"])
                if e["event"] == "native_optimizer_end" and e["policy_version"] == batch["policy_version"])))
    return dict(run=str(run.resolve()), status=summary["status"], error=summary.get("error"),
        groups=groups, trials=trials, updates=updates,
        definitions=dict(far_distance_m=3., sustained_far_seconds=1.,
            far_is_geometry_not_proven_safe=True, samples_are_not_independent_trials=True,
            preemptive_or_incidental_rolls_are_not_certified_watch_roll=True,
            HP_includes_continuous_terminal_tail=True, movement_metrics_exclude_tail=True,
            rollout_or_optimizer_changed=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = analyze(args.run)
    output = args.output or args.run / "defense_analysis"
    output.mkdir(parents=True, exist_ok=True)
    (output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    lines = ["防守冻结评估：实际跑滚与距离", "", "承伤包含真实收尾；移动指标仅统计可控窗口。大于3m是几何诊断，不保证安全。滚请求、实际滚动画、严格看滚成功是不同指标。", "",
        "| 考卷 | 版本/策略 | 试次 | 平均承伤 | 实际跑占比 | 实际滚占比 | 持续大于3m至少1秒的试次 |",
        "| --- | --- | --- | --- | --- | --- | --- |"]
    for g in result["groups"]:
        lines.append(f"| {g['label']} | v{g['version']}/{g['policy']} | {g['trials']} | {g['mean_damage_taken']:.1f} | {(g['run_animation_fraction'] or 0):.1%} | {(g['roll_animation_fraction'] or 0):.1%} | {g['trials_far_for_one_second']} |")
    lines += ["", "未按每帧增加独立样本量。距离、动画和概率消融均不能单独证明已学会看滚或换武器泛化。", "", f"状态：{result['status']}；故障：{result['error']}。"]
    (output / "报告.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(json.dumps(dict(output=str(output), groups=result["groups"]), ensure_ascii=True))


if __name__ == "__main__":
    main()
