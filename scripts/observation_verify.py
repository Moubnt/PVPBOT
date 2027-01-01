"""Read-only replay and boundary checks for the explicit observation adapter."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pvpbot2.frame_data import FrameData
from pvpbot2.observation_runtime import CandidateBinding, ControlObservation, ObservationRuntime


def main():
    frames = FrameData.load()
    source = ROOT / "runs/takeover/game_probe_2/samples.jsonl"
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    runtime = ObservationRuntime(frames)
    outputs, timings, checks = [], [], []

    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        checks.append(name)

    def feature(observation, name):
        return observation.short[-1][observation.diagnostics["short_feature_names"].index(name)]

    for row in rows:
        t0 = time.perf_counter()
        outputs.append(runtime.build(row["slots"], now=row["read_end"]))
        timings.append((time.perf_counter() - t0) * 1000)
    last = outputs[-1]
    check("real_read_replay_all_valid", bool(outputs) and all(o.valid for o in outputs))
    check("constant_finite_vector", len({len(o.policy_vector()) for o in outputs}) == 1
          and all(math.isfinite(v) for o in outputs for v in o.policy_vector()))
    check("raw_stamina_beats_stale_legacy_zero", feature(last, "self_stamina_raw_fraction") == 1
          and feature(last, "enemy_stamina_raw_fraction") == 1
          and last.diagnostics["actors"][0]["legacy_corrected_stamina_not_used"] == 0)
    check("remote_stamina_debt_marked_unknown", feature(last, "enemy_stamina_debt_ambiguity") == 1)
    check("history_padding_explicit", sum(row[0] for row in outputs[0].short) == 1
          and sum(row[0] for row in outputs[0].long) == 1)
    check("long_history_is_decimated", sum(row[0] for row in last.long) < sum(row[0] for row in last.short))
    schema = runtime.schema_manifest()
    check("no_big_integer_identity_in_policy", all("animation_id" not in name and "local_id" not in name
          for name in last.diagnostics["short_feature_names"]))

    base = deepcopy(rows[0]["slots"])

    def sample(at, elapsed=0.4, public_a=27032000, public_b=27032000):
        value = deepcopy(base)
        for raw in value:
            raw.update(sample_started=at - 0.002, sample_ended=at - 0.001,
                       animation_internal_id=27032000, animation_a=public_a, animation_b=public_b,
                       animation_elapsed_seconds=elapsed, animation_duration_seconds=2.0)
        return value

    runtime = ObservationRuntime(frames)
    first = runtime.build(sample(10, public_a=10000000), now=10)
    handoff = runtime.build(sample(10.05, elapsed=0.45), now=10.05)
    restart = runtime.build(sample(10.1, elapsed=0.01), now=10.1)
    check("b_to_a_handoff_is_one_instance", feature(first, "self_animation_changed") == 1
          and feature(handoff, "self_animation_changed") == 0)
    check("same_id_restart_seen", feature(restart, "self_same_id_restarted") == 1)
    early_runtime = ObservationRuntime(frames)
    early = early_runtime.build(sample(12, elapsed=.05, public_a=10000000, public_b=10000000), now=12)
    check("unmatched_public_channels_preserve_observed_internal_phase",
          feature(early, "self_public_clock_match") == 0
          and feature(early, "self_frame_phase_known") == 1
          and abs(feature(early, "self_frame_phase_s_over_3") - .05/3) < 1e-8
          and feature(early, "self_frame_attack0_start_over_3") > 0)
    caught_up = early_runtime.build(sample(12.05, elapsed=.1), now=12.05)
    check("public_channel_catchup_is_not_new_internal_onset",
          feature(caught_up, "self_public_clock_match") == 1
          and feature(caught_up, "self_animation_changed") == 0)
    for label, elapsed, duration in (("at_duration",2.,2.), ("past_duration",2.01,2.),
                                      ("negative",-.01,2.), ("missing",None,2.),
                                      ("nonfinite",float('nan'),2.), ("invalid_duration",.1,0.)):
        value=sample(20,elapsed=elapsed)
        value[0]['animation_duration_seconds']=duration
        invalid_clock=ObservationRuntime(frames).build(value,now=20)
        check("invalid_phase_unknown_"+label,feature(invalid_clock,"self_frame_phase_known")==0)
    missing_id=sample(21);missing_id[0]['animation_internal_id']=None
    missing_id_result=ObservationRuntime(frames).build(missing_id,now=21)
    check("missing_internal_id_and_phase_unknown",feature(missing_id_result,"self_frame_phase_known")==0
          and feature(missing_id_result,"self_frame_animation_known")==0)
    unknown_table=sample(22);unknown_table[0]['animation_internal_id']=999999999
    unknown_table_result=ObservationRuntime(frames).build(unknown_table,now=22)
    check("unlisted_animation_does_not_invent_frame_properties",
          feature(unknown_table_result,"self_frame_animation_known")==0
          and feature(unknown_table_result,"self_frame_attacks_known")==0
          and feature(unknown_table_result,"self_frame_attack0_present")==0)
    no_clock = sample(10.15)
    no_clock[0]["animation_clock_observed"] = False
    no_clock_output = runtime.build(no_clock, now=10.15)
    check("missing_clock_not_guessed", feature(no_clock_output, "self_frame_phase_known") == 0)
    stale = sample(10.2)
    stale[0]["sample_ended"] = 9.0
    stale_output = runtime.build(stale, now=10.2)
    recovered = runtime.build(sample(10.25), now=10.25)
    check("stale_input_interrupts_and_clears", stale_output.external_interrupt
          and sum(row[0] for row in stale_output.short) == 0
          and sum(row[0] for row in recovered.short) == 1
          and feature(recovered, "velocity_valid") == 0)
    gap = runtime.build(sample(11), now=11)
    check("gap_does_not_become_50ms", gap.external_interrupt and gap.history_reset_reason == "observation_gap"
          and sum(row[0] for row in gap.short) == 1)
    try:
        runtime.build(sample(11), now=11)
    except ValueError:
        duplicate_rejected = True
    else:
        duplicate_rejected = False
    check("duplicate_frame_rejected", duplicate_rejected)
    control = ControlObservation(frozenset(("w", "space")), True, frozenset(("roll",)), True, False, True, "roll", 0.1)
    maintenance = runtime.build(sample(11.05), now=11.05, control=control)
    check("maintenance_state_and_actual_keys_retained", maintenance.valid
          and feature(maintenance, "control_available") == 0
          and feature(maintenance, "maintenance_active") == 1
          and feature(maintenance, "held_w") == 1
          and feature(maintenance, "pending_roll") == 1)
    bound = CandidateBinding(27032010, True, (27032000,), False, "test_fixture_not_live_evidence")
    candidates = runtime.build(sample(11.1), now=11.1, candidates={"light": bound})
    check("candidates_require_context_and_evidence", candidates.candidates[1][0] == 1
          and candidates.candidates[0][0] == candidates.candidates[2][0] == 0)
    wrong_context = runtime.build(sample(11.15), now=11.15,
                                  candidates={"light": CandidateBinding(27032010, True, (10000000,), False, "fixture")})
    check("wrong_candidate_context_unknown", wrong_context.candidates[1][0] == 0)
    plain = sample(15)
    leaked = deepcopy(plain)
    leaked[1].update(script_future_action="attack", random_seed=789, scheduled_attack_time=16.0, trial_answer="roll")
    check("unapproved_raw_fields_not_encoded", ObservationRuntime(frames).build(plain, now=15).policy_vector()
          == ObservationRuntime(frames).build(leaked, now=15).policy_vector())
    report = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "passed": True, "checks": checks,
              "real_read_replay_source": str(source), "replayed_samples": len(outputs),
              "vector_size": len(last.policy_vector()),
              "short_shape": [len(last.short), len(last.short[0])],
              "long_shape": [len(last.long), len(last.long[0])],
              "candidate_shape": [len(last.candidates), len(last.candidates[0])],
              "build_time_ms": {"median": statistics.median(timings), "max": max(timings)},
              "history_config": asdict(runtime.config),
              "schema_manifest": schema,
              "schema": {key: list(last.diagnostics[key]) for key in
                         ("short_feature_names", "long_feature_names", "candidate_feature_names")},
              "live_action_or_learning_evidence": False}
    path = ROOT / "runs/frame_data_20260916/observation_verification_v2_internal_clock.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("passed", "replayed_samples", "vector_size", "short_shape", "long_shape", "candidate_shape", "build_time_ms")}, indent=2))
    print(f"{len(checks)} checks passed; {path}")


if __name__ == "__main__":
    main()
