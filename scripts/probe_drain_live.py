"""Bounded D terminal/tail diagnostic using production paired controls.

This is a deterministic mechanical script, NOT RL sampling or optimization.
Import/--help do not connect devices. CUDA and full checkpoint validation happen
before FullPVPBackend.start. Only the root operator should execute this while
both game input controllers are free.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from stable_baselines3.common.utils import obs_as_tensor

from pvpbot2.boundary_ppo import BoundaryMaskablePPO, DeferredBoundaryVecEnv, ExternalInterruption
from pvpbot2.checkpoint import load_checkpoint, save_checkpoint
from pvpbot2.full_pvp_env import FullPVPBackend
from pvpbot2.diagnostic_stationary import (StationaryDiagnosticBackend, VERSION as STATIONARY_VERSION,
                                         stationary_target_action)
from scripts.train_live import (ResourceStop, append_jsonl, checkpoint_artifacts, cuda_warmup, json_default,
    public_configuration, require_cuda, resource_snapshot, source_manifest, structural_normalization, write_json)


def script_action(kind, mask, *, elapsed, next_light_at, period, draining):
    """Recorded local schedule, mechanical mask, and no opponent plans."""
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != (16,) or not all(mask[index] for index in (0, 9, 12)):
        raise ExternalInterruption("diagnostic_none_not_legal")
    if draining and mask.sum() != 3:
        raise ExternalInterruption("diagnostic_tail_mask_not_unique_none")
    action = np.zeros(3, dtype=np.int64)
    if kind == "light_trade" and not draining and elapsed >= next_light_at and mask[14]:
        action[2] = 2
        next_light_at = elapsed + period  # No catch-up burst after masked time.
    elif kind not in ("noop", "light_trade"):
        raise ValueError("Unknown diagnostic policy")
    return action, next_light_at


def summarize_episode(transitions, episode_id, *, paired_receipt_complete=False):
    records = [transition for transition in transitions if transition.before.episode_id == episode_id]
    totals = {scope: {actor: 0. for actor in ("self", "enemy")}
              for scope in ("observed_combat_damage", "effective_terminal_settlement", "post_terminal_excluded",
                            "tail_later_windows_observed_damage", "tail_later_windows_effective_settlement")}
    deaths = []
    first_death_index = None
    for index, transition in enumerate(records):
        for actor, newly_dead in zip(("self", "enemy"), transition.newly_dead):
            if newly_dead:
                first_death_index = index if first_death_index is None else first_death_index
                deaths.append({"actor": actor, "transition_index": index,
                               "sample_id": transition.after.sample_id, "observed_through": transition.after.sampled_at})
        for event in transition.hp_events:
            if event.kind != "damage":
                continue
            if event.scope == "post_terminal":
                totals["post_terminal_excluded"][event.actor] += event.amount
            elif event.scope == "combat":
                settled = event.source == "terminal_settlement"
                totals["effective_terminal_settlement" if settled else "observed_combat_damage"][event.actor] += event.amount
                if first_death_index is not None and index > first_death_index:
                    totals["tail_later_windows_effective_settlement" if settled else
                           "tail_later_windows_observed_damage"][event.actor] += event.amount
    final = records[-1] if records else None
    ledger_complete = bool(final and final.terminated and final.drain_proof_id)
    complete = ledger_complete and paired_receipt_complete is True
    classification = ("cross_control_window_original_deaths" if len(deaths) == 2 and
                      deaths[0]["transition_index"] != deaths[1]["transition_index"] else
                      "same_control_window_original_deaths" if len(deaths) == 2 else
                      "single_original_death" if len(deaths) == 1 else "no_original_death_observed")
    return {"episode_id": episode_id, "diagnostic_only": True, "PPO_optimizer_samples": 0,
            "recorded_transitions": len(records), "boundary_complete": complete,
            "ledger_terminal_complete": ledger_complete, "paired_receipt_complete": paired_receipt_complete is True,
            "ledger_outcome": final.outcome if ledger_complete else None,
            "outcome": final.outcome if complete else None, "death_timing_classification": classification,
            "death_observations": deaths, "damage": totals,
            "reward_sum": sum(transition.reward for transition in records if transition.reward is not None),
            "drain_proof_id": final.drain_proof_id if complete else None,
            "tail_seconds": (final.after.sampled_at - deaths[0]["observed_through"]) if complete and deaths else None,
            "formed_simultaneous_death": bool(complete and final.outcome == "simultaneous_death"),
            "not_forming_simultaneous_death_is_not_a_test_failure": True,
            "timing_scope": "20 Hz observation windows; same window does not prove simultaneous physical hit times"}


def diagnose_episode(env, backend, *, policy_version, kind, initial_none_seconds, light_period,
                     predict_value, log_action, stop_requested, stationary_follow=False):
    if not env.waiting_for_begin or backend.active:
        raise RuntimeError("Diagnostic requires previous closed boundary")
    observation = env.begin_next_episode(policy_version)
    episode_id, began = env.latest_frame.episode_id, env.latest_frame.sampled_at
    next_light_at, steps = initial_none_seconds, 0
    while True:
        if stop_requested():
            raise ExternalInterruption("diagnostic_user_stop")
        masks = env.action_masks()  # May process a newly received death notice.
        draining = bool(getattr(backend, "_tail_active", False) or backend.ledger.draining)
        elapsed = env.latest_frame.sampled_at - began
        before_due = next_light_at
        action, next_light_at = script_action(kind, masks[0], elapsed=elapsed,
            next_light_at=next_light_at, period=light_period, draining=draining)
        follow = None
        if stationary_follow and kind == "light_trade":
            original_tactic = action[2]
            actual, follow = stationary_target_action(action, masks[0], backend.local.row['slots'],
                                                       env.latest_frame.sampled_at)
            action = np.asarray(actual, dtype=np.int64)
            if original_tactic == 2 and action[2] != 2:
                next_light_at = before_due  # No imaginary pulse or missed-period catch-up burst.
        value = float(predict_value(observation))
        if not math.isfinite(value):
            raise ExternalInterruption("diagnostic_nonfinite_frozen_value")
        sampled_at = env.clock()
        backend.record_policy_sample(action=action, log_probability=0., value_estimate=value,
                                     mask=masks[0].copy(), policy_version=policy_version, sampled_at=sampled_at)
        # The production ledger stores the exact script log(1), action, mask
        # and critic. This extra entry describes the script's private clock.
        log_action({"episode_id": episode_id, "step": steps, "from_sample_id": env.latest_frame.sample_id,
            "observation_at": env.latest_frame.sampled_at, "sampled_at": sampled_at,
            "policy": kind, "policy_is_RL": False, "critic_policy_version": policy_version,
            "sampled_action": action.tolist(), "log_probability": 0., "frozen_value": value,
            "actual_mask": masks[0].tolist(), "draining_before_step": draining,
            "stationary_follow": follow,
            "elapsed_local_observation_s": elapsed, "light_due_before_s": before_due,
            "light_due_after_s": next_light_at})
        observation, rewards, dones, infos = env.step(action[None, :])
        steps += 1
        if dones[0]:
            if not env.waiting_for_begin or backend.active or not infos[0].get("boundary_closed"):
                raise ExternalInterruption("diagnostic_done_without_closed_pair")
            return summarize_episode(backend.ledger.transitions, episode_id, paired_receipt_complete=True)


def finish_run(env, save_final):
    """Every exit attempts paired stop, close, then full recovery save."""
    errors = []
    try:
        env.stop("diagnostic_scope_end")
    except BaseException as error:
        errors.append("stop:" + repr(error))
    try:
        env.close()
    except BaseException as error:
        errors.append("close:" + repr(error))
        # Backend.close already attempts paired cleanup; guarantee the local
        # fail-closed stop is still attempted if its close path raised.
        local = getattr(env.backend, "local", None)
        if local is not None:
            try:
                local.stop("diagnostic_close_failed")
            except BaseException as release_error:
                errors.append("local_stop:" + repr(release_error))
    try:
        save_final()
    except BaseException as error:
        errors.append("save:" + repr(error))
    return errors


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--root", type=Path, default=ROOT)
    result.add_argument("--resume", type=Path, default=ROOT / "runs/live/d_probe_noop_001/candidates/0002_exception")
    result.add_argument("--output", required=True, type=Path)
    result.add_argument("--episodes", type=int, default=2)
    result.add_argument("--policy", choices=("noop", "light_trade"), default="noop")
    result.add_argument("--opponent", choices=("pressure", "stationary"), default="pressure",
                        help="Diagnostic only: passive peer, paused 1 m positioning, observable W follow for light_trade; never RL")
    result.add_argument("--initial-none-seconds", type=float, default=0.)
    result.add_argument("--light-period", type=float, default=.9)
    result.add_argument("--max-round-seconds", type=float, default=180.)
    result.add_argument("--no-capture", action="store_true")
    result.add_argument("--no-nvidia-smi", action="store_true")
    result.add_argument("--stop-file", type=Path)
    result.add_argument("--validate-only", action="store_true", help="CUDA/schema/checkpoint only; never start devices")
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    if (args.episodes < 1 or not all(math.isfinite(value) for value in
            (args.initial_none_seconds, args.light_period, args.max_round_seconds))
            or args.initial_none_seconds < 0 or args.light_period <= 0 or args.max_round_seconds <= 0
            or args.initial_none_seconds >= args.max_round_seconds):
        raise ValueError("Positive finite episode count/period/fault horizon and a valid initial None interval are required")
    root, output = args.root.resolve(), args.output.resolve()
    if output.exists():
        raise FileExistsError("Use a new output directory")
    gpu = require_cuda()
    run_id = datetime.now(timezone.utc).strftime("drain_probe_%Y%m%dT%H%M%S_%fZ")
    backend_class = StationaryDiagnosticBackend if args.opponent == "stationary" else FullPVPBackend
    backend = backend_class(root, output, run_id, capture=not args.no_capture,
                            max_round_seconds=args.max_round_seconds)
    env = DeferredBoundaryVecEnv(backend, clock=time.perf_counter, max_observation_age_s=.075, max_step_gap_s=.075)
    stop_file = (args.stop_file or output / "STOP").resolve()
    model = initial_metadata = warmup = inherited_migration = None
    latest = str(args.resume.resolve())
    reports, save_failures, resources = [], [], []
    status, error, counter = "initializing", None, 0
    counters = None
    began = time.perf_counter()
    normalization = backend.fixed_normalization()
    metadata = {"run_id": run_id, "stage": "D_pvp", "mode": "diagnostic-only", "policy": args.policy,
        "arguments": vars(args), "code_sha256": source_manifest(root), "gpu": gpu,
        "fixed_normalization": normalization, "paired_configuration": public_configuration(root),
        "frame_data": backend.frames.manifest,
        "opponent_version": STATIONARY_VERSION if args.opponent == "stationary" else "frozen_reactive:pressure",
        "diagnostic_opponent": args.opponent,
        "script_log_probability": "deterministic log(1)=0, not the neural actor probability",
        "optimizer_steps_this_run": 0, "effective_PPO_optimizer_samples_this_run": 0,
        "best_verified_usage_version": None}
    # Capture these exact startup hashes once, before either device starts.
    # Later saves retain this manifest rather than relabeling edited sources.
    from pvpbot2.source_snapshot import save_source_snapshot
    metadata["source_snapshot"] = save_source_snapshot(root, output / "source_snapshot", metadata["code_sha256"])

    def checkpoint(label, *, check_resources=True):
        nonlocal counter, latest
        if model is None or counters is None:
            return
        if backend.active:
            raise RuntimeError("Cannot save while an original-life battle is active")
        if (model.num_timesteps, model._n_updates, model.boundary_policy_version) != counters:
            raise RuntimeError("Diagnostic unexpectedly changed PPO training counters")
        counter += 1
        destination = output / "candidates" / f"{counter:04d}_{label}"
        try:
            with backend.paused_pump():
                resource = resource_snapshot(model, output, include_nvidia_smi=not args.no_nvidia_smi)
                resource.update(label=label, diagnostic_only=True)
                resources.append(resource)
                append_jsonl(output / "resources.jsonl", resource)
                manifest = {**metadata, "policy_version": model.boundary_policy_version,
                    "status": "diagnostic_frozen_weights_not_certified", "resume_from": str(args.resume.resolve()),
                    "last_stop_reason": error, "episodes_completed": len(reports),
                    "observation_migration": inherited_migration, "this_run_observation_migration": None,
                    "source_checkpoint_manifest_sha256": hashlib.sha256(
                        (args.resume.resolve() / "manifest.json").read_bytes()).hexdigest(),
                    "source_checkpoint_manifest": initial_metadata,
                    "resources_at_save": resource, "restart_requires_new_episode": True}
                try:
                    manifest["actual_live_configuration"] = deepcopy(backend.public_configuration())
                except Exception as snapshot_error:
                    manifest["actual_live_configuration"] = {"available": False, "error": repr(snapshot_error)}
                save_checkpoint(model, destination, manifest=json.loads(json.dumps(manifest, default=json_default)),
                    fixed_normalization=normalization, generators={"scenario": backend.rng}, extra_state={
                        "run_id": run_id, "diagnostic_only": True, "episodes": reports,
                        "error": error, "restart_requires_new_episode": True})
            latest = str(destination.resolve())
            write_json(output / "versions.json", {"latest_recoverable_candidate": latest,
                "best_verified_usage_version": None, "note": "Frozen diagnostic; no optimizer or usage certification"})
        except BaseException as failure:
            detail = {"label": label, "error": repr(failure), "artifacts": checkpoint_artifacts(destination)}
            save_failures.append(detail)
            append_jsonl(output / "checkpoint_failures.jsonl", detail)
            raise
        if check_resources and resource["stop_reasons"]:
            raise ResourceStop(";".join(resource["stop_reasons"]))

    def value(observation):
        with torch.no_grad():
            return model.policy.predict_values(obs_as_tensor(observation, model.device)).flatten()[0].item()

    try:
        model, initial_metadata, _ = load_checkpoint(args.resume, env=None, model_class=BoundaryMaskablePPO,
                                                     device="cuda", generators={"scenario": backend.rng})
        inherited_migration = (initial_metadata.get("manifest", {}).get("observation_migration")
                               or getattr(model, "observation_migration_manifest", None))
        if structural_normalization(initial_metadata["normalization"]["config"]) != structural_normalization(normalization):
            raise ValueError("A matching 7922-dimensional lifecycle checkpoint is required; no implicit migration")
        if model.observation_space.shape != (7922,) or model._optimizer_tainted:
            raise ValueError("Wrong observation dimension or incomplete optimizer checkpoint")
        counters = (model.num_timesteps, model._n_updates, model.boundary_policy_version)
        model.last_stop_reason = None
        model.set_env(env, force_reset=True)
        env._reset_seeds()
        model.policy.set_training_mode(False)
        warmup = cuda_warmup(model)
        write_json(output / "configuration.json", {**metadata, "warmup": warmup,
                   "inherited_training_counters": counters, "resume_metadata": initial_metadata})
        checkpoint("initial")
        if args.validate_only:
            status = "validated_without_device_start"
        else:
            if stop_file.exists() or (root / "runs/STOP").exists():
                raise ExternalInterruption("stop_file_exists_before_start")
            backend.start()
            env.reset()  # Placeholder is never passed to the frozen critic.
            for number in range(args.episodes):
                if stop_file.exists() or (root / "runs/STOP").exists():
                    raise ExternalInterruption("diagnostic_user_stop")
                report = diagnose_episode(env, backend, policy_version=model.boundary_policy_version, kind=args.policy,
                    initial_none_seconds=args.initial_none_seconds, light_period=args.light_period, predict_value=value,
                    stationary_follow=args.opponent == "stationary",
                    log_action=lambda row: append_jsonl(output / "diagnostic_actions.jsonl", row),
                    stop_requested=lambda: stop_file.exists() or (root / "runs/STOP").exists())
                reports.append(report)
                append_jsonl(output / "diagnostic_episodes.jsonl", report)
                checkpoint(f"episode_{number + 1:04d}")
                print(json.dumps({"episode_completed": number + 1, "result": report}, ensure_ascii=False), flush=True)
            status = "bounded_diagnostic_complete"
    except BaseException as failure:
        status, error = "failed_or_interrupted", f"{type(failure).__name__}: {failure}"
    finally:
        # Do not create another partial checkpoint after a known disk/save
        # failure. Existing immutable recovery files remain the fallback.
        cleanup_errors = finish_run(env, lambda: None if save_failures else
                                    checkpoint("final" if error is None else "exception", check_resources=False))
        if cleanup_errors:
            status = "cleanup_or_save_failed"
        pending = None
        if backend.ledger.current is not None:
            identifier = backend.ledger.current.episode_id
            if not any(report["episode_id"] == identifier for report in reports):
                pending = summarize_episode(backend.ledger.transitions, identifier,
                    paired_receipt_complete=bool(getattr(backend, "_final_receipt_id", None)))
        write_json(output / "run_summary.json", {"run_id": run_id, "status": status, "error": error,
            "mode": "diagnostic-only", "policy": args.policy, "opponent": args.opponent,
            "opponent_version": metadata["opponent_version"], "wall_seconds": time.perf_counter() - began,
            "episodes_requested": args.episodes, "episodes_completed": len(reports), "episodes": reports,
            "unfinished_episode": pending, "optimizer_steps_this_run": 0, "effective_PPO_optimizer_samples_this_run": 0,
            "num_timesteps_initial": None if counters is None else counters[0],
            "num_timesteps_final": None if model is None else model.num_timesteps,
            "optimizer_updates_initial": None if counters is None else counters[1],
            "optimizer_updates_final": None if model is None else model._n_updates,
            "latest_recoverable_candidate": latest, "stop_file": str(stop_file), "warmup": warmup,
            "cleanup_errors": cleanup_errors, "checkpoint_failures": save_failures,
            "completed_diagnostics_are_not_RL_or_a_claim_of_D_skill": True})
    print(json.dumps({"status": status, "output": str(output), "error": error,
                      "latest_recoverable_candidate": latest}, ensure_ascii=False), flush=True)
    return int(error is not None or bool(cleanup_errors))


if __name__ == "__main__":
    raise SystemExit(main())
