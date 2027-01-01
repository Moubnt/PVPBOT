"""Offline A observation reconstruction and frozen input-dependency diagnosis.

prepare: read only recorded files, build actual ObservationRuntime vectors (CPU).
infer: explicit frozen forwards only, after a live sampling boundary is arranged.
No game/node imports, policy optimization, RNG restoration or environment start.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from pvpbot2.frame_data import FrameData
from pvpbot2.observation_runtime import CandidateBinding, ControlObservation, HistoryConfig, ObservationRuntime


SUPPORTED_LIVE_ENV = "e4580ba4e4610f746f20d7710a0b60ce6b3970b243ac2e83d425f4e17711a96b"
SUPPORTED_LIVE_ENV_V2 = "b95a11ad488d1ed34d47ea51feff4a47c6cbc169499469260651fe5e79fe7f61"
# Same _frame/actuator logging, with the subsequently added frozen A opponent.
SUPPORTED_LIVE_ENV_V2_CONTINUOUS = "600b80fbbaffb8e4a806e760ef0da4bb0411e1a3e32417b93d1ac2d5ba0feada"
ACTUATOR_V2 = "fixed_forward_roll_hold_v2"
ANIMATION_FIELDS = {"enemy_animation_changed", "enemy_same_id_restarted", "enemy_public_clock_match",
                    "enemy_animation_speed_known", "enemy_animation_speed_over_3"}


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_jsonl(path):
    with Path(path).open(encoding="utf8") as handle:
        for line in handle:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                # A running logger may have one partial last line. Requested
                # closed episodes must still be complete below.
                return


def control_from_row(row, last_tactic=None, last_action_at=None, *, primitive=None):
    state = row["input"]
    pending = {"space": "roll"}
    observed_pending = {pending.get(key, key) for key in state.get("pending", {})}
    # Match the production _frame call: state after the previous actual submit,
    # and the current row's local clock. Never use this row's future action.
    if (primitive is not None and primitive.get("started_at") is not None
            and primitive["started_at"] <= row["read_ended"] < primitive["deadline"]):
        observed_pending.add("roll")
    return ControlObservation(
        held_keys=frozenset({"light": "mouse_left", "heavy": "shift"}.get(key, key)
                            for key in state.get("held", [])), held_keys_observed=True,
        pending=frozenset(observed_pending),
        pending_observed=True, control_available=bool(state.get("enabled")), maintenance_active=False,
        last_tactic=last_tactic,
        last_action_age_s=None if last_action_at is None else row["read_ended"] - last_action_at)


def replay_actuator_configuration(run, config):
    """Require actual current-run metadata; never borrow a resume source's state."""
    revision = config["code_sha256"]["pvpbot2/live_env.py"]
    if revision == SUPPORTED_LIVE_ENV:
        return None, None
    if revision not in (SUPPORTED_LIVE_ENV_V2, SUPPORTED_LIVE_ENV_V2_CONTINUOUS):
        raise ValueError("Recorded LiveBackend adapter revision is not implemented by this replay")
    run = Path(run)
    candidates = [(run / "configuration.json", config)]
    for path in sorted((run / "candidates").glob("*/manifest.json")):
        metadata = json.loads(path.read_text(encoding="utf8")).get("manifest", {})
        if (metadata.get("run_id") == config["run_id"]
                and metadata.get("code_sha256", {}).get("pvpbot2/live_env.py") == revision):
            candidates.append((path, metadata))
    for path, metadata in candidates:
        actual = metadata.get("actual_live_configuration", {})
        actuator = actual.get("actuator", metadata.get("actuator"))
        if actuator is None:
            continue
        if (actuator.get("enabled") is not True or actuator.get("actuator_version") != ACTUATOR_V2
                or not isinstance(actuator.get("hold_s"), (int, float))
                or not math.isfinite(actuator["hold_s"]) or actuator["hold_s"] <= 0
                or not actuator.get("source_evidence")):
            raise ValueError("Unsupported or incomplete actual actuator configuration")
        if digest(ROOT / "pvpbot2/roll_primitive.py") != config["code_sha256"].get("pvpbot2/roll_primitive.py"):
            raise ValueError("Original pure primitive implementation unavailable")
        return actuator, {"path": str(path.resolve()), "sha256": digest(path)}
    raise ValueError("Missing current-run actual actuator metadata; no inferred defaults")


class EpisodePrimitiveReplay:
    """One episode's actual execution evidence, reset at a fresh baseline.

    consume() occurs only AFTER reconstructing the observation that selected
    that action. The last decision remains available for the terminal _frame;
    production clears it after that frame, so close_after_final() must follow
    final reconstruction. Maintenance/pause rows are never fed to this replay.
    """

    def __init__(self, actuator):
        self.configuration = actuator
        self.state = None
        self.last_event_id = None
        self._primitive = None
        if actuator is not None:
            from pvpbot2.roll_primitive import FixedForwardRollPrimitive
            self._primitive = FixedForwardRollPrimitive(hold_s=actuator["hold_s"],
                actuator_version=actuator["actuator_version"], source_evidence=actuator["source_evidence"])

    def consume(self, action, event):
        if self._primitive is None:
            return
        if event is None:
            raise ValueError("Missing actual actuator decision for " + action["action_id"])
        if (event.get("action_id") != action["action_id"]
                or event.get("actuator_version") != self.configuration["actuator_version"]
                or event.get("sampled_action") != action["sampled_action"]
                or event.get("actual_mask") != action["actual_mask"]
                or event.get("log_probability") != action["log_probability"]):
            raise ValueError("Actuator decision does not match original sample: " + action["action_id"])
        submitted = event.get("submitted_at")
        if (not isinstance(submitted, (int, float)) or not math.isfinite(submitted)
                or submitted < action["sampled_at"] or event.get("at", -math.inf) < submitted):
            raise ValueError("Invalid actual actuator decision time")
        direction, _sprint, tactic = action["sampled_action"]
        # Do not infer missing evidence from this deterministic helper. It is
        # used only to reject a logged chain inconsistent with its saved version.
        expected = self._primitive.resolve(direction, tactic, now=submitted).as_dict()
        if event.get("primitive") != expected:
            raise ValueError("Logged primitive decision is inconsistent with versioned execution")
        self.state = dict(event["primitive"])
        self.last_event_id = event["action_id"]

    def close_after_final(self):
        if self._primitive is not None:
            self._primitive.clear("replayed_pause_after_terminal_observation")
        self.state = self.last_event_id = None


def selected_execution_events(run, selected):
    """Read mode evidence even when interruption prevented evaluations/*.json."""
    decisions, kinds = {}, {}
    selected_hash = hashlib.sha256()
    mode = None
    path = Path(run) / "events.jsonl"
    if not path.exists():
        return decisions, kinds, selected_hash.hexdigest()
    with path.open("rb") as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                break
            kind = event.get("event")
            if kind == "execution_mode":
                mode = event.get("policy_kind", "model" if event.get("mode") in ("train", "training") else None)
            elif kind == "episode_started" and event.get("episode_id") in selected:
                if mode is not None:
                    kinds[event["episode_id"]] = mode
            elif kind == "actuator_decision":
                action_id = event.get("action_id", "")
                if action_id.rsplit(":", 1)[0] in selected:
                    if action_id in decisions:
                        raise ValueError("Duplicate actuator decision: " + action_id)
                    decisions[action_id] = event
                    selected_hash.update(line)
    return decisions, kinds, selected_hash.hexdigest()


def update_last_request(action, last_tactic, last_action_at):
    tactic = action["sampled_action"][2]
    if tactic:
        return ("none", "roll", "light", "heavy")[tactic], action["sampled_at"]
    return last_tactic, last_action_at


def enemy_columns(schema):
    return [index for index, name in enumerate(schema["short_names"])
            if name.startswith("enemy_frame_") or name in ANIMATION_FIELDS]


def fixed_trial_permutation(records, seed):
    """A different deterministic derangement per episode; no cross-episode donors."""
    groups = defaultdict(list)
    for index, record in enumerate(records):
        groups[record["episode_id"]].append(index)
    donors = np.arange(len(records), dtype=np.int64)
    for episode, indices in groups.items():
        salt = int.from_bytes(hashlib.sha256(episode.encode()).digest()[:8], "little")
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), salt]))
        shuffled = rng.permutation(indices)
        if len(shuffled) > 1:
            donors[shuffled] = np.roll(shuffled, 1)
    return donors


def permute_enemy_history(observations, history_sources, schema, donors):
    """Permute only encoded enemy animation/table features at history source times.

    One source time has one donor throughout all later histories. Actual history
    padding/ages, own state, opponent HP/stamina/buffs, geometry, control and own
    candidates stay byte-identical. The shuffled semantic sequence is not a
    physical trajectory, can use later diagnostic observations, and is never
    supplied to a live policy. This tests sensitivity, not real performance.
    """
    count, width = schema["short_shape"]
    columns = np.asarray(enemy_columns(schema), dtype=np.int64)
    result = observations.copy()
    original_short = observations[:, :count * width].reshape((-1, count, width))
    changed_short = result[:, :count * width].reshape((-1, count, width))
    present = history_sources >= 0
    for row in range(len(result)):
        positions = np.flatnonzero(present[row])
        source = history_sources[row, positions]
        changed_short[row][np.ix_(positions, columns)] = original_short[donors[source], -1][:, columns]
    return result


def classify_phases(records, frames):
    by_episode = defaultdict(list)
    for record in records:
        by_episode[record["episode_id"]].append(record)
    for episode in by_episode.values():
        first_attack = next((record["sampled_at"] for record in episode if record["enemy_animation"] == 27032000), None)
        for record in episode:
            identifier, phase = record["enemy_animation"], record["enemy_phase_s"]
            if first_attack is None:
                label = "no_attack_observed"
            elif record["sampled_at"] < first_attack:
                label = "before_attack"
            elif identifier == 27033900:
                label = "small_bounce"
            elif identifier != 27032000:
                label = "after_attack_or_interrupt"
            elif phase is None or not record["enemy_phase_valid"]:
                label = "unknown_attack_phase"
            else:
                windows = frames.describe(27032000, None)["attack_windows"]
                start = min(window["start_seconds"] for window in windows)
                end = max(window["end_seconds"] for window in windows)
                label = ("windup" if phase < start - .15 else "pre_hit_150ms" if phase < start
                         else "active_attack" if phase <= end else "recovery")
            record["phase_group"] = label


def prepare(run, output, *, first_episode=1, last_episode=20, policy_version=4, seed=51317):
    run, output = Path(run).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = json.loads((run / "configuration.json").read_text(encoding="utf8"))
    if config["stage"] != "A_roll":
        raise ValueError("Only recorded A_roll LiveBackend schema is supported")
    actuator, actuator_metadata_source = replay_actuator_configuration(run, config)
    for name in ("pvpbot2/observation_runtime.py", "pvpbot2/frame_data.py"):
        if digest(ROOT / name) != config["code_sha256"][name]:
            raise ValueError("Original observation implementation unavailable: " + name)
    schema = config["fixed_normalization"]["schema"]
    episodes = list(read_jsonl(run / "episodes.jsonl"))[first_episode - 1:last_episode]
    if first_episode < 1 or len(episodes) != last_episode - first_episode + 1:
        raise ValueError("Requested closed episode range is incomplete")
    if any(episode["policy_version"] != policy_version for episode in episodes):
        raise ValueError("Requested range mixes policy versions")
    selected = {episode["episode_id"] for episode in episodes}
    actuator_events, evaluation_kinds, actuator_events_hash = selected_execution_events(run, selected)
    for path in (run / "evaluations").glob("*.json"):
        for result in json.loads(path.read_text(encoding="utf8")).get("results", []):
            for row in result.get("rows", []):
                previous = evaluation_kinds.get(row["episode_id"])
                if previous is not None and previous != result["policy_kind"]:
                    raise ValueError("Conflicting recorded policy-kind evidence")
                evaluation_kinds[row["episode_id"]] = result["policy_kind"]
    if actuator is not None and any(episode not in evaluation_kinds for episode in selected):
        raise ValueError("Missing policy-kind evidence for a v2 trial")
    if any(evaluation_kinds.get(episode, "model") != "model" for episode in selected):
        raise ValueError("Original sampled baseline probabilities are not model log probabilities")
    transitions = defaultdict(list)
    baselines = {}
    source_hash = hashlib.sha256()
    for line in (run / "transitions.jsonl").open("rb"):
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            break
        episode = value.get("before", value.get("frame", {})).get("episode_id")
        if episode in selected:
            source_hash.update(line)
            if value.get("event") == "episode_baseline":
                baselines[episode] = value["frame"]
            elif value.get("event") == "transition":
                transitions[episode].append(value)
        if len(transitions[episodes[-1]["episode_id"]]) == episodes[-1]["steps"]:
            break
    sequences = {int(frame["sample_id"].rsplit(":", 1)[1]) for episode in transitions.values()
                 for transition in episode for frame in (transition["before"], transition["after"])}
    samples, raw_hash = {}, hashlib.sha256()
    for line in (run / "learner/samples.jsonl").open("rb"):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            break
        if row["sequence"] in sequences:
            samples[row["sequence"]] = row
            raw_hash.update(line)
        if sequences and row["sequence"] >= max(sequences):
            break
    if samples.keys() != sequences:
        raise ValueError("Missing exact raw observations for sampled frames")
    frames = FrameData.load()
    if frames.manifest["catalog"]["sha256"] != schema["frame_catalog_sha256"]:
        raise ValueError("Recorded frame-table snapshot is unavailable")
    bindings = {"roll": CandidateBinding(27110, True, (10000000,), evidence="runs/p0/roll_001"),
                "light": CandidateBinding(27032000, True, (10000000,), evidence="runs/p0/light_001")}
    observations, histories, records, final_controls = [], [], [], []
    for episode in episodes:
        identifier = episode["episode_id"]
        items = transitions[identifier]
        if len(items) != episode["steps"] or items[0]["before"] != baselines.get(identifier):
            raise ValueError("Incomplete baseline or transition sequence: " + identifier)
        observer = ObservationRuntime(frames, HistoryConfig(**schema["config"]))
        observer.reset("fresh_trial")
        previous_after = None
        last_tactic = last_action_at = None
        primitive_replay = EpisodePrimitiveReplay(actuator)
        source_times = []
        for step, item in enumerate(items):
            before, action = item["before"], item["action"]
            if (not item["trainable"] or action["policy_version"] != policy_version
                    or action["from_sample_id"] != before["sample_id"]
                    or (previous_after is not None and previous_after != before)):
                raise ValueError("Broken original trajectory: " + item["transition_id"])
            row = samples[int(before["sample_id"].rsplit(":", 1)[1])]
            if row["read_ended"] != before["sampled_at"]:
                raise ValueError("Sample time mismatch")
            control = control_from_row(row, last_tactic, last_action_at, primitive=primitive_replay.state)
            current = observer.build(row["slots"], now=row["read_ended"], control=control, candidates=bindings)
            if not current.valid or current.external_interrupt or observer.schema_manifest()["sha256"] != schema["sha256"]:
                raise ValueError("Original observation is invalid or schema mismatched")
            observations.append(np.asarray(current.policy_vector(), dtype=np.float32))
            source_times.append((row["read_ended"], len(records)))
            actual_sources = [index for stamp, index in source_times[-schema["short_shape"][0]:]
                              if row["read_ended"] - stamp <= schema["config"]["short_seconds"] + 1e-6]
            histories.append([-1] * (schema["short_shape"][0] - len(actual_sources)) + actual_sources)
            enemy = row["slots"][1]
            records.append({"episode_id": identifier, "step": step, "sequence": row["sequence"],
                "sampled_at": row["read_ended"], "transition_id": item["transition_id"],
                "policy_version": policy_version, "original_log_probability": action["log_probability"],
                "original_value": action["value_estimate"], "sampled_action": action["sampled_action"],
                "actual_mask": action["actual_mask"], "control": asdict(control),
                "enemy_animation": enemy.get("animation_internal_id"),
                "enemy_phase_s": enemy.get("animation_elapsed_seconds"),
                "enemy_phase_valid": current.diagnostics["actors"][1]["phase_valid"],
                "reward": item["reward"], "done": item["terminated"] or item["truncated"],
                "raw_damage_taken": sum(event["amount"] for event in item["hp_events"]
                    if event["actor"] == "self" and event["kind"] == "damage" and event["scope"] == "combat")})
            if actuator is not None:
                records[-1]["primitive_state_source_action_id"] = primitive_replay.last_event_id
                records[-1]["primitive_state"] = primitive_replay.state
            primitive_replay.consume(action, actuator_events.get(action["action_id"]))
            last_tactic, last_action_at = update_last_request(action, last_tactic, last_action_at)
            previous_after = item["after"]
        # Production also builds its final observation before closing. It is
        # checked here but never inferred or mixed into another trial history.
        final_row = samples[int(previous_after["sample_id"].rsplit(":", 1)[1])]
        final_control = control_from_row(final_row, last_tactic, last_action_at, primitive=primitive_replay.state)
        final = observer.build(final_row["slots"], now=final_row["read_ended"], candidates=bindings,
                               control=final_control)
        if not final.valid or final.external_interrupt:
            raise ValueError("Invalid recorded final observation")
        if actuator is not None:
            final_controls.append(dict(episode_id=identifier, sequence=final_row["sequence"],
                control=asdict(final_control), primitive_state=primitive_replay.state,
                primitive_state_source_action_id=primitive_replay.last_event_id,
                semantics="terminal_frame_before_pause_clear"))
        primitive_replay.close_after_final()
    observations = np.asarray(observations, dtype=np.float32)
    histories = np.asarray(histories, dtype=np.int64)
    classify_phases(records, frames)
    donors = fixed_trial_permutation(records, seed)
    permuted = permute_enemy_history(observations, histories, schema, donors)
    np.savez_compressed(output / "observations.npz", original=observations, permuted=permuted,
                        history_sources=histories, donor=donors,
                        mask=np.asarray([record["actual_mask"] for record in records], dtype=bool),
                        action=np.asarray([record["sampled_action"] for record in records], dtype=np.int64))
    metadata = {"kind": "prepared_unvalidated_observation_reconstruction", "log_probability_validated": False,
        "run": str(run), "episode_range": [first_episode, last_episode], "policy_version": policy_version,
        "schema": schema, "samples": len(records), "permutation_seed": seed,
        "enemy_columns": [schema["short_names"][i] for i in enemy_columns(schema)],
        "permutation_scope": "one fixed within-trial source-time permutation applied to enemy animation/table history only",
        "nonphysical_diagnostic_may_contain_later_donor_information_never_live": True,
        "source_selected_transitions_sha256": source_hash.hexdigest(),
        "source_selected_raw_rows_sha256": raw_hash.hexdigest(),
        "source_configuration_sha256": digest(run / "configuration.json"),
        "observations_sha256": digest(output / "observations.npz"), "episodes": episodes,
        "records": records, "script_sha256": digest(__file__)}
    if actuator is not None:
        metadata.update(actuator=actuator, actuator_metadata_source=actuator_metadata_source,
            source_selected_actuator_events_sha256=actuator_events_hash,
            primitive_replay="actual_prior_action_decision_with_row_time; fresh_trial_reset; terminal_before_clear",
            final_controls=final_controls)
    (output / "prepared.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2,
        default=lambda value: sorted(value) if isinstance(value, frozenset) else str(value)), encoding="utf8")
    return {"samples": len(records), "output": str(output), "GPU_forward_executed": False,
            "log_probability_validated": False}


def verify_checkpoint(path, schema, expected_version=None):
    path = Path(path).resolve()
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf8"))
    for name, expected in manifest["files"].items():
        source = (path / name).resolve()
        if source.parent != path or digest(source) != expected:
            raise ValueError("Checkpoint file integrity mismatch")
    normalizer = manifest["normalization"]
    if normalizer["kind"] != "fixed" or normalizer["config"]["schema"]["sha256"] != schema["sha256"]:
        raise ValueError("Only matching fixed normalization/schema is implemented")
    version = manifest["manifest"]["policy_version"]
    if expected_version is not None and version != expected_version:
        raise ValueError("Checkpoint does not match recorded policy version")
    return manifest


def summarize_probabilities(records, original, permuted, masks):
    groups = defaultdict(list)
    for index, record in enumerate(records):
        if masks[index, 12] and masks[index, 13]:
            groups[(record["episode_id"], record["phase_group"])].append(index)
    trials = []
    for (episode, phase), indices in groups.items():
        a, b = original[indices], permuted[indices]
        trials.append({"episode_id": episode, "phase": phase, "decisions": len(indices),
                       "original_roll_probability": float(a.mean()), "permuted_roll_probability": float(b.mean()),
                       "mean_absolute_change": float(np.abs(a - b).mean()), "signed_change": float((b - a).mean())})
    phases = []
    for phase in sorted({trial["phase"] for trial in trials}):
        subset = [trial for trial in trials if trial["phase"] == phase]
        phases.append({"phase": phase, "independent_trials": len(subset),
                       **{key: float(np.mean([trial[key] for trial in subset])) for key in
                          ("original_roll_probability", "permuted_roll_probability", "mean_absolute_change", "signed_change")}})
    return {"phase_means_over_trials_not_independent_frames": phases, "per_trial": trials,
            "forced_none_decisions_excluded_from_probability_summary": int((~(masks[:, 12] & masks[:, 13])).sum())}


def infer(prepared, output, *, reference, comparisons=(), device="cuda", batch_size=1, tolerance=3e-5):
    # Imports and CUDA initialization only occur in this explicit subcommand.
    import torch
    from sb3_contrib import MaskablePPO
    prepared, output = Path(prepared).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    info = json.loads((prepared / "prepared.json").read_text(encoding="utf8"))
    if digest(prepared / "observations.npz") != info["observations_sha256"]:
        raise ValueError("Prepared input changed")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Requested GPU unavailable; no implicit CPU fallback")
    torch.set_num_threads(1)
    data = np.load(prepared / "observations.npz", allow_pickle=False)
    records, masks, actions = info["records"], data["mask"], data["action"]
    output_arrays = {}
    results = []
    entries = [("reference", reference), *comparisons]
    for label, checkpoint in entries:
        manifest = verify_checkpoint(checkpoint, info["schema"], info["policy_version"] if label == "reference" else None)
        # No environment, optimizer update, RNG restore or model save. Loading
        # the native checkpoint preserves the actual policy class/activation.
        model = MaskablePPO.load(Path(checkpoint) / "model.zip", device=device, env=None, force_reset=True)
        policy = model.policy
        policy.set_training_mode(False)
        for parameter in policy.parameters():
            parameter.requires_grad_(False)

        def forward(observations):
            values, logs, rolls = [], [], []
            with torch.inference_mode():
                for begin in range(0, len(observations), batch_size):
                    end = min(begin + batch_size, len(observations))
                    obs = torch.as_tensor(observations[begin:end], device=device)
                    act = torch.as_tensor(actions[begin:end], device=device)
                    value, logp, _ = policy.evaluate_actions(obs, act, action_masks=masks[begin:end])
                    distribution = policy.get_distribution(obs, action_masks=masks[begin:end])
                    rolls.extend(distribution.distributions[2].probs[:, 1].cpu().tolist())
                    logs.extend(logp.cpu().tolist())
                    values.extend(value.flatten().cpu().tolist())
            return np.asarray(values), np.asarray(logs), np.asarray(rolls)

        values, logs, probabilities = forward(data["original"])
        validation = None
        if label == "reference":
            log_error = np.abs(logs - np.asarray([row["original_log_probability"] for row in records]))
            value_error = np.abs(values - np.asarray([row["original_value"] for row in records]))
            validation = {"passed": bool(max(log_error.max(), value_error.max()) <= tolerance),
                "tolerance_absolute": tolerance, "batch_size": batch_size,
                "max_log_probability_error": float(log_error.max()), "max_value_error": float(value_error.max()),
                "mismatches": [{"sequence": records[index]["sequence"], "episode_id": records[index]["episode_id"],
                                "log_probability_error": float(log_error[index]), "value_error": float(value_error[index])}
                               for index in np.flatnonzero((log_error > tolerance) | (value_error > tolerance))[:30]]}
            (output / "reconstruction_validation.json").write_text(json.dumps(validation, indent=2), encoding="utf8")
            if not validation["passed"]:
                (output / "FAILED_NO_DEPENDENCY_CONCLUSION.txt").write_text(
                    "Original log probability/value do not match. No permutation inference or dependency conclusion. "
                    "Check exact frame selection, row input, last request timing, candidates, code/schema and checkpoint.\n", encoding="utf8")
                return {"status": "reconstruction_mismatch", "validation": validation}
        _, _, shuffled_probabilities = forward(data["permuted"])
        output_arrays[label + "_value"] = values
        output_arrays[label + "_log_probability"] = logs
        output_arrays[label + "_roll_probability"] = probabilities
        output_arrays[label + "_permuted_roll_probability"] = shuffled_probabilities
        results.append({"label": label, "checkpoint": str(Path(checkpoint).resolve()),
            "checkpoint_manifest_sha256": digest(Path(checkpoint) / "manifest.json"),
            "policy_version": manifest["manifest"]["policy_version"], "original_log_match": validation,
            **summarize_probabilities(records, probabilities, shuffled_probabilities, masks)})
        del model, policy
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    np.savez_compressed(output / "frozen_forward.npz", **output_arrays)
    result = {"kind": "frozen_input_dependency_diagnostic_not_live_score", "prepared": str(prepared),
              "device": device, "no_SGD": True, "actual_game_samples": 0,
              "original_observation_reconstruction_validated": True, "results": results,
              "limitations": ["Permutation can create physically inconsistent and future-containing semantic histories; never live input.",
                "Sensitivity does not prove causal reading of attacks or real avoidance performance.",
                "A compared checkpoint is evaluated on the reference trajectory; its own logged replay requires a separate prepare/reference audit.",
                "Phase summaries weight recorded episode segments equally; segments may share a physical life and are not automatically independent. Legacy independent_trials keys count segments only."]}
    (output / "dependency.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    lines = ["# 翻滚输入依赖离线诊断", "", "原日志 log probability 与 value 已通过参考模型重建核验；没有训练或实机采样。",
             "本结果只表示冻结模型对敌动画／帧表历史的输入敏感性，不是实机成绩，也不证明因果看滚。", "",
             "| 模型 | 阶段 | 记录片段数 | 原滚概率 | 置换后概率 | 平均绝对变化 |", "| --- | --- | --- | --- | --- | --- |"]
    for entry in results:
        for phase in entry["phase_means_over_trials_not_independent_frames"]:
            lines.append(f'| {entry["label"]} / v{entry["policy_version"]} | {phase["phase"]} | '
                f'{phase["independent_trials"]} | {phase["original_roll_probability"]:.6f} | '
                f'{phase["permuted_roll_probability"]:.6f} | {phase["mean_absolute_change"]:.6f} |')
    lines += ["", "只统计 None 和滚同时可选的决策，先每片段求均值再跨片段平均；强制 None 数量另存 JSON。片段可能属于同一物理生命，不能自动当作独立样本；JSON 的旧 independent_trials 字段只计片段数。",
              "固定置换来自同试次，历史时间映射一致，但可能包含后来观察及不符合物理过程的语义组合；从未送入实机。",
              "比较模型使用参考轨迹；若需证明比较模型自身日志也能重建，需对其自己的记录另跑一次 reference 审计。",
              "逐试次结果、原模型验证误差、版本与文件哈希见 dependency.json；逐决策概率、值、log probability 见 frozen_forward.npz。"]
    (output / "报告.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    return {"status": "validated_diagnostic_complete", "output": str(output), "models": len(results)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--run", required=True, type=Path)
    prep.add_argument("--output", required=True, type=Path)
    prep.add_argument("--first-episode", type=int, default=1)
    prep.add_argument("--last-episode", type=int, default=20)
    prep.add_argument("--policy-version", type=int, default=4)
    prep.add_argument("--seed", type=int, default=51317)
    frozen = commands.add_parser("infer")
    frozen.add_argument("--prepared", required=True, type=Path)
    frozen.add_argument("--output", required=True, type=Path)
    frozen.add_argument("--reference", required=True, type=Path)
    frozen.add_argument("--compare", action="append", default=[], help="label=checkpoint_directory")
    frozen.add_argument("--device", choices=("cpu", "cuda", "cuda:0"), default="cuda")
    frozen.add_argument("--batch-size", type=int, default=1)
    frozen.add_argument("--tolerance", type=float, default=3e-5)
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare(args.run, args.output, first_episode=args.first_episode, last_episode=args.last_episode,
                         policy_version=args.policy_version, seed=args.seed)
    else:
        if args.batch_size < 1 or not 0 < args.tolerance <= .001:
            parser.error("batch size must be positive; absolute tolerance in (0,.001]")
        pairs = [item.split("=", 1) for item in args.compare]
        if any(len(pair) != 2 or not pair[0] or pair[0] == "reference" for pair in pairs):
            parser.error("--compare requires a distinct nonempty label=path")
        if len({pair[0] for pair in pairs}) != len(pairs):
            parser.error("duplicate comparison label")
        result = infer(args.prepared, args.output, reference=args.reference, comparisons=pairs,
                       device=args.device, batch_size=args.batch_size, tolerance=args.tolerance)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
