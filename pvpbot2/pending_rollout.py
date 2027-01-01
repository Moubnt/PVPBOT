"""Offline, immutable complete-D-episode shards awaiting their FIRST PPO update.

No model construction, policy inference, GAE, optimizer, node or input access.
Saved native policy/Adam archives are fingerprinted as exact bytes; no pickle is
executed. This is deliberately limited to one interrupted, never-updated batch,
fixed observations and true death receipts. It does not restore an environment.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import uuid
import zipfile

import numpy as np

SCHEMA = "pvpbot2_pending_complete_death_rollout_v1"
DIAGNOSTIC = "diagnostic_only_entire_batch_not_updated_do_not_replay"
ARRAY_KEYS = ("obs", "action", "reward", "raw_reward", "episode_start", "value", "log_prob", "mask")
STATE_FIELDS = frozenset(("state", "state_revision", "state_history", "consumer_id", "reservation_token",
    "completed_checkpoint", "completed_checkpoint_manifest_sha256"))
SEMANTIC_CONFIG_KEYS = ("stage", "environment_version", "maintenance_resource_version", "recovery_guard_version",
    "code_sha256", "fixed_normalization", "frame_data", "opponent_version", "policy_class", "policy_variant",
    "architecture_migration", "exploration_migration")
LIVE_SEMANTIC_KEYS = ("stage", "control_period_s", "scenario", "actuator", "game_semantics", "frame_data",
    "equipment", "D_execution", "terminal_coverage")


class PendingRolloutError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise PendingRolloutError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _lines(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _write_json(path, value):
    with Path(path).open("wb") as stream:
        stream.write(canonical(value))
        stream.flush()
        os.fsync(stream.fileno())


def _quiet(state):
    return (isinstance(state, dict) and state.get("enabled") is False and state.get("held") == []
            and state.get("pending") == {} and not state.get("fault_reason"))


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _payload_hash(manifest):
    return hashlib.sha256(canonical({k: v for k, v in manifest.items() if k not in STATE_FIELDS})).hexdigest()


def _authority_path(manifest):
    return Path(manifest["source_run"]).parent / ".pending_rollout_registry" / manifest["batch_id"]


def _bound_setting(value):
    return {":serialized:": value[":serialized:"]} if isinstance(value, dict) and ":serialized:" in value else value


def checkpoint_identity(checkpoint):
    """Verify an existing immutable checkpoint without unpickling a model/RNG."""
    checkpoint = Path(checkpoint).resolve()
    manifest = _json(checkpoint / "manifest.json")
    require(manifest.get("schema_version") == 1, "unsupported checkpoint schema")
    require(manifest.get("algorithm") == "pvpbot2.boundary_ppo.BoundaryMaskablePPO", "unsupported checkpoint algorithm")
    files = manifest.get("files", {})
    require({"model.zip", "rng.pkl", "extra_state.pkl"} <= set(files), "incomplete checkpoint")
    for name, expected in files.items():
        path = (checkpoint / name).resolve()
        require(path.parent == checkpoint and path.is_file() and sha256(path) == expected,
                "checkpoint file hash mismatch: " + name)
    with zipfile.ZipFile(checkpoint / "model.zip") as archive:
        require(len(archive.namelist()) == len(set(archive.namelist())), "duplicate model archive members")
        model_data = json.loads(archive.read("data"))
        policy = hashlib.sha256(archive.read("policy.pth")).hexdigest()
        adam = hashlib.sha256(archive.read("policy.optimizer.pth")).hexdigest()
    require(model_data.get("_optimizer_tainted") is False, "optimizer tainted or status absent")
    require(manifest.get("normalization", {}).get("kind") == "fixed", "fixed normalization required")
    require(model_data.get("num_timesteps") == manifest.get("num_timesteps")
            and model_data.get("_n_updates") == manifest.get("n_updates"), "checkpoint counters disagree")
    metadata = manifest.get("manifest", {})
    require(metadata.get("policy_version") == model_data.get("boundary_policy_version"), "policy identity mismatch")
    result = dict(policy_archive_sha256=policy, adam_archive_sha256=adam,
        normalization=manifest["normalization"], algorithm=manifest.get("algorithm"),
        policy_version=model_data["boundary_policy_version"], n_updates=model_data["_n_updates"],
        policy_class=metadata.get("policy_class"), policy_variant=metadata.get("policy_variant"),
        architecture_migration=metadata.get("architecture_migration"), exploration_migration=metadata.get("exploration_migration"),
        algorithm_parameters={key: _bound_setting(model_data.get(key)) for key in
            ("gamma", "gae_lambda", "normalize_advantage", "n_epochs", "batch_size", "ent_coef", "vf_coef", "max_grad_norm",
             "target_kl", "learning_rate", "lr_schedule", "clip_range", "clip_range_vf")})
    return result, manifest, model_data


def _observation_width(normalization):
    """Read the immutable fixed schema width; never assume an old prefix."""
    config = normalization.get("config") if isinstance(normalization, dict) else None
    require(isinstance(config, dict), "checkpoint fixed normalization config missing")
    schema = config.get("schema")
    if isinstance(schema, dict) and schema.get("flat_shape") and len(schema["flat_shape"]) == 1:
        width = schema["flat_shape"][0]
    else:
        width = config.get("dimensions")
    require(type(width) is int and width > 0, "checkpoint observation width is invalid")
    return width


def _receipt(episode_id, final, local_episodes, local_events, peer_events, run_id, final_quiet_pose_ids=(10000000,)):
    """Cross-link real local ledger + paired release + both completion receipts."""
    require(final["trainable"] and final["terminated"] is True and final["truncated"] is False
            and final["boundary_kind"] == "death" and not final["terminal_hp_incomplete"], "not a complete true death")
    proof = final.get("drain_proof")
    require(isinstance(proof, dict) and proof.get("proof_id") == final.get("drain_proof_id"), "missing ledger drain proof")
    frame = final["after"]
    require(proof.get("episode_id") == episode_id and proof.get("sample_id") == frame["sample_id"]
            and proof.get("observed_through") == frame["sampled_at"], "drain proof not owned by final sample")
    dead = {actor for actor, value in zip(("self", "enemy"), final["dead_latched"]) if value}
    require(dead and set(proof.get("death_complete_proofs", {})) == dead, "death instance completion missing")
    paired = proof.get("input_quiet_proofs", {})
    require(set(paired) == {"learner", "partner"} and all(isinstance(v, str) and v for v in paired.values()), "paired release proof missing")
    receipt_id = proof["proof_id"] + ":terminal_receipt"
    completed = [e for e in local_episodes if e.get("episode_id") == episode_id]
    closed = [e for e in local_events if e.get("event") == "episode_closed" and e.get("episode_id") == episode_id]
    evidence = [e for e in local_events if e.get("event") == "drain_proof_evidence" and e.get("proof_id") == proof["proof_id"]]
    require(len(completed) == len(closed) == len(evidence) == 1, "local completion/paired proof evidence absent or duplicated")
    for item in (completed[0], closed[0]):
        require(item.get("final_receipt_id") == receipt_id and item.get("drain_proof_id") == proof["proof_id"]
                and item.get("terminal") is True and item.get("ended_at") == frame["sampled_at"]
                and item.get("outcome") == final["outcome"], "local final receipt mismatch")
    require(closed[0].get("at", -1) >= frame["sampled_at"], "local completion precedes terminal")
    item = evidence[0]
    require(item.get("observation_ref") == frame["observation_ref"], "proof observation reference mismatch")
    local, peer = item.get("local_release", {}), item.get("peer_status", {})
    require(local.get("proof_id") == paired["learner"] and local.get("inputs_quiet") is True
            and _quiet(local.get("runtime")) and local.get("os_keys") == []
            and local.get("maintenance_inputs_permitted") is False and not local.get("maintenance_held")
            and _finite(local.get("at")) and 0 <= frame["sampled_at"] - local["at"] <= .1,
            "local release is not valid before terminal")
    require(peer.get("run_id") == run_id and peer.get("node_id") == "partner"
            and peer.get("phase") == "death_draining" and peer.get("require_terminal_receipt") is True
            and peer.get("death_complete") is True and peer.get("inputs_disabled") is True
            and peer.get("maintenance_disabled") is True and _quiet(peer.get("runtime")) and peer.get("os_keys") == []
            and peer.get("drain_proof_id") == paired["partner"], "peer pre-close release/identity is invalid")
    require(_finite(item.get("peer_received_at")) and 0 <= frame["sampled_at"] - item["peer_received_at"] <= .75,
            "peer evidence was not received before final learner sample")
    round_id = peer.get("round_id")
    require(episode_id == f"{run_id}:D_pvp:{round_id}", "peer round does not match episode")
    remote = peer.get("latest_observation", {})
    require(type(peer.get("latest_observation_sequence")) is int
            and remote.get("sequence") == peer["latest_observation_sequence"]
            and _finite(remote.get("read_ended")) and _finite(peer.get("updated_monotonic"))
            and 0 <= peer["updated_monotonic"] - remote["read_ended"] <= .1
            and len(remote.get("slots", [])) == 2, "peer final observation missing or stale")
    for slot in remote["slots"]:
        require(slot.get("valid") is True and slot.get("animation_clock_observed") is True
                and all(slot.get(k) in final_quiet_pose_ids for k in ("animation_a", "animation_b", "animation_internal_id"))
                and _finite(slot.get("sample_ended")) and 0 <= remote["read_ended"]-slot["sample_ended"] <= .1
                and _finite(slot.get("animation_elapsed_seconds")) and _finite(slot.get("animation_duration_seconds"))
                and 0 <= slot["animation_elapsed_seconds"] < slot["animation_duration_seconds"], "peer not currently joint idle")
    require(peer.get("terminal", {}).get("kind") == "death"
            and {("enemy", "self")[i] for i in peer["terminal"].get("dead_slots", []) if type(i) is int and i in (0, 1)} == dead,
            "peer death set differs from learner original-life proof")
    acknowledgements = [e for e in peer_events if e.get("event") == "round_closed"
                        and e.get("run_id") == run_id and e.get("node_id") == "partner"
                        and e.get("round_id") == round_id]
    require(len(acknowledgements) == 1, "peer final receipt absent or duplicated")
    ack = acknowledgements[0]
    require(ack.get("final_receipt_id") == receipt_id and ack.get("drain_proof_id") == paired["partner"]
            and type(ack.get("observation_sequence")) is int
            and ack["observation_sequence"] >= peer.get("latest_observation_sequence", float("inf"))
            and type(ack.get("command_seq")) is int and ack["command_seq"] > peer.get("last_processed_seq", float("inf"))
            and _finite(ack.get("monotonic")) and ack["monotonic"] >= peer.get("updated_monotonic", float("inf")),
            "peer final receipt is stale or unrelated")
    return dict(episode_id=episode_id, final_sample_id=frame["sample_id"], receipt_id=receipt_id,
        local_completion=closed[0], peer_completion=ack, drain_proof=proof, drain_evidence=item)


def _final_quiet_pose_ids(saved_manifest):
    coverage = saved_manifest.get("manifest", {}).get("actual_live_configuration", {}).get("terminal_coverage")
    if coverage is None:
        return (10000000,)
    require(isinstance(coverage, dict) and coverage.get("final_quiet_pose_version")
            and isinstance(coverage.get("final_quiet_pose_ids"), list), "source terminal quiet-pose configuration is invalid")
    ids = tuple(coverage["final_quiet_pose_ids"])
    require(ids and all(type(value) is int and value >= 0 for value in ids) and len(set(ids)) == len(ids),
            "source terminal quiet-pose ids are invalid")
    return ids


def _first_batch_after_evaluation_provenance(batch, audit, interruption, before_manifest,
                                            saved_manifest, identity, events):
    """Bind the first native collection after closed frozen episodes, not their data."""
    require(batch.get("batch") == 1, "initial evaluation path only supports first batch")
    recent = batch.get("recent_collector_events", [])
    starts = [e for e in recent if e.get("event") == "collection_begin"]
    ends = [e for e in recent if e.get("event") == "rollout_interrupted"]
    require(len(starts) == len(ends) == 1, "selected first collection lacks unique collector boundary")
    begin, end = starts[0], ends[0]
    save = before_manifest.get("manifest", {}).get("resources_at_save", {})
    require(Path(end.get("evidence", "")).resolve() == interruption
            and _finite(begin.get("at")) and _finite(end.get("at"))
            and _finite(save.get("sampled_at")) and save["sampled_at"] <= begin["at"] < end["at"]
            and begin.get("num_timesteps") == before_manifest["num_timesteps"]
            and begin.get("policy_version") == end.get("policy_version") == identity["policy_version"]
            and end.get("num_timesteps") == saved_manifest["num_timesteps"]
            and end.get("trusted_transitions") == audit["trusted_transitions"]
            and end.get("last_trusted_sample_id") == audit.get("last_trusted_sample_id")
            and end.get("training_disposition") == DIAGNOSTIC,
            "first collector boundary counters/identity mismatch")
    require(not any(e.get("event") in ("native_optimizer_begin", "native_optimizer_end") for e in recent),
            "optimizer event in first collection")
    modes = [e for e in events if e.get("event") == "execution_mode"]
    require(len(modes) >= 2 and all(_finite(e.get("at")) for e in modes)
            and all(a["at"] < b["at"] for a, b in zip(modes, modes[1:]))
            and all(e.get("mode") == "evaluation" for e in modes[:-1])
            and modes[-1].get("mode") == "training" and modes[-1].get("batch") == 1
            and modes[-1]["at"] <= begin["at"]
            and all(e.get("policy_version") == identity["policy_version"] for e in modes),
            "first collection needs explicit evaluation-to-training ownership without later mode change")
    training = modes[-1]
    starts_by_id, excluded, selected = {}, [], []
    for event in events:
        if event.get("event") != "episode_started":
            continue
        eid, at = event.get("episode_id"), event.get("at")
        require(isinstance(eid, str) and eid not in starts_by_id and _finite(at)
                and modes[0]["at"] <= at <= end["at"]
                and event.get("policy_version") == identity["policy_version"],
                "ambiguous episode execution ownership")
        starts_by_id[eid] = event
        if at < training["at"]:
            closed = [e for e in events if e.get("event") == "episode_closed" and e.get("episode_id") == eid]
            require(len(closed) == 1 and closed[0].get("terminal") is True
                    and _finite(closed[0].get("at")) and at < closed[0]["at"] <= training["at"],
                    "frozen episode not closed before training collection")
            excluded.append(eid)
        else:
            require(begin["at"] <= at, "training episode began before native collection")
            selected.append(eid)
    require(excluded and selected, "missing explicit frozen/training episode ownership")
    return (begin["at"], end["at"]), dict(
        rule="first_native_collection_after_closed_frozen_evaluation_v1",
        collection_begin=begin, collection_end=end, training_execution_mode=training,
        excluded_frozen_episode_ids=excluded, training_episode_ids=selected,
        initial_policy_adam_normalization_unchanged=True,
        evaluation_samples_admitted=False)


def seal_pending_rollout(source_run, output, *, peer_events, audit_diagnostic_conversion=False,
                         interruption_dir=None, checkpoint=None, pre_batch_checkpoint=None):
    """Create a NEW pending artifact; source diagnostics/checkpoints never change."""
    run, output, peer_path = Path(source_run).resolve(), Path(output).resolve(), Path(peer_events).resolve()
    require(audit_diagnostic_conversion is True, "explicit diagnostic conversion audit is required")
    require(not output.exists(), "output must be a new artifact")
    config = _json(run / "configuration.json")
    summary = _json(run / "run_summary.json")
    require(config.get("stage") == "D_pvp" and config.get("mode") == "train", "only D training collection may be sealed")
    skip_initial_evaluation = config.get("arguments", {}).get("skip_initial_evaluation")
    require(type(skip_initial_evaluation) is bool, "initial frozen evaluation provenance flag missing")
    candidates = list((run / "interruptions").glob("*/interruption.json"))
    if interruption_dir is None:
        require(len(candidates) == 1, "select exactly one interrupted batch explicitly")
        interruption = candidates[0].parent
    else:
        interruption = Path(interruption_dir).resolve()
        require(interruption.parent == run / "interruptions", "interruption must belong to source run")
    audit = _json(interruption / "interruption.json")
    require(audit.get("training_disposition") == DIAGNOSTIC, "unsupported source training disposition")
    batches = summary.get("training_batches", [])
    require(bool(batches), "source batch missing")
    batch = batches[-1]
    require(skip_initial_evaluation or len(batches) == 1,
            "later batch after initial evaluation remains unsupported")
    require(batch.get("rollout", {}).get("optimizer_completed") is False
            and batch.get("native_train_metrics") is None
            and batch.get("rollout", {}).get("status") == "interrupted", "source optimizer ran or its status is ambiguous")
    initial_path = run / "candidates/0001_initial"
    checkpoint = Path(checkpoint or summary.get("latest_recoverable_candidate", "")).resolve()
    require(checkpoint.parent == run / "candidates" and checkpoint != initial_path, "interrupted checkpoint must belong to run")
    initial_id, initial_manifest, _ = checkpoint_identity(initial_path)
    before_path = Path(pre_batch_checkpoint).resolve() if pre_batch_checkpoint is not None else initial_path
    require(before_path.parent == run / "candidates" and before_path != checkpoint, "pre-batch checkpoint must belong to run")
    before_id, before_manifest, _ = checkpoint_identity(before_path)
    identity, saved_manifest, model_data = checkpoint_identity(checkpoint)
    require(identity == before_id, "policy/Adam/normalization changed during supposedly unoptimized collection")
    require(identity["policy_version"] == audit.get("policy_version"), "batch policy version mismatch")
    require(saved_manifest["num_timesteps"] - before_manifest["num_timesteps"] == audit.get("trusted_transitions")
            == batch.get("sampled_steps") == batch["rollout"].get("actual_steps"), "sample counters disagree")
    collection_range = None
    collection_provenance = None
    if len(batches) == 1:
        require(before_path == initial_path, "first batch must use initial checkpoint")
    else:
        require(pre_batch_checkpoint is not None and before_path != initial_path,
                "later batch requires explicit pre-batch checkpoint")
        require([b.get("batch") for b in batches] == list(range(1, len(batches)+1)), "batch numbering ambiguous")
        require(all(b.get("rollout", {}).get("optimizer_completed") is True
                    and b.get("rollout", {}).get("status") == "complete_boundary"
                    and isinstance(b.get("native_train_metrics"), dict)
                    and type(b.get("sampled_steps")) is int and b["sampled_steps"] > 0
                    and b["sampled_steps"] == b["rollout"].get("actual_steps") for b in batches[:-1]),
                "earlier optimizer status is ambiguous")
        expected_before = initial_manifest["num_timesteps"] + sum(b["sampled_steps"] for b in batches[:-1])
        previous = batches[-2]
        save = before_manifest.get("manifest", {}).get("resources_at_save", {})
        require(before_manifest["num_timesteps"] == expected_before
                and before_id["policy_version"] == previous.get("policy_version")
                and before_id["n_updates"] == previous["native_train_metrics"].get("train/n_updates")
                and before_manifest["manifest"].get("run_id") == config["run_id"]
                and save.get("label") == f"batch_{len(batches)-1:04d}"
                and save.get("completed_batches") == len(batches)-1, "checkpoint is not the immediate pre-batch save")
        recent = batch.get("recent_collector_events", [])
        stops = [e for e in recent if e.get("event") == "rollout_interrupted"
                 and Path(e.get("evidence", "")).resolve() == interruption]
        starts = [e for e in recent if e.get("event") == "collection_begin"
                  and e.get("num_timesteps") == expected_before and e.get("policy_version") == identity["policy_version"]]
        require(len(starts) == len(stops) == 1, "selected interruption lacks unique collector boundary")
        begin, end = starts[0], stops[0]
        require(_finite(begin.get("at")) and _finite(end.get("at"))
                and _finite(save.get("sampled_at")) and save["sampled_at"] <= begin["at"] < end["at"]
                and end.get("policy_version") == identity["policy_version"]
                and end.get("num_timesteps") == saved_manifest["num_timesteps"]
                and end.get("trusted_transitions") == audit["trusted_transitions"]
                and end.get("last_trusted_sample_id") == audit.get("last_trusted_sample_id")
                and end.get("training_disposition") == DIAGNOSTIC,
                "collector boundary counters/identity mismatch")
        require(not any(e.get("event") in ("native_optimizer_begin", "native_optimizer_end")
                        and (not _finite(e.get("at")) or e["at"] >= begin["at"]) for e in recent),
                "optimizer event during selected collection")
        collection_range = (begin["at"], end["at"])
    require(saved_manifest.get("resume_boundary") == "new_episode_required", "fresh episode checkpoint required")
    raw_transitions = _lines(run / "transitions.jsonl")
    baseline_rows = [r for r in raw_transitions if r.get("event") == "episode_baseline"]
    baselines = {r["frame"]["episode_id"]: r for r in baseline_rows}
    require(len(baselines) == len(baseline_rows), "duplicate episode baseline")
    transitions = [r for r in raw_transitions if r.get("event") == "transition"]
    by_after = {r["after"]["sample_id"]: r for r in transitions}
    require(len(by_after) == len(transitions), "duplicate trajectory sample")
    events, episodes, peer_log = _lines(run / "events.jsonl"), _lines(run / "episodes.jsonl"), _lines(peer_path)
    if not skip_initial_evaluation:
        collection_range, collection_provenance = _first_batch_after_evaluation_provenance(
            batch, audit, interruption, before_manifest, saved_manifest, identity, events)
    require(not any(e.get("event") in ("native_optimizer_begin", "native_optimizer_end", "GPU_update_begin", "GPU_update_complete")
                    and (not skip_initial_evaluation or collection_range is None
                         or not _finite(e.get("at")) or e["at"] >= collection_range[0])
                    for e in events), "optimizer event present in selected batch")
    infos = audit.get("transitions", [])
    require(len(infos) == audit["trusted_transitions"] > 0, "batch info length mismatch")
    require(len({info.get("sample_id") for info in infos}) == len(infos), "duplicate collector sample")
    with np.load(interruption / "trusted_prefix.npz", allow_pickle=False) as raw:
        require(set(ARRAY_KEYS) <= set(raw.files), "required native arrays missing")
        arrays = {key: raw[key] for key in ARRAY_KEYS}
    count = len(infos)
    observation_width = _observation_width(saved_manifest["normalization"])
    expected_shapes = dict(obs=(count, 1, observation_width), action=(count, 1, 3), reward=(count, 1), raw_reward=(count, 1),
        episode_start=(count, 1), value=(count, 1, 1), log_prob=(count, 1), mask=(count, 1, 16))
    for key, value in arrays.items():
        require(value.shape == expected_shapes[key] and not value.dtype.hasobject and np.isfinite(value).all(), "invalid native array: " + key)
        expected_dtype = np.bool_ if key in ("mask", "episode_start") else np.int64 if key == "action" else np.float32
        require(value.dtype == expected_dtype, "native dtype changed: " + key)
    require(arrays["mask"].dtype == arrays["episode_start"].dtype == np.bool_, "actual masks/episode starts must be boolean")
    final_quiet_pose_ids = _final_quiet_pose_ids(saved_manifest)
    matched, receipts, cut, previous_episode, segment_start = [], [], 0, None, 0
    reward_contract = None
    for i, info in enumerate(infos):
        require(info.get("sample_id") in by_after, "buffer row absent from trajectory")
        t = by_after[info["sample_id"]]
        before, after, action = t["before"], t["after"], t["action"]
        if matched:
            require(before["sampled_at"] >= matched[-1]["after"]["sampled_at"], "collector time moved backwards across episodes")
        if collection_range is not None:
            require(collection_range[0] <= before["sampled_at"] < after["sampled_at"] <= collection_range[1],
                    "row outside selected collector interval")
        episode_id = after["episode_id"]
        if collection_provenance is not None:
            require(episode_id in collection_provenance["training_episode_ids"],
                    "collector row belongs to frozen evaluation or unowned episode")
        new_episode = episode_id != previous_episode
        require(t["trainable"] and t["reward"] is not None and not t["terminal_hp_incomplete"]
                and before["episode_id"] == episode_id == info.get("episode_id")
                and after["sampled_at"] == info.get("sampled_at")
                and action["from_sample_id"] == before["sample_id"] and action["policy_version"] == identity["policy_version"],
                "trajectory ownership/validity mismatch")
        require(before.get("valid") is True and after.get("valid") is True and not after.get("external_gap")
                and 0 < after["sampled_at"]-before["sampled_at"] <= config["arguments"]["max_step_gap_seconds"]
                and after.get("hp_micro", {}).get("complete") is True, "unreliable recorded transition")
        require(bool(arrays["episode_start"][i, 0]) == new_episode, "episode_start disagrees with true episode change")
        if new_episode:
            require(i == cut and episode_id in baselines, "cannot cross a partial or unreceipted episode")
            baseline = baselines[episode_id]
            require(before["sample_id"] == baseline["frame"]["sample_id"], "missing complete episode baseline")
            contract = {key: baseline[key] for key in ("reward_config", "death_boundary_config")}
            if reward_contract is None:
                reward_contract = contract
            require(contract == reward_contract, "reward or boundary semantics changed within batch")
            segment_start = i
        else:
            require(not matched[-1]["terminated"] and before["sample_id"] == matched[-1]["after"]["sample_id"],
                    "trajectory chain gap or continuation after terminal")
        require(tuple(action["action_dimensions"]) == (9, 3, 4)
                and np.array_equal(arrays["action"][i, 0], action["sampled_action"])
                and np.array_equal(arrays["mask"][i, 0], action["actual_mask"])
                and arrays["log_prob"][i, 0] == np.float32(action["log_probability"])
                and arrays["value"][i, 0, 0] == np.float32(action["value_estimate"]), "action/mask/logp/value was relabeled")
        mask = arrays["mask"][i, 0]
        for selected, size, offset in zip(action["sampled_action"], (9, 3, 4), (0, 9, 12)):
            require(type(selected) is int and 0 <= selected < size and mask[offset + selected], "sampled illegal action")
        require(action["log_probability"] <= 1e-6 and before["sampled_at"] <= action["sampled_at"] <= after["sampled_at"], "invalid policy sample time/probability")
        require(arrays["reward"][i, 0] == arrays["raw_reward"][i, 0] == np.float32(t["reward"])
                and info.get("raw_reward") == t["reward"]
                and info.get("TimeLimit.truncated") is False, "reward mismatch or unsupported bootstrap")
        require(info.get("boundary_closed") is bool(t["terminated"])
                and info.get("boundary_kind") == t["boundary_kind"] and t["truncated"] is False, "terminal kind mismatch")
        matched.append(t)
        if t["terminated"]:
            require(t.get("drain_proof", {}).get("threat_coverage_id") == reward_contract["death_boundary_config"]["threat_coverage_id"],
                    "terminal threat scope differs from episode baseline")
            receipt = _receipt(episode_id, t, episodes, events, peer_log, config["run_id"], final_quiet_pose_ids)
            receipt.update(start=segment_start, end_exclusive=i + 1)
            receipts.append(receipt)
            cut = i + 1
        previous_episode = episode_id
    require(cut > 0, "no complete episode with both receipts")
    semantic = {key: config.get(key) for key in SEMANTIC_CONFIG_KEYS}
    semantic["reward_and_boundary"] = reward_contract
    live = saved_manifest.get("manifest", {}).get("actual_live_configuration", {})
    semantic["live"] = {key: live.get(key) for key in LIVE_SEMANTIC_KEYS}
    require(semantic["fixed_normalization"] == identity["normalization"]["config"], "observation normalization mismatch")
    semantic["action_dimensions"] = [9, 3, 4]
    source_paths = [run / name for name in ("configuration.json", "run_summary.json", "transitions.jsonl", "events.jsonl", "episodes.jsonl")]
    source_paths += [interruption / "interruption.json", interruption / "trusted_prefix.npz", peer_path]
    for path in dict.fromkeys((initial_path, before_path, checkpoint)):
        source_paths += [path / "manifest.json", *[path / name for name in _json(path / "manifest.json")["files"]]]
    snapshot = run / "source_snapshot/manifest.json"
    archive = run / "source_snapshot/source.zip"
    snapshot_meta = _json(snapshot)
    require(snapshot_meta.get("complete") is True and archive.is_file(), "producer source snapshot missing")
    reference = config.get("source_snapshot", {})
    require(sha256(snapshot) == reference.get("manifest_sha256") and sha256(archive) == reference.get("archive_sha256"),
            "producer source archive differs from recorded manifest")
    require(snapshot_meta.get("source_manifest_hashes") == config.get("code_sha256"), "producer code hash set mismatch")
    with zipfile.ZipFile(archive) as code:
        require(len(code.namelist()) == len(set(code.namelist())), "duplicate producer source members")
        for name, digest in config["code_sha256"].items():
            require(hashlib.sha256(code.read(name)).hexdigest() == digest, "producer source member mismatch: " + name)
    source_paths += [snapshot, archive]
    refs = {str(path): sha256(path) for path in source_paths}
    # Source code/config hashes bind provenance. Verification never silently
    # blesses a changed reward/observation/actuator implementation as compatible.
    # Stable provenance identity and one shared authority prevent exporting or
    # copying this batch to another directory to gain a second optimizer use.
    batch_id = hashlib.sha256(canonical(dict(run_id=config["run_id"], identity=identity,
        closed_samples=[r["final_sample_id"] for r in receipts]))).hexdigest()
    authority = run.parent / ".pending_rollout_registry" / batch_id
    require(not authority.exists(), "this source batch already has a pending/consumed authority")
    manifest = dict(schema=SCHEMA, batch_id=batch_id, created_utc=_utc(), state="pending", state_revision=0,
        state_history=[dict(state="pending", at=_utc())], source_run=str(run), source_checkpoint=str(checkpoint),
        source_interruption=str(interruption), source_sha256=refs, source_disposition=DIAGNOSTIC,
        source_pre_batch_checkpoint=str(before_path), source_batch_number=len(batches),
        source_collection_interval=collection_range,
        conversion=dict(explicit_audit=True, original_markers_modified=False, verified_true_death_receipts=len(receipts)),
        identity=identity, semantic_contract=semantic, semantic_sha256=hashlib.sha256(canonical(semantic)).hexdigest(),
        num_timesteps_at_checkpoint=saved_manifest["num_timesteps"], native_counter_increment_on_import=0,
        steps=cut, dropped_partial_steps=count-cut, excluded_untrusted_attempts=int(bool(audit["untrusted_transition_discarded"])),
        closed_episodes=[{k: value for k, value in r.items() if k not in ("drain_evidence", "local_completion", "peer_completion", "drain_proof")} for r in receipts],
        fresh_episode_required=True, stored_last_partial_observation=False, training_performed=False,
        gae_computed=False, trainer_connected=False, lifecycle="pending -> in_flight -> consumed; no retry/rollback transition",
        files={}, arrays={})
    if collection_provenance is not None:
        manifest["source_execution_provenance"] = collection_provenance
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name("." + output.name + ".partial-" + uuid.uuid4().hex)
    staging.mkdir()
    kept = {key: value[:cut] for key, value in arrays.items()}
    np.savez_compressed(staging / "arrays.npz", **kept)
    for key, value in kept.items():
        manifest["arrays"][key] = dict(shape=list(value.shape), dtype=str(value.dtype), sha256=hashlib.sha256(value.tobytes(order="C")).hexdigest())
    _write_json(staging / "receipts.json", receipts)
    _write_json(staging / "row_refs.json", [dict(before=t["before"]["sample_id"], after=t["after"]["sample_id"],
        transition_id=t["transition_id"], action_id=t["action"]["action_id"]) for t in matched[:cut]])
    manifest["files"] = {name: sha256(staging / name) for name in ("arrays.npz", "receipts.json", "row_refs.json")}
    _write_json(staging / "manifest.json", manifest)
    authority.parent.mkdir(parents=True, exist_ok=True)
    try:
        authority.mkdir()  # Single winner across processes/artifact copies.
    except FileExistsError as error:
        raise PendingRolloutError("batch authority was concurrently created") from error
    _write_json(authority / "state.json", dict(batch_id=batch_id, payload_sha256=_payload_hash(manifest),
        state="pending", state_revision=0, canonical_artifact=str(output)))
    os.rename(staging, output)  # Same-volume new directory; never replace a source/candidate.
    return verify_pending_rollout(output)


def verify_pending_rollout(artifact, *, checkpoint=None, expected_semantics=None, verify_sources=True):
    """Validate archive integrity and optional exact consumer compatibility."""
    artifact = Path(artifact).resolve()
    manifest = _json(artifact / "manifest.json")
    require(manifest.get("schema") == SCHEMA and manifest.get("state") in ("pending", "in_flight", "consumed"), "invalid pending schema/state")
    require(manifest.get("steps", 0) > 0 and manifest.get("native_counter_increment_on_import") == 0
            and manifest.get("fresh_episode_required") is True and manifest.get("gae_computed") is False, "invalid batch contract")
    require(set(manifest.get("files", {})) == {"arrays.npz", "receipts.json", "row_refs.json"}, "incomplete artifact")
    for name, digest in manifest["files"].items():
        require(sha256(artifact / name) == digest, "artifact hash mismatch: " + name)
    require(hashlib.sha256(canonical(manifest["semantic_contract"])).hexdigest() == manifest["semantic_sha256"], "semantic hash mismatch")
    authority = _json(_authority_path(manifest) / "state.json")
    require(authority.get("batch_id") == manifest["batch_id"] and authority.get("payload_sha256") == _payload_hash(manifest)
            and authority.get("state") == manifest["state"] and authority.get("state_revision") == manifest["state_revision"],
            "authoritative batch state mismatch; copied/stale artifacts cannot replay")
    if verify_sources:
        for source, digest in manifest["source_sha256"].items():
            require(Path(source).is_file() and sha256(source) == digest, "source changed: " + source)
    with np.load(artifact / "arrays.npz", allow_pickle=False) as arrays:
        require(set(arrays.files) == set(ARRAY_KEYS), "array members changed")
        require(set(manifest.get("arrays", {})) == set(ARRAY_KEYS), "array descriptors missing")
        for name, spec in manifest["arrays"].items():
            value = arrays[name]
            require(list(value.shape) == spec["shape"] and str(value.dtype) == spec["dtype"]
                    and len(value) == manifest["steps"] and hashlib.sha256(value.tobytes(order="C")).hexdigest() == spec["sha256"], "native array changed: " + name)
    if checkpoint is not None:
        consumer_identity, consumer_manifest, _ = checkpoint_identity(checkpoint)
        require(consumer_identity == manifest["identity"], "consumer policy/Adam/normalization incompatible")
        require(consumer_manifest["num_timesteps"] >= manifest["num_timesteps_at_checkpoint"],
                "consumer counters omit the already-collected source steps")
    if expected_semantics is not None:
        require(canonical(expected_semantics) == canonical(manifest["semantic_contract"]), "consumer environment semantics incompatible")
    return manifest


@contextmanager
def _state_lock(artifact):
    lock = artifact / ".state.lock"
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as error:
        raise PendingRolloutError("state transaction already active; do not steal a stale lock") from error
    try:
        os.write(descriptor, canonical(dict(pid=os.getpid(), at=_utc())))
        os.fsync(descriptor)
        yield
    finally:
        os.close(descriptor)
        lock.unlink()


def _commit_state(artifact, manifest):
    authority = _authority_path(manifest)
    record = _json(authority / "state.json")
    record.update(state=manifest["state"], state_revision=manifest["state_revision"])
    registry_staging = authority / (".state-" + uuid.uuid4().hex + ".tmp")
    _write_json(registry_staging, record)
    os.replace(registry_staging, authority / "state.json")
    # Authority advances FIRST. A crash before the artifact update leaves a
    # quarantined mismatch, never a stale artifact that may optimize twice.
    target = artifact / (".manifest-" + uuid.uuid4().hex + ".tmp")
    _write_json(target, manifest)
    os.replace(target, artifact / "manifest.json")


def reserve_pending(artifact, *, consumer_id, checkpoint, expected_semantics):
    """Reserve once immediately before FIRST optimization, never before sampling.

    The consumer may optimize this complete same-policy prefix alone, or append
    fresh complete episodes under the exact same policy before optimization.
    Both inputs must be closed and this batch_id bound to one optimizer
    transaction; importing the prefix never increments sampling counters.
    """
    require(isinstance(consumer_id, str) and consumer_id.strip(), "explicit consumer identity required")
    require(checkpoint is not None and isinstance(expected_semantics, dict), "exact consumer checkpoint and semantics required")
    artifact = Path(artifact).resolve()
    with _state_lock(_authority_path(_json(artifact / "manifest.json"))):
        manifest = verify_pending_rollout(artifact, checkpoint=checkpoint, expected_semantics=expected_semantics)
        require(manifest["state"] == "pending", "batch is already reserved or consumed")
        token = uuid.uuid4().hex
        manifest.update(state="in_flight", state_revision=manifest["state_revision"]+1,
                        consumer_id=consumer_id, reservation_token=token)
        manifest["state_history"].append(dict(state="in_flight", at=_utc(), consumer_id=consumer_id, token=token))
        _commit_state(artifact, manifest)
        return dict(batch_id=manifest["batch_id"], token=token, consumer_id=consumer_id)


def consume_pending(artifact, reservation, *, completed_checkpoint):
    """Commit consumption only with an updated immutable checkpoint naming it.

    Future checkpoint metadata must include consumed_pending_batch_ids and the
    reservation token in pending_rollout_reservations. An in-flight crash stays
    quarantined; this API intentionally provides no replay/reset-to-pending.
    """
    artifact = Path(artifact).resolve()
    with _state_lock(_authority_path(_json(artifact / "manifest.json"))):
        manifest = verify_pending_rollout(artifact)
        require(manifest["state"] == "in_flight" and reservation == dict(batch_id=manifest["batch_id"],
            token=manifest.get("reservation_token"), consumer_id=manifest.get("consumer_id")), "reservation mismatch or already consumed")
        identity, checkpoint_manifest, _ = checkpoint_identity(completed_checkpoint)
        metadata = checkpoint_manifest["manifest"]
        changed_by_update = {"policy_archive_sha256", "adam_archive_sha256", "n_updates", "policy_version"}
        require({k: v for k, v in identity.items() if k not in changed_by_update}
                == {k: v for k, v in manifest["identity"].items() if k not in changed_by_update}
                and checkpoint_manifest["num_timesteps"] >= manifest["num_timesteps_at_checkpoint"],
                "completed checkpoint changed model/optimizer semantics or lost counters")
        require(identity["n_updates"] > manifest["identity"]["n_updates"]
                and identity["policy_version"] == manifest["identity"]["policy_version"] + 1
                and manifest["batch_id"] in metadata.get("consumed_pending_batch_ids", [])
                and metadata.get("pending_rollout_reservations", {}).get(manifest["batch_id"]) == reservation["token"],
                "completed checkpoint does not prove this first optimization")
        manifest.update(state="consumed", state_revision=manifest["state_revision"]+1,
            completed_checkpoint=str(Path(completed_checkpoint).resolve()),
            completed_checkpoint_manifest_sha256=sha256(Path(completed_checkpoint)/"manifest.json"))
        manifest["state_history"].append(dict(state="consumed", at=_utc()))
        _commit_state(artifact, manifest)
        return manifest
