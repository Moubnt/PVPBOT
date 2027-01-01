"""Bounded CUDA training / frozen real-game evaluation entrypoint.

Import and --help never start a device. All policy allocation/CUDA warmup occurs
before the explicit LiveBackend.start. This script does not certify candidates
as best/verified: it preserves candidates and fixed-condition development data.
"""
from __future__ import annotations

import argparse
import copy
import ctypes
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import obs_as_tensor

from pvpbot2.boundary_ppo import (BoundaryMaskablePPO, DeferredBoundaryVecEnv, ExternalInterruption,
                                  prepare_forced_none_sampling, verify_forced_none_sampling)
from pvpbot2.checkpoint import capture_rng_state, load_checkpoint, restore_rng_state, save_checkpoint


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=json_default), encoding="utf-8")
    temporary.replace(path)


def append_jsonl(path, payload):
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, default=json_default) + "\n")
        handle.flush()


def stop_for_final_report(backend, status):
    """Make final reporting an offline save path before any unbounded GC.

    Intermediate reports leave a closed, resumable backend alone.  A terminal
    report has no later battle to open, so it must stop the existing controller
    rather than consume its unchanged input-heartbeat budget during GC.
    """
    if not getattr(backend, "started", False) or getattr(backend, "closed", False):
        return False
    local = getattr(backend, "local", None)
    runtime = None if local is None else getattr(local, "runtime", None)
    if local is not None and (getattr(local, "stop_reason", None)
                              or getattr(runtime, "fault_reason", None)):
        return False
    backend.stop("report_finalization:" + status)
    return True


def offline_gc_ready(backend):
    """A complete cyclic collection may run only after control is unavailable.

    A closed battle is deliberately insufficient: its paused observer can be
    resumed for the next trial and therefore retains the real heartbeat budget.
    """
    if not getattr(backend, "started", False) or getattr(backend, "closed", False):
        return True
    local = getattr(backend, "local", None)
    if local is None:
        return True
    runtime = getattr(local, "runtime", None)
    return bool(getattr(local, "stop_reason", None) or getattr(runtime, "fault_reason", None))


def validate_learning_rate_override(mode, value):
    """Accept one explicit positive train-only constant, otherwise leave SB3 unchanged."""
    if value is None:
        return None
    if mode != "train":
        raise ValueError("--learning-rate is available only in --mode train")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError("--learning-rate must be finite and positive")
    return float(value)


def _learning_rate_values(model):
    progress = float(getattr(model, "_current_progress_remaining", 1.))
    return dict(attribute_type=type(model.learning_rate).__name__, schedule_at_one=float(model.lr_schedule(1.)),
                schedule_at_current_progress=float(model.lr_schedule(progress)),
                current_progress_remaining=progress,
                optimizer_group_lrs=[float(group["lr"]) for group in model.policy.optimizer.param_groups])


def validate_target_kl_override(mode, value):
    if value is None:
        return None
    if mode != "train" or isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError("--target-kl requires train mode and a finite positive value")
    return float(value)


def apply_target_kl_override(model, value):
    before = model.target_kl
    if value is not None:
        model.target_kl = validate_target_kl_override("train", value)
    return dict(enabled=value is not None, before=before, after=model.target_kl,
                mechanism="native_MaskablePPO_approximate_KL_early_stop",
                weights_and_Adam_unchanged=True)


def validate_gamma_override(value):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 < value <= 1:
        raise ValueError("--gamma must be finite and in (0,1]")
    return float(value)


def resolve_guard_break_cost_hp(args):
    """Inherit this optional objective from a saved run unless explicitly overridden."""
    from pvpbot2.guard_break_cost import validate_coefficient
    value = getattr(args, "guard_break_cost_hp", None)
    if value is None:
        value = 0.
        if getattr(args, "resume", None) is not None:
            source = (args.root / args.resume).resolve()
            saved = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
            value = saved.get("manifest", saved).get("actual_live_configuration", {}).get("guard_break_cost_hp", 0.)
    value = validate_coefficient(value)
    if value and args.stage != "D_pvp":
        raise ValueError("--guard-break-cost-hp requires D_pvp")
    return value


def apply_gamma_override(model, value):
    """Set native credit-assignment scalars at startup; never rewrite returns."""
    value = validate_gamma_override(value)
    before = dict(model=model.gamma, rollout_buffer=model.rollout_buffer.gamma)
    if value is not None:
        model.gamma = value
        model.rollout_buffer.gamma = value
    return dict(enabled=value is not None, source="cli:--gamma" if value is not None else None,
                requested=value, before=before,
                after=dict(model=model.gamma, rollout_buffer=model.rollout_buffer.gamma),
                mechanism="native_MaskablePPO_gamma_at_fresh_boundary",
                weights_and_Adam_unchanged=True)


def validate_entropy_coef_override(mode, value):
    """Require an explicit finite nonnegative train-only native entropy coefficient."""
    if value is None:
        return None
    if mode != "train":
        raise ValueError("--entropy-coef is available only in --mode train")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError("--entropy-coef must be finite and nonnegative")
    return float(value)


def apply_entropy_coef_override(model, value):
    before = model.ent_coef
    if value is not None:
        model.ent_coef = validate_entropy_coef_override("train", value)
    return dict(enabled=value is not None, source="cli:--entropy-coef" if value is not None else None,
                requested=value, before=before, after=model.ent_coef,
                mechanism="native_MaskablePPO_entropy_loss_coefficient",
                weights_and_Adam_unchanged=True)


def apply_learning_rate_override(model, value):
    """Use SB3's native schedule and optimizer update without recreating Adam."""
    before = _learning_rate_values(model)
    if value is None:
        return dict(enabled=False, source=None, before=before, after=before,
                    mutation="none_default_preserves_saved_or_constructor_learning_rate")
    value = validate_learning_rate_override("train", value)
    from stable_baselines3.common.utils import update_learning_rate
    model.learning_rate = value
    # Build the SB3 schedule, then use its logger-free optimizer utility. A
    # freshly loaded SB3 model deliberately has no logger until learn(), so
    # calling BaseAlgorithm._update_learning_rate here would fail before the
    # first native update. That native method remains untouched for training.
    model._setup_lr_schedule()
    update_learning_rate(model.policy.optimizer, value)
    after = _learning_rate_values(model)
    if any(rate != value for rate in after["optimizer_group_lrs"]):
        raise RuntimeError("SB3 learning-rate override did not reach every policy optimizer group")
    return dict(enabled=True, source="cli:--learning-rate", requested=value, before=before, after=after,
                mutation="stable_baselines3_schedule_setup_and_update_learning_rate_param_groups_only")


class ResourceStop(RuntimeError):
    """A closed-boundary resource limit was reached and its checkpoint saved."""


def resource_snapshot(model, output: Path, *, include_nvidia_smi=True):
    """Read resource counters only while the caller holds a paused boundary.

    No dependency installation, device migration, CUDA cache clearing, or game
    control happens here. Unknown counters remain unknown rather than zero.
    """
    began = time.perf_counter()
    result = {"at_utc": datetime.now(timezone.utc).isoformat(), "sampled_at": began,
              "pid": os.getpid(), "errors": {}, "stop_reasons": [],
              "minimum_disk_free_bytes": 5 * 1024 ** 3,
              "minimum_host_available_bytes": 512 * 1024 ** 2}
    device = torch.device(model.device)
    parameter_devices = sorted({str(parameter.device) for parameter in model.policy.parameters()})
    cuda_available = torch.cuda.is_available()
    result["gpu"] = {"model_device": str(device), "parameter_devices": parameter_devices,
                     "cuda_available": cuda_available}
    if device.type != "cuda" or not parameter_devices or any(not item.startswith("cuda:") for item in parameter_devices):
        result["stop_reasons"].append("cuda_device_requirement_failed")
    elif not cuda_available:
        result["stop_reasons"].append("cuda_unavailable")
    else:
        try:
            free, total = torch.cuda.mem_get_info(device)
            result["gpu"].update(allocated_bytes=torch.cuda.memory_allocated(device),
                reserved_bytes=torch.cuda.memory_reserved(device), free_bytes=free, total_bytes=total)
        except Exception as error:
            result["errors"]["cuda_counters"] = f"{type(error).__name__}: {error}"
            result["stop_reasons"].append("cuda_resource_query_failed")
    try:
        # Windows DWORD stays 32 bits; SIZE_T follows the Python process width.
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
                (name, ctypes.c_uint64) for name in ("total_physical", "available_physical", "total_pagefile",
                                                    "available_pagefile", "total_virtual", "available_virtual", "extended_virtual")]

        class ProcessMemory(ctypes.Structure):
            _fields_ = [("size", ctypes.c_uint32), ("page_faults", ctypes.c_uint32)] + [
                (name, ctypes.c_size_t) for name in ("peak_working_set", "working_set", "quota_peak_paged",
                    "quota_paged", "quota_peak_nonpaged", "quota_nonpaged", "pagefile", "peak_pagefile")]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(MemoryStatus)]
        kernel32.GlobalMemoryStatusEx.restype = ctypes.c_int
        host = MemoryStatus()
        host.length = ctypes.sizeof(host)
        if not kernel32.GlobalMemoryStatusEx(ctypes.byref(host)):
            raise ctypes.WinError(ctypes.get_last_error())
        result["host"] = {"available_bytes": host.available_physical, "total_bytes": host.total_physical,
                          "load_percent": host.load}
        if host.available_physical < result["minimum_host_available_bytes"]:
            result["stop_reasons"].append(f"host_available_ram_below_512MiB:{host.available_physical}")
        kernel32.GetCurrentProcess.argtypes = []
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(ProcessMemory), ctypes.c_uint32]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        process = ProcessMemory()
        process.size = ctypes.sizeof(process)
        if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(process), process.size):
            raise ctypes.WinError(ctypes.get_last_error())
        result["process"] = {"rss_bytes": process.working_set, "peak_rss_bytes": process.peak_working_set,
                             "pagefile_bytes": process.pagefile}
    except Exception as error:
        result["errors"]["windows_memory"] = f"{type(error).__name__}: {error}"
    try:
        disk = shutil.disk_usage(output)
        result["disk"] = {"path": str(output), "free_bytes": disk.free, "total_bytes": disk.total}
        if disk.free < result["minimum_disk_free_bytes"]:
            result["stop_reasons"].append(f"disk_free_below_5GiB:{disk.free}")
    except Exception as error:
        result["errors"]["disk"] = f"{type(error).__name__}: {error}"
    if include_nvidia_smi and device.type == "cuda":
        try:
            command = ["nvidia-smi", f"--id={device.index if device.index is not None else torch.cuda.current_device()}",
                       "--query-gpu=temperature.gpu,utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"]
            query = subprocess.run(command, capture_output=True, text=True, timeout=3, check=True,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            fields = [item.strip() for item in query.stdout.strip().split(",")]
            result["nvidia_smi"] = dict(zip(("temperature_celsius", "utilization_percent", "used_memory_MiB",
                                             "total_memory_MiB"), fields))
        except Exception as error:
            # This optional diagnostic must never prevent checkpointing.
            result["errors"]["nvidia_smi"] = type(error).__name__
    result["seconds"] = time.perf_counter() - began
    return result


def checkpoint_artifacts(destination: Path):
    """Describe retained files after a failed save without trusting partials."""
    records = []
    for directory in [destination, *destination.parent.glob(f".{destination.name}.partial-*")]:
        if not directory.is_dir():
            continue
        files = {path.name: path.stat().st_size for path in directory.iterdir() if path.is_file()}
        records.append({"path": str(directory.resolve()), "committed_directory": directory == destination,
                        "model_zip_exists": "model.zip" in files, "manifest_exists": "manifest.json" in files,
                        "files_bytes": files,
                        "load_policy": "verify_manifest_hashes_before_resume" if directory == destination
                                       else "incomplete_staging_directory_do_not_resume"})
    return records


def structural_normalization(normalization):
    # Stage changes masks and reward semantics, not feature/action dimensions.
    # Checkpoint manifests turn tuples into JSON arrays. Compare both the live
    # schema and restored schema in that same representation, including every
    # structural field, so an identical checkpoint is not rejected on resume.
    value = {key: value for key, value in normalization.items() if key != "stage"}
    return json.loads(json.dumps(value, sort_keys=True, default=json_default))


def validate_frozen_release2225(model, metadata, normalization, config, args):
    """Validate each frozen descendant against its specific code and parent."""
    from pvpbot2.release2225 import is_release_policy
    from pvpbot2.full_tactic_policy import GUARD_RESET_FEATURE, validate_full_tactic_schema
    from pvpbot2.attack_facing_gate import normalize_rule, GUARD_ORIGIN_VERSION, INTRINSIC_RUN_SCOPE_VERSIONS
    from pvpbot2.heavy_tap_scope import normalize_heavy_tap_scope
    from pvpbot2.guard_reset_exploration import validate_guard_reset_exploration
    from pvpbot2.light_choice_exploration import validate_light_choice_exploration
    from pvpbot2.retreat_roll_exploration import validate as validate_retreat
    from pvpbot2.punish_light_exploration import validate_config as validate_punish

    policy, saved = model.policy, metadata['manifest']
    experiment = saved.get('auxiliary_trial') or {}
    version = saved.get('policy_version')
    sibling = type(policy).__module__ in ('pvpbot2.running_heavy_readout','pvpbot2.neutral_light_readout')
    if sibling:
        if version==2255:
            from runs.analysis.human_feedback2255.registry55 import verified_model
        elif version==2254:
            from runs.analysis.human_feedback2254.registry54 import verified_model
        elif version==2253:
            from runs.analysis.human_feedback2253.registry53 import verified_model
        elif version==2252:
            from runs.analysis.human_feedback2252.registry52 import verified_model
        elif version==2251:
            from runs.analysis.human_feedback2251.registry51 import verified_model
        elif version==2250:
            from runs.analysis.human_feedback2250.registry50 import verified_model
        elif version==2249:
            from runs.analysis.human_feedback2249.registry49 import verified_model
        elif version==2248:
            from runs.analysis.human_feedback2248.registry48 import verified_model
        elif version==2247:
            from runs.analysis.human_feedback2247.registry47 import verified_model
        elif version==2246:
            from runs.analysis.human_feedback2246.registry46 import verified_model
        elif version==2245:
            from runs.analysis.human_feedback2245.registry45 import verified_model
        elif version==2244:
            from runs.analysis.human_feedback2244.registry44 import verified_model
        elif version==2243:
            from runs.analysis.human_feedback2243.registry43 import verified_model
        elif version==2242:
            from runs.analysis.human_feedback2242.registry42 import verified_model
        elif version==2241:
            from runs.analysis.human_feedback2241.registry41 import verified_model
        elif version==2240:
            from runs.analysis.human_feedback2240.registry40 import verified_model
        elif version==2239:
            from runs.analysis.human_feedback2239.registry39 import verified_model
        elif version==2238:
            from runs.analysis.human_feedback2238.registry38 import verified_model
        elif version==2237:
            from runs.analysis.human_feedback2237.registry37 import verified_model
        elif version==2236:
            from runs.analysis.human_feedback2236.registry36 import verified_model
        elif version==2235:
            from runs.analysis.human_feedback2235.registry35 import verified_model
        elif version==2234:
            from runs.analysis.human_feedback2234.registry34 import verified_model
        elif version==2233:
            from runs.analysis.human_feedback2233.registry33 import verified_model
        elif version==2232:
            from runs.analysis.human_feedback2232.registry32 import verified_model
        elif version==2231:
            from runs.analysis.human_feedback2231.registry31 import verified_model
        elif version==2230:
            from runs.analysis.human_feedback2230.registry import verified_model
        elif version==2229:
            from pvpbot2.neutral_light_readout import verified_model
        else:
            from pvpbot2.running_heavy_readout import verified_model
        from runs.analysis.human_restart import binding as restart
        if version not in (2227, 2228, 2229, 2230, 2231, 2232, 2233, 2234, 2235, 2236, 2237, 2238, 2239, 2240, 2241, 2242, 2243, 2244, 2245, 2246, 2247, 2248, 2249, 2250, 2251, 2252, 2253, 2254, 2255):
            raise ValueError('unknown human running-heavy policy version')
        if version in (2253,2254,2255):
            # The signed receipt and its parent were verified in this same walk.
            (path, digest, _), paired_receipt = restart._resolve_actor(version)
        else:
            path, digest, _ = restart.actor(version)
        if (not verified_model(model, saved)
                or path != Path(args.resume).resolve() or restart.sha(path/'manifest.json') != digest
                or metadata['files']['model.zip'] != restart.sha(path/'model.zip')
                or os.environ.get('PVPBOT2_RESTART_SOURCE') != digest
                or os.environ.get('PVPBOT2_RESTART_VERSION') != str(version)):
            raise ValueError('unverified human running-heavy sibling')
        if version in (2253,2254,2255):
            parent_sha = paired_receipt['parent']
        else:
            parent_sha = restart.actor(2237 if version==2239 else 2234 if version==2236 else 2231 if version==2233 else version-1 if version in (2230,2231,2232,2234,2235,2237,2238,2240,2241,2242,2243,2244,2245,2246,2247,2248,2249,2250,2251,2252) else 2224)[1]
    elif version == 2227:
        from pvpbot2.release2227 import is_release_policy
        parent_sha = 'cdf1f26bf53105ed7db5fed5da490e64400295b7af58f2a83156e6baba203e1a'
        expected = (experiment.get('calibration') or {}).get('live_weights', [])
        if (not hasattr(policy,'decision_weights') or len(expected)!=7
                or not np.array_equal(policy.decision_weights.detach().cpu().numpy(),np.asarray(expected,dtype=np.float32))):
            raise ValueError('V2227 decision calibration mismatch')
    elif version == 2226:
        from pvpbot2.release2226 import is_release_policy
        parent_sha = 'fc096dedb5a08d7b5141585d7a29f208c6a67b7f88996e033fccd7b541d4d30f'
    else:
        parent_sha = '8e9c3e98287690c7086673ddb994e915dce314820e43c044f12776465e8e350e'
    if (args.mode != 'evaluate' or args.stage != 'D_pvp' or saved.get('stage') != 'D_pvp'
            or version not in ((2227,2228,2229,2230,2231,2232,2233,2234,2235,2236,2237,2238,2239,2240,2241,2242,2243,2244,2245,2246,2247,2248,2249,2250,2251,2252,2253,2254,2255) if sibling else (2225,2226,2227)) or getattr(model, 'boundary_policy_version', None) != version
            or (not sibling and (
                saved.get('policy_class') != f'pvpbot2.release{version}.ReleasePolicy'
                or model.policy_class is not type(policy) or not is_release_policy(policy)
                or model.policy_kwargs.get('release_contract') != policy.release_contract
                or experiment.get('source_hash') != policy.release_contract))
            or experiment.get('parent_sha') != parent_sha):
        raise ValueError(f'V{version} requires its bound frozen evaluation policy and source')
    if (any(v for k, v in vars(args).items() if k.startswith(('migrate_', 'initialize_')))
            or getattr(args, 'sprint_hold_odds_multiplier', None) is not None
            or getattr(args, 'freeze_frame_timing_features', False)):
        raise ValueError('V2225 frozen evaluation forbids migration and prior initialization')
    contract = saved.get('full_tactics_configuration') or {}
    if (not isinstance(config, dict) or contract.get('config') != config or not args.full_tactics_config
            or contract.get('sha256') != '7184672f40c5826d919dd24492338cc9cd09a12ec9bcc2df68cb7eb607bf6381'
            or hashlib.sha256((Path(args.root) / args.full_tactics_config).read_bytes()).hexdigest() != contract['sha256']):
        raise ValueError('V2225 requires the original V2223 full tactics configuration')
    old = metadata['normalization']
    if (old.get('kind') != 'fixed' or not isinstance(normalization, dict)
            or normalization.get('kind') != 'fixed_observable_scaling'
            or old.get('config') != saved.get('fixed_normalization')
            or structural_normalization(old['config']) != structural_normalization(normalization)):
        raise ValueError('V2225 fixed normalization mismatch')
    schema = normalization.get('schema')
    validate_full_tactic_schema(schema)
    if (normalization.get('action_dimensions') != [9, 3, 16]
            or list(schema['action_dimensions']) != [9, 3, 16]
            or list(model.action_space.nvec) != [9, 3, 16]
            or model.observation_space.shape != tuple(schema['flat_shape'])
            or policy.full_tactic_schema != schema or model.policy_kwargs.get('full_tactic_schema') != schema):
        raise ValueError('V2225 policy/schema mismatch')
    for key, source, normalize in (
            ('attack_facing_rule', 'attack_facing_rule', normalize_rule),
            ('heavy_tap_scope', 'heavy_tap_scope', normalize_heavy_tap_scope),
            ('guard_reset_exploration', 'guard_reset_exploration', validate_guard_reset_exploration),
            ('retreat_roll_exploration', 'retreat_roll_exploration', validate_retreat),
            ('light_choice_exploration', 'followup_light_calibration', validate_light_choice_exploration),
            ('punish_light_exploration', 'punish_light_exploration', validate_punish)):
        value = normalize(config.get(source))
        if (value != normalize(getattr(policy, key, None)) or value != model.policy_kwargs.get(key)):
            raise ValueError('V2225 saved policy configuration differs for ' + key)
    rule_version = (policy.attack_facing_rule or {}).get('version')
    if policy.heavy_tap_scope is not None and rule_version not in INTRINSIC_RUN_SCOPE_VERSIONS:
        raise ValueError('V2225 HeavyTap requires an intrinsic running/jumping rule')
    if rule_version == GUARD_ORIGIN_VERSION and not {'self_guard_active', GUARD_RESET_FEATURE}.issubset(schema['appended_names']):
        raise ValueError('V2225 requires Guard active and reset-ready observation fields')


def prepare_full_tactics_checkpoint(model, old_normalization, new_normalization, *, migrate, source_manifest=None):
    """Validate the isolated full-tactic transition before attaching a live env.

    The caller must use load_checkpoint first, which verifies all saved file
    hashes and restores Adam/RNG. This helper never bypasses those checks and
    never mutates source normalization, starts a device, or resets a battle.
    """
    from pvpbot2.full_tactic_policy import (
        ACTION_DIMS, PREFIX_DIMENSION, FullTacticMaskablePolicy,
        migrate_full_tactic_policy, validate_full_tactic_schema, source_action_semantics_from_manifest,
    )
    if not isinstance(old_normalization, dict) or not isinstance(new_normalization, dict):
        raise ValueError("Full tactics require saved and runtime fixed normalization dictionaries")
    schema = new_normalization.get("schema")
    validate_full_tactic_schema(schema)
    target_dims=tuple(schema['action_dimensions'])
    if new_normalization.get("kind") != "fixed_observable_scaling" or new_normalization.get("action_dimensions") != list(target_dims):
        raise ValueError("Full tactics require fixed observable scaling and the exact saved action schema")
    if migrate:
        if target_dims != ACTION_DIMS:raise ValueError('resource action requires a separate detached checkpoint migration')
        if (old_normalization.get("kind") != "fixed_observable_scaling"
                or old_normalization.get("action_dimensions") != [9, 3, 4]
                or model.observation_space.shape != (PREFIX_DIMENSION,)
                or old_normalization.get("schema") != schema["prefix_schema"]):
            raise ValueError("Full-tactic migration requires original 8433/[9,3,4] prefix; repeated migration is forbidden")
        expected = {**old_normalization, "schema": schema, "action_dimensions": list(ACTION_DIMS)}
        if structural_normalization(expected) != structural_normalization(new_normalization):
            raise ValueError("Full-tactic migration cannot change other normalization semantics")
        return migrate_full_tactic_policy(model, observation_schema=schema,
            source_action_semantics=source_action_semantics_from_manifest(source_manifest))
    if (structural_normalization(old_normalization) != structural_normalization(new_normalization)
            or type(model.policy) is not FullTacticMaskablePolicy
            or model.policy.full_tactic_schema != schema
            or model.observation_space.shape != tuple(schema["flat_shape"])
            or tuple(model.action_space.nvec) != target_dims):
        raise ValueError("Full-tactic checkpoint/schema mismatch; old checkpoints require explicit --migrate-full-tactics")
    return None


def source_manifest(root: Path):
    paths = (sorted((root / "pvpbot2").glob("*.py")) + sorted((root / "pvpbot").rglob("*.py"))
             + sorted((root / "scripts").glob("*.py"))
             + [root / "requirements-lock.txt", root / "configs/actions/base_actions.toml"])
    return {str(path.relative_to(root)).replace("\\", "/"): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths if path.is_file()}


def public_configuration(root: Path):
    # Explicit whitelist: never serialize link tokens or arbitrary node status.
    allowed = {"schema", "node_id", "node_name", "rpc_port", "discovery_port", "host", "expected_project_root"}
    result = {}
    for name in ("dual_machine_link.json", "dual_machine_peer.json"):
        path = root / "configs/local" / name
        values = json.loads(path.read_text(encoding="utf-8-sig"))
        result[name] = {key: value for key, value in values.items() if key in allowed}
    return result


def require_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by the user; this entrypoint never falls back to CPU training")
    torch.set_num_threads(1)
    return {"torch": torch.__version__, "cuda_build": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0), "device": "cuda:0"}


def cuda_warmup(model):
    saved_rng = capture_rng_state()
    began = time.perf_counter()
    space = model.observation_space
    if isinstance(space, gym.spaces.Dict):
        observation = {key: np.zeros((1, *child.shape), dtype=child.dtype) for key, child in space.spaces.items()}
    else:
        observation = np.zeros((1, *space.shape), dtype=space.dtype)
    masks = np.ones((1, int(np.sum(model.action_space.nvec))), dtype=bool)
    model.policy.set_training_mode(False)
    with torch.no_grad():
        for _ in range(8):
            model.policy(obs_as_tensor(observation, model.device), action_masks=masks)
    torch.cuda.synchronize(model.device)
    elapsed = time.perf_counter() - began
    restore_rng_state(saved_rng)
    free, total = torch.cuda.mem_get_info(model.device)
    return {"seconds": elapsed, "free_gpu_bytes": free, "total_gpu_bytes": total,
            "allocated_gpu_bytes": torch.cuda.memory_allocated(model.device), "device_started": False}


class StopFileCallback(BaseCallback):
    def __init__(self, path: Path):
        super().__init__()
        self.path = path

    def _on_step(self):
        return not self.path.exists()


def baseline_action(kind, masks, rng, *, elapsed, next_roll_at, rhythm_period, rhythm_jitter):
    dimensions = [9, 3, 4]
    segments = np.split(masks, np.cumsum(dimensions)[:-1])
    if kind == "random":
        action, log_probability = [], 0.
        for mask in segments:
            legal = np.flatnonzero(mask)
            action.append(int(rng.choice(legal)))
            log_probability -= math.log(len(legal))
        return np.array(action), log_probability, next_roll_at
    action = np.array([0, 0, 0])  # Actual project: direction None, sprint keep, tactic None.
    for i, segment in enumerate(segments):
        if not segment[0]:
            legal = np.flatnonzero(segment)
            if len(legal) != 1:
                raise ExternalInterruption("baseline_none_is_not_legal")
            # A cadence intermediate is the already chosen direction, with
            # probability one; it is not a fresh baseline choice or release.
            action[i] = int(legal[0])
    if kind == "constant_light" and segments[2][2]:
        # Frozen D reference only: no movement, timing plan or RNG draw.
        # A masked Light (including maintenance/death tail) remains None.
        action[2] = 2
    if kind == "retreat":
        if segments[0][3]:
            action[0] = 3
        if segments[1][1]:
            action[1] = 1
    if kind == "rhythm" and elapsed >= next_roll_at:
        while elapsed >= next_roll_at:
            next_roll_at += rhythm_period * float(rng.uniform(1 - rhythm_jitter, 1 + rhythm_jitter))
        if segments[2][1]:
            action[2] = 1
    # None and the rhythm decision are deterministic given the baseline's own
    # recorded clock/schedule. This zero is an actual log(1), not missing data.
    return action, 0., next_roll_at


def validate_eval_trial_offset(mode, stage, trial_offset):
    if isinstance(trial_offset, bool) or not isinstance(trial_offset, int) or trial_offset < 0:
        raise ValueError("eval trial offset must be a nonnegative integer")
    if trial_offset and (mode != "evaluate" or stage != "D_pvp"):
        raise ValueError("nonzero eval trial offset is D_pvp evaluate-only")


def advance_eval_scenario_prefix(backend, trial_offset):
    """Consume the exact two D begin draws per skipped trial, never game steps.

    FullPVPBackend.begin_next_episode currently draws style index then opponent
    seed. Calling integers is essential: high=1 need not advance RNG state.
    This restores scenario/action stream indices, not previous physical state.
    """
    validate_eval_trial_offset("evaluate", backend.stage, trial_offset)
    if backend.active:
        raise RuntimeError("scenario offset requires closed battle boundary")
    if trial_offset:
        if not backend.opponent_styles:
            raise ValueError("D scenario styles unavailable")
        for _ in range(trial_offset):
            backend.rng.integers(len(backend.opponent_styles))
            backend.rng.integers(0, 2**31 - 1)
    return {"trial_offset": trial_offset, "skipped_scenarios": trial_offset,
            "scenario_rule": "D_begin_style_index_then_opponent_seed_v1" if trial_offset else "unshifted",
            "physical_state_replayed": False}


def frozen_first_choice_at_closed_boundary(policy, policy_device, captured, *, env, backend,
                                           kind, deterministic):
    """Recompute diagnostic probabilities only after battle control is closed.

    The observation/mask/action belong to the first actual decision. No current
    game state, later mask or replacement action enters this record. This is an
    extra frozen forward, never a new policy choice or an actuator request.
    """
    if (backend.active or not env.waiting_for_begin or getattr(env,'updating',False)
            or getattr(env,'_pending_action',None) is not None):
        raise RuntimeError('first-choice diagnostics require a closed battle boundary')
    # Separate aliases keep the diagnostic's local RNG guard independent of
    # the encompassing evaluation save/restore and its scenario lifecycle.
    from pvpbot2.checkpoint import capture_rng_state as capture_diagnostic_rng
    from pvpbot2.checkpoint import restore_rng_state as restore_diagnostic_rng
    rng = capture_diagnostic_rng({'scenario':backend.rng})
    try:
        with torch.no_grad():
            tensor=obs_as_tensor(captured['observation'],policy_device)
            distribution=policy.get_distribution(tensor,action_masks=captured['masks'])
            probabilities=distribution.distributions[2].probs[0].detach().cpu().numpy()
        action,masks=captured['action'],captured['masks']
        if len(probabilities) != masks.shape[1]-12:
            raise RuntimeError('first-choice tactical probabilities differ from captured mask dimensions')
        if kind=='model' and not deterministic:
            sampling_light_probability=float(probabilities[2])
        elif kind=='random':
            sampling_light_probability=float(masks[0,14])/int(masks[0,12:].sum())
        else:
            sampling_light_probability=float(action[2]==2)
        return {'action':action.tolist(),'light_selected':bool(action[2]==2),
            'model_tactic_probabilities':probabilities.tolist(),
            'model_light_probability':float(probabilities[2]),
            'sampling_light_probability':sampling_light_probability,
            'sampled_action_log_probability':captured['log_probability'],'mask':masks[0].tolist()}
    finally:
        restore_diagnostic_rng(rng,{'scenario':backend.rng})


def frozen_human_handoff_enabled(args, environ):
    """Only a dedicated frozen human evaluation can discard a stale proposal."""
    return (args.mode == 'evaluate' and args.stage == 'D_pvp'
            and tuple(args.opponent_styles) == ('human335_v1',)
            and tuple(args.eval_policies) == ('model',)
            and not args.live_human_ppo and environ.get('PVPBOT2_HUMAN_SAMPLE_HANDOFF') == '1')


def evaluate_frozen(model, env, backend, *, kinds, episodes, seed, deterministic,
                    rhythm_period, rhythm_jitter, stop_file, eval_trial_seconds=None, trial_offset=0,
                    frame_reference_lead_seconds=.2, inference_device="model", allow_stochastic_cpu=False):
    validate_eval_trial_offset("evaluate", backend.stage, trial_offset)
    if backend.active or not env.waiting_for_begin:
        raise RuntimeError("Evaluation requires a closed battle boundary")
    if "rhythm" in kinds and not (backend.stage == "A_roll" or
            (backend.stage == "D_pvp" and getattr(backend, "control_profile", None) == "roll_defense")):
        raise ValueError("Rhythm rolling baseline requires A_roll or D roll_defense")
    if "frame_reference" in kinds and not (backend.stage == "A_roll" or
            (backend.stage == "D_pvp" and getattr(backend, "control_profile", None) == "roll_defense")):
        raise ValueError("frame reference requires A_roll or D roll_defense frozen evaluation")
    if "constant_light" in kinds and backend.stage != "D_pvp":
        raise ValueError("constant_light reference is only defined for D_pvp frozen evaluation")
    if "retreat_hold" in kinds and (backend.stage != "D_pvp" or
            getattr(backend, "control_profile", None) not in {"joint_defense", "movement_defense", "mobile_defense_light"}):
        raise ValueError("retreat_hold requires D_pvp mobility frozen evaluation")
    from pvpbot2.evaluation_horizon import EvaluationHorizon
    horizon = EvaluationHorizon(backend, env, eval_trial_seconds)
    saved_rng = capture_rng_state({"scenario": backend.rng})
    updates_before = model._n_updates
    records = []
    model.policy.set_training_mode(False)
    from pvpbot2.stage_timing import StageTiming
    sampling_timing = StageTiming("frozen_evaluation_policy", slow_stage_s=.005,
                                 slow_cycle_s=.015, max_events=128)
    sampling_sequence, sampling_error = 0, None
    pending_first_choice=None
    boundary_first_choices=[]
    capture_reference_before = getattr(backend, "_capture_frame_reference_source", False)
    try:
        horizon.activate()
        from pvpbot2.frozen_inference import frozen_evaluation_policy
        inference_policy, policy_device = frozen_evaluation_policy(
            model, device=inference_device, deterministic=deterministic,
            allow_stochastic_cpu=allow_stochastic_cpu)
        inference_metadata = {"inference_device": str(policy_device),
                              "training_device": str(model.device),
                              "independent_frozen_policy_copy": inference_device == "cpu",
                              "cpu_inference_warmup": getattr(inference_policy, "cpu_inference_warmup", None),
                              "cpu_stochastic_evaluation_opt_in": allow_stochastic_cpu}
        for kind in kinds:
            backend._capture_frame_reference_source = kind == "frame_reference"
            # Only the private, frozen CPU copy can retain inference tensors.
            # Rollouts, the trainable policy and reference actions keep no_grad.
            fast_eval = (kind == "model" and inference_device == "cpu"
                         and (getattr(backend, "frozen_human_handoff", False)
                              or os.environ.get("PVPBOT2_FROZEN_CPU_INFERENCE") == "1"))
            evaluation_context = torch.inference_mode if fast_eval else torch.no_grad
            inference_metadata["frozen_cpu_inference_mode"] = bool(fast_eval)
            # Only the detached CPU evaluation copy may opt in. Keep the
            # original model, optimizer, other policies and control deadlines.
            native_roll = bool(fast_eval and allow_stochastic_cpu and not deterministic
                               and (getattr(backend, "frozen_human_handoff", False)
                                    or getattr(backend, "human_restart_profile", None))
                               and (getattr(backend, "jump_only_attached", False)
                                    or getattr(backend, "jump_policy_v2231b", None) is not None)
                               and inference_policy is not model.policy)
            if native_roll:
                inference_policy.frozen_human_native_roll = True
            inference_metadata["frozen_human_native_roll"] = native_roll
            inference_metadata["policy_sampling_rng"] = (
                "torch_cpu" if torch.device(policy_device).type == "cpu" else "torch_cuda"
            ) if kind == "model" and not deterministic else None
            evaluation_protocol = (
                "independent_trial_torch_cpu_action_rng_offset_v1" if trial_offset
                else "independent_trial_torch_cpu_action_rng_v1"
            ) if allow_stochastic_cpu and kind == "model" else (
                "independent_trial_action_rng_offset_v3" if trial_offset else "independent_trial_action_rng_v2")
            reference = ({"fixed_reference": "constant_light_v1",
                          "reference_definition": "direction_none_sprint_keep_light_each_legal_tick_else_none",
                          "reference_is_training_policy": False,
                          "reference_action_rng_draws": 0}
                         if kind == "constant_light" else {})
            if kind == "retreat_hold":
                from pvpbot2 import retreat_hold_reference
                reference = retreat_hold_reference.metadata()
            if kind == "spacing_reference":
                from pvpbot2 import spacing_reference
                reference = spacing_reference.metadata()
            if kind == "frame_reference":
                reference = dict(fixed_reference="current_internal_frame_lead_one_request_v1",
                    reference_definition="one_roll_request_per_observed_attack_instance_at_table_lead",
                    reference_lead_seconds=frame_reference_lead_seconds,
                    reference_is_training_policy=False, reference_action_rng_draws=0,
                    source_binding="exact_current_decision_sample",
                    same_instance_multiple_rolls=False, future_release_prediction=False)
            backend.rng.bit_generator.state = np.random.default_rng(seed).bit_generator.state
            scenario_prefix = advance_eval_scenario_prefix(backend, trial_offset)
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed + 1907)
            # Equal full-HP starting condition for each frozen policy block.
            # Physical stamina/HP thereafter follows backend trial rules.
            backend.need_reset = True
            backend.emit("execution_mode", mode="evaluation", policy_kind=kind,
                         policy_version=model.boundary_policy_version, evaluation_seed=seed,
                         trial_seconds=horizon.actual_seconds, evaluation_trial_seconds=horizon.actual_seconds,
                         deterministic=deterministic if kind == "model" else None,
                         evaluation_protocol=evaluation_protocol,
                         evaluation_resume=scenario_prefix, **inference_metadata, **reference)
            rows = []
            for trial_in_this_call in range(episodes):
                trial = trial_offset + trial_in_this_call
                if stop_file.exists():
                    raise ExternalInterruption("evaluation_stop_file")
                # A one-tick duration difference must not shift every later
                # trial's stochastic choices. Each trial owns a fixed stream.
                action_seed=seed+trial*100003
                torch.manual_seed(action_seed)
                rng=np.random.default_rng(action_seed+1907)
                observation = env.begin_next_episode(model.boundary_policy_version)
                began = env.latest_frame.sampled_at
                next_roll_at = 0. if kind in {"constant_light", "frame_reference", "retreat_hold", "spacing_reference"} else float(rng.uniform(0, rhythm_period))
                total_reward = 0.
                action_counts = None  # Size follows the saved policy's tactical head.
                first_choice = None
                pending_first_choice = None
                steps = 0
                if kind == "frame_reference":
                    from pvpbot2.frame_reference import FrameRollReference
                    frame_reference = FrameRollReference(backend.frames, frame_reference_lead_seconds)
                while True:
                    if stop_file.exists():
                        raise ExternalInterruption("evaluation_stop_file")
                    sampling_timing.begin_cycle(sampling_sequence)
                    sampling_sequence += 1
                    sampling_timing.enter("action_masks")
                    masks = env.action_masks()
                    forced_none = prepare_forced_none_sampling(
                        backend, masks[0], decision_committed_at=env.clock())
                    with evaluation_context():
                        sampling_timing.enter("observation_to_tensor")
                        obs_tensor = obs_as_tensor(observation, policy_device)
                        sampling_timing.enter("policy_forward_or_reference")
                        if kind == "model":
                            from pvpbot2.boundary_ppo import infer_masked_boundary_policy
                            if getattr(backend, 'jump_policy_v2231b', None) is not None:
                                action_tensor, values, log_probs = backend.jump_policy_v2231b.infer(
                                    inference_policy, obs_tensor, masks, deterministic)
                            elif hasattr(inference_policy, 'infer_v2230'):
                                action_tensor, values, log_probs = inference_policy.infer_v2230(
                                    obs_tensor, deterministic=deterministic, action_masks=masks)
                            else:
                                action_tensor, values, log_probs = infer_masked_boundary_policy(
                                    inference_policy, obs_tensor, deterministic=deterministic, action_masks=masks)
                            sampling_timing.enter("host_action_and_log_probability")
                            action = action_tensor.cpu().numpy()[0]
                            log_probability = float(log_probs[0].item())
                        elif kind == "frame_reference":
                            values = inference_policy.predict_values(obs_tensor)
                            source_row = getattr(backend, "_frame_reference_source", None)
                            if (source_row is None or source_row["sample_id"] != env.latest_frame.sample_id
                                    or source_row["read_ended"] != env.latest_frame.sampled_at):
                                raise ExternalInterruption("frame_reference_source_not_current_decision_sample")
                            action, reference_proof = frame_reference.act(source_row['enemy'], masks[0],
                                now=source_row['read_ended'])
                            log_probability = 0.
                            if reference_proof is not None:
                                backend.emit("frame_reference_request",
                                    source_sample_id=source_row["sample_id"], **reference_proof)
                        elif kind == "spacing_reference":
                            values = inference_policy.predict_values(obs_tensor)
                            distribution = inference_policy.get_distribution(obs_tensor,action_masks=masks)
                            def legal_spacing_light(direction,sprint):
                                d = torch.as_tensor([direction],device=policy_device)
                                s = torch.as_tensor([sprint],device=policy_device)
                                return not bool(distribution._blocked_for(d,s)[0].item())
                            if np.array_equal(np.flatnonzero(masks[0]),[0,9,12]):
                                action,proof = np.zeros(3,dtype=np.int64),dict(reason='only_None_available')
                            else:
                                state = spacing_reference.source(backend.local.row,
                                    frame=env.latest_frame,frames=backend.frames)
                                action,proof = spacing_reference.action(masks[0],**state,
                                    light_combination_allowed=legal_spacing_light)
                            backend.emit('spacing_reference_decision',
                                source_sample_id=env.latest_frame.sample_id,
                                sampled_action=action.tolist(),**proof)
                            log_probability = 0.
                        elif kind == "retreat_hold":
                            values = inference_policy.predict_values(obs_tensor)
                            frame = env.latest_frame
                            try:
                                distance = retreat_hold_reference.current_distance(backend.local.row,
                                    sample_id=frame.sample_id, sampled_at=frame.sampled_at,
                                    episode_id=frame.episode_id)
                                action = retreat_hold_reference.action(masks[0], distance_m=distance)
                            except ValueError as error:
                                raise ExternalInterruption(str(error)) from error
                            log_probability = 0.
                        else:
                            values = inference_policy.predict_values(obs_tensor)
                            action, log_probability, next_roll_at = baseline_action(
                                kind, masks[0], rng, elapsed=env.clock() - began, next_roll_at=next_roll_at,
                                rhythm_period=rhythm_period, rhythm_jitter=rhythm_jitter)
                        if steps == 0:
                            sampling_timing.enter("first_choice_capture")
                            action_counts = [0] * (masks.shape[1]-12)
                            pending_first_choice={'observation':copy.deepcopy(observation),
                                'masks':masks.copy(),'action':action.copy(),'log_probability':log_probability,
                                'trial':trial,'policy_kind':kind,'episode_id':env.latest_frame.episode_id,
                                'source_sampled_at':env.latest_frame.sampled_at}
                    sampling_timing.enter("host_value_and_mask")
                    value_estimate, recorded_mask = float(values[0].item()), masks[0].copy()
                    inference_completed_at = env.clock()
                    verify_forced_none_sampling(
                        backend, forced_none, action=action,
                        log_probability=log_probability, mask=recorded_mask,
                        inference_completed_at=inference_completed_at)
                    sampling_timing.enter("record_policy_sample")
                    backend.record_policy_sample(action=action, log_probability=log_probability,
                        value_estimate=value_estimate, mask=recorded_mask,
                        policy_version=model.boundary_policy_version,
                        sampled_at=(forced_none["decision_committed_at"]
                                    if forced_none is not None else env.clock()))
                    if forced_none is not None:
                        backend.emit_forced_none_sampling(
                            forced_none, inference_completed_at=inference_completed_at)
                    sampling_timing.end_cycle()
                    observation, rewards, dones, infos = env.step(action[None, :])
                    total_reward += float(rewards[0])
                    if not infos[0].get('frozen_human_miss'):
                        action_counts[int(action[2])] += 1
                    steps += 1
                    if dones[0]:
                        diagnostic_started=time.perf_counter()
                        first_choice=frozen_first_choice_at_closed_boundary(inference_policy,policy_device,
                            pending_first_choice,env=env,backend=backend,kind=kind,deterministic=deterministic)
                        boundary_first_choices.append({key:pending_first_choice[key] for key in
                            ('trial','policy_kind','episode_id','source_sampled_at')} | {
                            'boundary':'completed_episode','first_choice':first_choice,
                            'diagnostic_seconds':time.perf_counter()-diagnostic_started})
                        pending_first_choice=None
                        metrics = copy.deepcopy(backend.episodes[-1])
                        rows.append({"trial": trial, "trial_in_this_call": trial_in_this_call,
                                     "policy_kind": kind, "episode_id": env.latest_frame.episode_id,
                                     "action_seed": action_seed,
                                     "evaluation_trial_seconds": horizon.actual_seconds,
                                     "return": total_reward, "steps": steps, "tactic_requests": action_counts,
                                     "first_choice": first_choice,
                                     "combat_seconds": env.latest_frame.sampled_at - began, "actual_metrics": metrics})
                        break
            seconds = sum(row["combat_seconds"] for row in rows)
            damage_dealt = [float(row["actual_metrics"]["damage_dealt"]) for row in rows]
            damage_taken = [float(row["actual_metrics"]["damage_taken"]) for row in rows]
            records.append({"policy_kind": kind, "episodes": episodes, "seed": seed,
                            "evaluation_trial_seconds": horizon.actual_seconds,
                            "evaluation_protocol": evaluation_protocol,
                            "evaluation_resume": scenario_prefix,
                            "decision": ("deterministic" if deterministic else "stochastic") if kind == "model"
                                        else {"random": "uniform_legal", "noop": "deterministic_noop", "rhythm": "private_clock_schedule",
                                              "constant_light": "deterministic_legal_light_reference",
                                              "frame_reference": "observed_table_lead_reference_not_learning",
                                              "retreat_hold": "deterministic_legal_5m_retreat_hold_reference",
                                              "spacing_reference": "fixed_observed_spacing_teaching_reference_not_learning",
                                              "retreat": "deterministic_S_sprint_reference"}[kind],
                            "model_n_updates": updates_before, "policy_version": model.boundary_policy_version,
                            "mean_return": float(np.mean([row["return"] for row in rows])),
                            "mean_damage_dealt": float(np.mean(damage_dealt)), "mean_damage_taken": float(np.mean(damage_taken)),
                            "first_choice_count": len(rows),
                            "first_choice_light_rate": float(np.mean([row["first_choice"]["light_selected"] for row in rows])),
                            "mean_first_choice_model_light_probability": float(np.mean([row["first_choice"]["model_light_probability"] for row in rows])),
                            "mean_first_choice_sampling_light_probability": float(np.mean([row["first_choice"]["sampling_light_probability"] for row in rows])),
                            "roll_request_rate_per_second": sum(row["tactic_requests"][1] for row in rows) / max(seconds, 1e-9),
                            "roll_rate_basis": "sampled requests; actual animations must be checked in backend traces",
                            "rhythm_period_seconds": rhythm_period if kind == "rhythm" else None,
                            "rhythm_frequency_match": "not_assumed_compare_actual_request_and_animation_rates" if kind == "rhythm" else None,
                            "baseline_critic": "frozen model diagnostic value; no baseline value is invented",
                            "development_validation_only": True, "rows": rows, **inference_metadata, **reference})
        assert model._n_updates == updates_before
        return records
    except BaseException as error:
        sampling_error = f"{type(error).__name__}: {error}"
        env.stop("frozen_evaluation_interrupted")
        if pending_first_choice is not None:
            boundary_first_choices.append({'boundary':'interrupted_diagnostic_not_computed',
                'captured_first_choice':pending_first_choice})
        raise
    finally:
        try:
            # The exception path has already requested paired stop. Never
            # rewrite the deadline/configuration of a live unfinished trial.
            horizon.restore()
        finally:
            backend._capture_frame_reference_source = capture_reference_before
            restore_rng_state(saved_rng, {"scenario": backend.rng})
            model._last_obs = None
            model._last_episode_starts = np.ones(1, dtype=bool)
            sampling_timing.end_cycle(error=sampling_error)
            # Only persist after the completed boundary or exception stop.
            # No additional log file IO is introduced between live samples.
            if hasattr(backend, "output") and not backend.active:
                try:
                    write_json(Path(backend.output) / "frozen_inference_timing.json",
                        {"inference_device_requested": inference_device,
                         "first_choice_diagnostic_phase":"completed_episode_closed_boundary_only",
                         "first_choice_diagnostics":boundary_first_choices,
                         "last_source_pipeline_on_failure":(None if sampling_error is None else {
                             "frame_build":getattr(backend,"frame_build_timing",None),
                             "step_build":getattr(backend,"step_build_timing",None),
                             "local_tick":getattr(getattr(backend,"local",None),"last_tick_timing",None)}),
                         "error": sampling_error, "timing": sampling_timing.snapshot()})
                except OSError as diagnostic_error:
                    print(f"Frozen inference timing write failed: {diagnostic_error}", file=sys.stderr, flush=True)


def validate_light_wait_scope(args):
    if args.append_light_wait_observation and (args.stage != "D_pvp"
            or args.control_profile != "mobile_defense_light" or not args.resume
            or args.movement_decision_seconds <= 0 or args.sprint_decision_seconds <= 0):
        raise ValueError("Disabled-wait padding needs a resumed D mobile combat model with both movement clocks")
    if (not math.isfinite(args.light_wait_seconds) or not 0 <= args.light_wait_seconds <= 2
            or args.light_wait_seconds and (args.stage != "D_pvp"
                or args.control_profile != "mobile_defense_light"
                or not 0 < args.movement_decision_seconds <= 2
                or not 0 < args.sprint_decision_seconds <= 2)):
        raise ValueError("Light wait needs D mobile_defense_light, both movement clocks, and finite duration in (0,2]; zero disables it")
    if args.migrate_light_wait_observation and (not args.resume or not args.light_wait_seconds
            or args.migrate_lifecycle_observation or args.migrate_defense_observation
            or args.migrate_defense_semantics or args.migrate_defense_turn):
        raise ValueError("Light wait migration needs one resumed mobile combat model and no simultaneous layout/architecture migrations")
    if args.light_wait_mode == "explicit" and (not args.light_wait_seconds or not args.resume):
        raise ValueError("Explicit Light wait needs an enabled wait and a resumed model")
    if args.initialize_explicit_light_wait and (args.light_wait_mode != "explicit"
            or args.migrate_light_wait_observation or args.migrate_lifecycle_observation
            or args.migrate_defense_observation or args.migrate_defense_semantics or args.migrate_defense_turn):
        raise ValueError("Explicit wait initialization needs its own resumed 7930-model migration")
    if (not math.isfinite(args.initial_none_logit_shift)
            or not math.isfinite(args.initial_wait_to_none_odds) or args.initial_wait_to_none_odds <= 0):
        raise ValueError("Explicit wait prior needs a finite None shift and positive finite Wait/None odds")
    if not args.initialize_explicit_light_wait and (args.initial_none_logit_shift != 0
            or args.initial_wait_to_none_odds != .25):
        raise ValueError("Explicit wait prior values require the one-time initialization flag")


def validate_full_tactics_scope(args):
    config = getattr(args, "full_tactics_config", None)
    migrate = getattr(args, "migrate_full_tactics", False)
    if getattr(args,'migrate_attack_facing_rule',False) and (config is None or args.resume is None):
        raise ValueError('--migrate-attack-facing-rule requires --full-tactics-config and --resume')
    if getattr(args,'migrate_heavy_tap_scope',False) and (config is None or args.resume is None):
        raise ValueError('--migrate-heavy-tap-scope requires --full-tactics-config and --resume')
    if migrate and (config is None or args.resume is None):
        raise ValueError("--migrate-full-tactics requires --full-tactics-config and --resume")
    if config is None:
        return
    if (args.stage != "D_pvp" or args.control_profile != "mobile_defense_light"
            or args.start_protocol != "armed_commit_v2" or args.resume is None):
        raise ValueError("Full tactics require resumed D_pvp mobile_defense_light armed_commit_v2")
    if (args.animation_vocabulary is None or not args.animation_action_contract
            or not args.sprint_attack_direction_gate):
        raise ValueError("Full tactics require animation vocabulary, animation action contract and sprint attack direction gate")
    if args.light_wait_seconds != 0 or args.light_wait_mode != "none":
        raise ValueError("Full tactics do not allow a None/Light wait extension")
    if any(getattr(args, name, False) for name in (
            "migrate_lifecycle_observation", "migrate_defense_observation", "migrate_defense_semantics",
            "migrate_defense_turn", "migrate_light_wait_observation", "initialize_explicit_light_wait")):
        raise ValueError("Full tactics require an isolated migration; other schema/architecture migrations are forbidden")
    if args.sprint_hold_odds_multiplier is not None:
        raise ValueError("Full tactics cannot combine migration/resume with a separate sprint-prior rewrite")


def load_full_tactics_configuration(args):
    """Read public action configuration once, preserving its exact file hash."""
    if getattr(args, "full_tactics_config", None) is None:
        return None, None
    path = (args.root / args.full_tactics_config).resolve(strict=True)
    raw = path.read_bytes()
    config = json.loads(raw.decode("utf-8-sig"))
    if not isinstance(config, dict):
        raise ValueError("Full-tactics config must be a public JSON object")
    return config, {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(),
                    "config": copy.deepcopy(config)}


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--mode", choices=["train", "evaluate"], default="train")
    result.add_argument("--stage", choices=["P0_attack", "A_roll", "D_pvp"], default="P0_attack")
    result.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    result.add_argument("--output", type=Path)
    result.add_argument("--resume", type=Path)
    result.add_argument("--full-tactics-config", type=Path,
                        help="Explicit public full-tactic configuration; resumed categorical D model only")
    result.add_argument("--migrate-full-tactics", action="store_true",
                        help="One-time detached 8433/[9,3,4] to appended/[9,3,15] migration; preserve old Adam")
    result.add_argument('--migrate-attack-facing-rule',action='store_true',
                        help='Explicit full15 action-rule migration to configured source-facing limits; discard old rollout, keep weights/Adam')
    result.add_argument('--migrate-heavy-tap-scope',action='store_true',
                        help='Explicit full15 HeavyTap-only Run/Jump scope; discard old rollout, preserve weights/Adam')
    result.add_argument("--append-lifecycle-observation", action="store_true",
                        help="P0/A regression using the four appended D lifecycle observations")
    result.add_argument("--append-defense-observation", action="store_true",
                        help="A/P0 also append four zero movement clocks, preserving the current 7926 model")
    result.add_argument("--migrate-lifecycle-observation", action="store_true",
                        help="Explicitly pad a resumed 7918-feature model/Adam into the 7922-feature layout")
    result.add_argument("--opponent-opening-flame-spear", action="store_true",
                        help="Before every D round: one peer maintenance SkillTap, verified buff/idle; opening HP loss excluded from reward")
    result.add_argument("--opponent-styles", nargs="+", choices=["human335_v1", "pressure", "pressure_r1_followup", "pressure_r1_followup_committed", "stationary_r1_followup", "stationary_r1_followup_mixed", "stationary_r1_followup_reengage", "stationary_light_spam_v1", "stationary_light_roll_v1", "stationary_light_roll_stamina_v2", "stationary_light_roll_distance_stamina_v3", "close_mixed_attacks", "close_mixed_release_focus_v1", "close_mixed_timing_focus_v1", "close_backstep_r1_only_v1", "close_mixed_hands_v1", "close_mixed_hands_v2", "close_mixed_hands_mobile_v1", "twohand_greatsword_mobile_v1", "random_mobile_light_roll_v1", "random_mobile_light_roll_jump_v1", "random_mobile_light_roll_no_chase_v1", "random_mobile_retreat_roll_v1", "spacing_punish", "spacing_punish_v2", "delay_mix", "frozen_model", "frame_coverage_v1", "passive_retreat4_v1", "mirror_breakaway_v1", "roll_counter_v1", "roll_counter_no_facing_v1"], default=["pressure"])
    result.add_argument("--frozen-opponent-bundle", type=Path,
                        help="D-only public JSON binding an immutable actor and paired equipment evidence")
    result.add_argument("--start-protocol", choices=["legacy", "armed_commit_v2"], default="legacy",
                        help="D opening protocol; keep legacy and armed-commit comparisons separate")
    result.add_argument("--max-round-seconds", type=float, default=180,
                        help="D external-interruption limit, never a fabricated terminal or draw")
    result.add_argument("--control-profile", choices=["standard", "joint_defense", "roll_defense", "movement_defense", "mobile_defense_light"], default="standard")
    result.add_argument("--roll-timing-gate", action="store_true",
                        help="D-only: permit Roll only when predicted mandatory iframes cover a remaining melee Attack segment")
    result.add_argument("--roll-timing-config", type=Path,
                        help="Explicit public JSON timing calibration; requires --roll-timing-gate")
    result.add_argument("--training-start-distances-m", nargs="+", type=float, default=None,
                        help="Sample paired opening distances during PPO collection. Evaluation uses --defense-start-distance.")
    result.add_argument("--defense-start-distance", type=float, default=1.0,
                        help="Defense initial placement target in metres, from 0.5 to 4; not a policy feature")
    result.add_argument("--defense-seconds", type=float, default=12.,
                        help="Finite defense active horizon, followed by continuous paired quiet tail")
    result.add_argument("--defense-live-settlement", action="store_true",
                        help="D roll_defense or joint_defense: retain policy defense against committed attacks during alive time-limit settlement")
    result.add_argument('--direction-on-roll-window', action='store_true',
                        help='Open direction cadence on the current observed roll timing window; all tactic/turn masks stay active')
    result.add_argument('--post-opening-spacing', action='store_true',
                        help='Restore declared scenario distance after opening Flame Spear, preserving actual HP and buff')
    result.add_argument("--movement-decision-seconds", type=float, default=0.,
                        help="Opt-in slower direction choices; tactics and real HP remain 50ms")
    result.add_argument("--sprint-decision-seconds", type=float, default=0.)
    result.add_argument("--light-wait-seconds", type=float, default=0.,
                        help="Opt-in mobile combat: choosing None while Light is legal waits this long before another Light; Roll remains 50ms")
    result.add_argument("--append-light-wait-observation", action="store_true",
                        help="Retain the 7930 layout with four zero wait features when wait duration is zero; no action delay")
    result.add_argument('--movement-feedback-observation', action='store_true',
                        help='Use explicitly migrated former zero-Wait columns for observed motion and obstruction feedback')
    result.add_argument('--far-distance-cost-hp-per-second', type=float, default=0.)
    result.add_argument('--attack-whiff-cost-hp', type=float, default=0.)
    result.add_argument('--far-forward-direction-limit', type=float)
    result.add_argument('--far-forward-turn-mode', choices=('neutral_guard','strict_forward'), default='neutral_guard')
    result.add_argument("--animation-action-contract", action="store_true",
                        help="D mobile combat: track requested animation confirmation and require nearby known cancel windows")
    result.add_argument("--action-window-lead-seconds", type=float, default=.05,
                        help="Dodge only: open one nominal decision period before its own cancel window; avoidance gate still required")
    result.add_argument("--light-action-window-lead-seconds", type=float, default=.05,
                        help="RightAttack only: open one nominal 50ms decision period before its own cancel window")
    result.add_argument("--action-confirmation-timeout-seconds", type=float, default=.35)
    result.add_argument("--observed-light-candidates", action="store_true",
                        help="Opt-in current-context Light identity evidence; observation only, no action restrictions")
    result.add_argument("--animation-vocabulary", type=Path, default=None,
                        help="Frozen categorical animation vocabulary manifest; requires explicitly migrated checkpoint")
    result.add_argument("--sprint-attack-direction-gate", action="store_true",
                        help="Observed running: Light/Heavy only with current and sampled W/WA/WD")
    result.add_argument("--export-first-rollout-diagnostics", action="store_true",
                        help="Save one closed native PPO batch before optimization, for read-only gradient/probability diagnosis")
    result.add_argument("--export-each-rollout-diagnostics", action="store_true",
                        help="Save each closed native PPO batch for read-only diagnosis; never replay these rows")
    result.add_argument("--learner-roll-retap-gap-seconds", type=float, choices=[.010,.020], default=.010,
                        help="D learner Space release-to-repress gap; mechanical input setting, not a None/action delay")
    result.add_argument("--light-wait-mode", choices=["none", "explicit"], default="none",
                        help="Explicit mode keeps None instantaneous and offers logical slot3 WaitLight, never a Heavy key")
    result.add_argument("--initialize-explicit-light-wait", action="store_true",
                        help="One-time detached migration of unused slot3 to WaitLight with a declared trainable prior")
    result.add_argument("--initial-none-logit-shift", type=float, default=0.,
                        help="One-time trainable None bias shift; never a runtime probability floor")
    result.add_argument("--initial-wait-to-none-odds", type=float, default=.25)
    result.add_argument("--light-wait-prior-evidence", default="runs/analysis/symmetric_combat_001/light_wait_first_update_review/REPORT.md")
    result.add_argument("--migrate-light-wait-observation", action="store_true",
                        help="Explicitly append four observable voluntary-Light-wait features to a 7926 model")
    result.add_argument("--sprint-cadence-mode", choices=["periodic", "hold_dwell"], default="periodic",
                        help="Explicit D mobile attack/defense: hold_dwell permits release after the observed minimum hold; Keep never rearms")
    result.add_argument("--sprint-turn-guard", action="store_true",
                        help="Mobile D: while Space held, adjacent 45-degree directions/None only; three 50ms neutral frames release heading")
    result.add_argument("--sprint-guarded-neutral-roll", action="store_true",
                        help="Explicit execution change: None+Roll retains restricted source sprint heading instead of hidden W")
    result.add_argument("--migrate-defense-observation", action="store_true",
                        help="Explicitly append four observable movement-clock features to a 7922 model")
    result.add_argument("--migrate-defense-semantics", action="store_true",
                        help="Explicit zero-initialized current frame semantic residual branch")
    result.add_argument("--migrate-defense-turn", action="store_true",
                        help="Explicit zero-initialized advisory held-input direction residual; no action mask")
    result.add_argument("--sprint-hold-odds-multiplier", type=float,
                        help="One-time trainable sprint Hold bias initialization on detached resumed model")
    result.add_argument("--sprint-prior-evidence", type=str,
                        help="Local calibration/evaluation evidence for the explicit sprint prior")
    result.add_argument("--seed", type=int, default=11)
    result.add_argument("--batches", type=int, default=1)
    result.add_argument("--steps-per-batch", type=int, default=512)
    result.add_argument("--minibatch-size", type=int, default=64)
    result.add_argument("--epochs", type=int, default=4)
    result.add_argument("--gae-lambda", type=float,
                        help="Explicit native GAE override at a fresh boundary; no reward shaping")
    result.add_argument("--gamma", type=float, default=None,
                        help="Explicit native discount in (0,1] at a fresh boundary; omitted inherits checkpoint or constructor gamma")
    result.add_argument("--learning-rate", type=float, default=None,
                        help="Train-only explicit constant native SB3 optimizer learning rate; preserves weights and Adam state")
    result.add_argument("--target-kl", type=float, default=None,
                        help="Train-only native PPO approximate-KL early stopping; omitted preserves checkpoint setting")
    result.add_argument("--entropy-coef", type=float, default=None,
                        help="Train-only finite nonnegative native PPO entropy coefficient; omitted preserves checkpoint setting")
    result.add_argument("--direction-entropy-multiplier", type=float, default=None,
                        help="Train-only extra masked direction entropy weight; default preserves saved setting, no action/reward changes")
    result.add_argument("--roll-request-cost", type=float, default=0.,
                        help="Explicit small per-request cost in the recorded native reward units")
    result.add_argument("--frame-wait-cost-per-second", type=float, default=0.,
                        help="D roll_defense only: explicit wait preference min(.02, coefficient * max(0, next Attack seconds-.30)); not a hit predictor")
    result.add_argument("--rolling-roll-request-cost", type=float, default=0.,
                        help="D roll_defense only: additional cost when the sampled Roll request's exact source self clock still shows the verified common Roll family")
    result.add_argument("--rolling-roll-request-cost-scope",
                        choices=["any_rolling", "ended_current_attack_windows", "current_iframe_covers_attack"], default="any_rolling",
                        help="D roll_defense only: ended_current_attack_windows charges after every complete source-enemy Attack window; current_iframe_covers_attack also charges when the current mandatory self iframe covers every remaining source-enemy Attack window with a 1/30s margin")
    result.add_argument("--reward-objective", choices=["profile_default", "hp_and_stumble", "hp_and_stumble_roll",
                        "hp_stumble_roll_and_outcome_v1"], default="profile_default",
                        help="D hp_and_stumble uses real dealt/taken HP with zero outcome bonuses; hp_and_stumble_roll also requires positive --roll-request-cost; hp_stumble_roll_and_outcome_v1 preserves those costs and adds one terminal win +1/loss -1 (simultaneous/time-limit/interrupt bonus 0)")
    result.add_argument("--turn-stumble-onset-cost", type=float, default=0.,
                        help="D-only cost per reliable observed new turn-stumble animation instance")
    result.add_argument("--guard-break-cost-hp", type=float, default=None,
                        help="D-only HP-equivalent cost per verified own GuardBreak instance; omitted inherits resume, old checkpoints default to 0")
    result.add_argument("--turn-stumble-animation-ids", type=int, nargs="+", default=[],
                        help="Explicit locally verified internal animation IDs, required for nonzero stumble cost")
    result.add_argument("--roll-attack-animation-gate", action=argparse.BooleanOptionalAction, default=True,
                        help="User hard rule: allow Roll only when fresh enemy A or B is a table-confirmed direct Attack animation; --no-roll-attack-animation-gate is historical diagnostic only")
    result.add_argument("--eval-episodes", type=int, default=8)
    result.add_argument("--eval-policies", nargs="+", choices=["noop", "random", "rhythm", "model", "constant_light", "retreat", "retreat_hold", "spacing_reference", "frame_reference"], default=["model"],
                        help="constant_light is a D-only --mode evaluate reference; never a training policy")
    result.add_argument("--eval-every", type=int, default=1)
    result.add_argument("--skip-initial-evaluation", action="store_true",
                        help="Training only: reuse a separately recorded initial frozen evaluation; keep scheduled post-update evaluations")
    result.add_argument("--freeze-frame-timing-features", action="store_true",
                        help="Explicit imitated roll-defense continuation: freeze the two semantic input-layer parameters; actor output and critic still train, scope survives checkpoint resume")
    result.add_argument("--eval-seed", type=int, default=90311)
    result.add_argument("--eval-trial-offset", type=int, default=0,
                        help="D evaluate-only nonnegative trial index offset; restores RNG indices, not physical replay")
    result.add_argument("--deterministic-evaluation", action="store_true")
    result.add_argument("--eval-inference-device", choices=["model", "cpu"], default="model",
                        help="Optional CPU evaluation copy; requires deterministic evaluation or explicit CPU stochastic opt-in")
    result.add_argument("--cpu-stochastic-evaluation", action="store_true",
                        help="Explicit CPU stochastic frozen protocol; requires CPU inference and no deterministic-evaluation")
    result.add_argument("--rollout-inference-device", choices=["model", "cpu"], default="model",
                        help="Optional per-batch CPU sampling copy; PPO/Adam stay on CUDA; uses saved torch CPU RNG")
    result.add_argument("--python-switch-interval", type=float, default=None,
                        help="Optional Python thread switch interval in seconds for this process scope; restored on exit")
    result.add_argument("--hp-micro-source", choices=["thread", "process"], default="thread",
                        help="Local learner HP sampling source; peer node configuration is independent")
    result.add_argument("--partner-hp-micro-source", choices=["thread", "process"], default="thread",
                        help="Explicit paired worker HP source; forwarded at worker startup, not a node configuration rewrite")
    result.add_argument("--rhythm-period-seconds", type=float, default=.8)
    result.add_argument("--rhythm-jitter-fraction", type=float, default=.1)
    result.add_argument("--frame-reference-lead-seconds", type=float, default=.2)
    result.add_argument("--trial-seconds", type=float)
    result.add_argument("--eval-trial-seconds", type=float,
                        help="A only: closed-boundary frozen horizon override; default uses training trial seconds")
    result.add_argument("--attack-delay-min", type=float, default=.6)
    result.add_argument("--attack-delay-max", type=float, default=1.4)
    result.add_argument("--blank-probability", type=float, default=.2)
    result.add_argument("--a-opponent-style", choices=["single_light", "defense_random_light"], default="single_light",
                        help="A frozen opponent: single attempt or continuous random opportunities with natural approach")
    result.add_argument("--attack-interval-min", type=float, default=.95)
    result.add_argument("--attack-interval-max", type=float, default=1.5)
    result.add_argument("--max-observation-age-seconds", type=float, default=.075)
    result.add_argument("--control-period-seconds", type=float, default=.05,
                        help="Explicit fixed learner sampling period; opponent period is unchanged")
    result.add_argument("--migrate-control-period", action="store_true",
                        help="Explicit same-layout fixed-time history/discount migration of a resumed full-tactic model")
    result.add_argument("--max-step-gap-seconds", type=float, default=.075)
    result.add_argument("--max-tail-steps", type=int,
                        help="Collector fault bound; defaults to the complete D round+tail horizon, or 2000 for P0/A")
    result.add_argument("--no-capture", action="store_true")
    result.add_argument("--live-human-ppo", action="store_true")
    result.add_argument("--record-human-ppo", action="store_true")
    result.add_argument("--no-nvidia-smi", action="store_true", help="Skip optional 3-second-limit GPU telemetry query")
    result.add_argument("--stop-file", type=Path)
    result.add_argument("--validate-only", action="store_true", help="Allocate/warm CUDA and verify schema; never start devices")
    result.add_argument("--human-clone-contract", action="store_true")
    return result


def validate_human_mode(args):
    recording = getattr(args, "record_human_ppo", False)
    if recording and not args.live_human_ppo:
        raise ValueError("录制开关只适用于人工陪练训练")
    if args.live_human_ppo:
        if (args.mode != 'train' or args.stage != 'D_pvp' or args.opponent_styles != ['human335_v1']
                or args.no_capture == recording or args.eval_episodes or args.opponent_opening_flame_spear
                or args.frozen_opponent_bundle or args.human_clone_contract or not args.resume
                or os.environ.get('PVPBOT_TRAINING_ALTERNATE_FROZEN_BUNDLE')):
            raise ValueError('人工陪练仅允许主机续训，陪练不得运行策略，录制须显式启用')
    elif 'human335_v1' in args.opponent_styles and (args.mode != 'evaluate' or args.opponent_styles != ['human335_v1']):
        raise ValueError('human capture requires frozen evaluate mode and a single human partner')


def main(argv=None):
    args = parser().parse_args(argv)
    validate_human_mode(args)
    if args.live_human_ppo:
        from pvpbot2.practice_pacing import apply
        apply(args,os.environ.get("PVPBOT_HUMAN_FINISH_AT"))
    from pvpbot2.process_scheduling import TrainerPriority
    trainer_priority = TrainerPriority(os.environ.get('PVPBOT2_TRAINER_PRIORITY', 'normal'))
    requested = args.python_switch_interval
    if requested is not None and (not math.isfinite(requested) or requested <= 0):
        raise ValueError("Python switch interval must be finite and positive")
    original = sys.getswitchinterval()
    hp_source_key = "PVPBOT2_HP_MICRO_SOURCE"
    original_hp_source = os.environ.get(hp_source_key)
    partner_hp_source_key = "PVPBOT2_PARTNER_HP_MICRO_SOURCE"
    original_partner_hp_source = os.environ.get(partner_hp_source_key)
    timer_api = None
    runtime_metadata = {"schema": "python_thread_switch_interval_experiment_v1",
                        "original_seconds": original, "requested_seconds": requested,
                        "effective_seconds": original, "restored_seconds": None,
                        "scope": "current_training_process_main_only",
                        "control_period_and_safety_guards_changed": False,
                        "hp_micro_source": {"requested": args.hp_micro_source,
                            "environment_variable": hp_source_key, "original": original_hp_source,
                            "local_only": True, "restored": False},
                        "partner_hp_micro_source": {"requested": args.partner_hp_micro_source,
                            "environment_variable": partner_hp_source_key, "original": original_partner_hp_source,
                            "forwarded_as_worker_argument": True, "restored": False}}
    try:
        runtime_metadata['trainer_priority'] = trainer_priority.apply()
        if os.name=='nt' and not args.validate_only and 0<args.control_period_seconds<.05:
            import ctypes
            timer_api=ctypes.WinDLL('winmm')
            timer_result=int(timer_api.timeBeginPeriod(1))
            runtime_metadata['windows_timer_resolution']=dict(requested_ms=1,
                begin_result=timer_result,active=timer_result==0,restored=False,
                changes_observation_clock_or_trajectory_guards=False)
            if timer_result!=0:
                timer_api=None
                raise RuntimeError('Windows 1ms timer request failed')
        os.environ[hp_source_key] = args.hp_micro_source
        os.environ[partner_hp_source_key] = args.partner_hp_micro_source
        if requested is not None:
            sys.setswitchinterval(requested)
        runtime_metadata["effective_seconds"] = sys.getswitchinterval()
        return _main(args, runtime_metadata=runtime_metadata)
    finally:
        trainer_priority.restore()
        if timer_api is not None:
            ended=int(timer_api.timeEndPeriod(1))
            runtime_metadata['windows_timer_resolution'].update(end_result=ended,active=False,restored=ended==0)
        try:
            if requested is not None:
                sys.setswitchinterval(original)
        finally:
            if original_hp_source is None:
                os.environ.pop(hp_source_key, None)
            else:
                os.environ[hp_source_key] = original_hp_source
            runtime_metadata["hp_micro_source"]["restored"] = True
            if original_partner_hp_source is None:
                os.environ.pop(partner_hp_source_key, None)
            else:
                os.environ[partner_hp_source_key] = original_partner_hp_source
            runtime_metadata["partner_hp_micro_source"]["restored"] = True
        runtime_metadata["restored_seconds"] = sys.getswitchinterval()
        if "evidence_file" in runtime_metadata:
            try:
                write_json(runtime_metadata["evidence_file"], runtime_metadata)
            except OSError as diagnostic_error:
                print(f"Python switch interval evidence write failed: {diagnostic_error}", file=sys.stderr, flush=True)


def _main(args, *, runtime_metadata):
    learning_rate_override = validate_learning_rate_override(getattr(args, "mode", "train"),
                                                              getattr(args, "learning_rate", None))
    target_kl_override = validate_target_kl_override(getattr(args, "mode", "train"),
                                                  getattr(args, "target_kl", None))
    entropy_coef_override = validate_entropy_coef_override(getattr(args, "mode", "train"),
                                                          getattr(args, "entropy_coef", None))
    from pvpbot2.direction_exploration import validate_direction_entropy_override, apply_direction_entropy_override
    direction_entropy_override = validate_direction_entropy_override(args.mode,
        getattr(args, "direction_entropy_multiplier", None))
    gamma_override = validate_gamma_override(getattr(args, "gamma", None))
    guard_break_cost_hp = resolve_guard_break_cost_hp(args)
    if getattr(args, "opponent_opening_flame_spear", False) and args.stage != "D_pvp":
        raise ValueError("--opponent-opening-flame-spear requires D_pvp")
    validate_full_tactics_scope(args)
    full_tactics_config, full_tactics_configuration = load_full_tactics_configuration(args)
    if args.stage != "D_pvp" and (args.observed_light_candidates or args.learner_roll_retap_gap_seconds != .010):
        raise ValueError("observed Light candidates and retap gap override require D_pvp")
    if getattr(args, "freeze_frame_timing_features", False) and (
            args.mode != "train" or args.stage != "D_pvp"
            or args.control_profile != "roll_defense" or args.resume is None):
        raise ValueError("--freeze-frame-timing-features requires resumed D_pvp roll_defense training")
    if getattr(args, "defense_live_settlement", False) and (args.stage != "D_pvp" or args.control_profile not in {"roll_defense", "joint_defense"}):
        raise ValueError("--defense-live-settlement requires D_pvp roll_defense or joint_defense")
    if args.sprint_turn_guard and (args.stage != "D_pvp"
            or args.control_profile not in {"joint_defense", "mobile_defense_light"}):
        raise ValueError("sprint turn guard requires D_pvp mobile defense/attack profile")
    if args.sprint_guarded_neutral_roll and not args.sprint_turn_guard:
        raise ValueError("guarded neutral Roll requires explicit sprint turn guard")
    from pvpbot2.frame_wait_cost import validate_scope as validate_frame_wait_scope
    validate_frame_wait_scope(args.frame_wait_cost_per_second, stage=args.stage,
                              control_profile=args.control_profile, reward_objective=args.reward_objective)
    from pvpbot2.rolling_roll_request_cost import validate_scope as validate_rolling_roll_scope
    rolling_roll_request_cost_scope = getattr(args, "rolling_roll_request_cost_scope", "any_rolling")
    rolling_roll_request_cost = validate_rolling_roll_scope(getattr(args, "rolling_roll_request_cost", 0.),
        stage=args.stage, control_profile=args.control_profile, reward_objective=args.reward_objective,
        scope=rolling_roll_request_cost_scope)
    from pvpbot2.full_pvp_env import validate_reward_objective
    validate_reward_objective(args.reward_objective,stage=args.stage,roll_request_cost=args.roll_request_cost)
    if args.mode == 'train' and args.training_start_distances_m is None:
        args.training_start_distances_m = json.loads(os.environ.get('PVPBOT_TRAINING_START_DISTANCES_M', 'null'))
    if args.training_start_distances_m is not None:
        from pvpbot2.episode_openings import validate
        args.training_start_distances_m = list(validate(args.training_start_distances_m))
        if args.stage != 'D_pvp' or args.control_profile == 'standard':
            raise ValueError('paired training openings require the existing D spacing preparation')
    if not math.isfinite(args.defense_start_distance) or not .5 <= args.defense_start_distance <= 6.:
        raise ValueError("Defense start distance must be finite and between 0.5 and 6 metres")
    if args.defense_start_distance != 1.0 and (args.stage != "D_pvp" or args.control_profile == "standard"):
        raise ValueError("A custom defense start distance requires a D defense control profile")
    if args.cpu_stochastic_evaluation and (args.eval_inference_device != "cpu" or args.deterministic_evaluation):
        raise ValueError("--cpu-stochastic-evaluation requires CPU inference and no --deterministic-evaluation")
    if args.eval_inference_device == "cpu" and not args.deterministic_evaluation and not args.cpu_stochastic_evaluation:
        raise ValueError("CPU evaluation inference requires --deterministic-evaluation or --cpu-stochastic-evaluation")
    validate_eval_trial_offset(args.mode, args.stage, args.eval_trial_offset)
    if args.control_profile != "standard" and (args.stage != "D_pvp" or args.start_protocol != "armed_commit_v2"):
        raise ValueError("defense control profiles require D_pvp armed_commit_v2")
    if "retreat" in args.eval_policies and (args.mode != "evaluate" or args.control_profile not in {"joint_defense", "movement_defense", "mobile_defense_light"}):
        raise ValueError("retreat is a frozen reference for mobility defense only")
    if "retreat_hold" in args.eval_policies and (args.mode != "evaluate" or args.stage != "D_pvp"
            or args.control_profile not in {"joint_defense", "movement_defense", "mobile_defense_light"}):
        raise ValueError("retreat_hold requires D_pvp mobility and --mode evaluate; it is never a training policy")
    if "spacing_reference" in args.eval_policies and (args.mode != "evaluate" or args.stage != "D_pvp"
            or args.control_profile != "mobile_defense_light" or args.full_tactics_config is None):
        raise ValueError("spacing_reference requires evaluate D_pvp full tactics mobile_defense_light; never PPO")
    if "constant_light" in args.eval_policies and args.control_profile not in {"standard", "mobile_defense_light"}:
        raise ValueError("constant_light is unavailable when attacks are closed")
    if min(args.batches, args.steps_per_batch, args.minibatch_size, args.epochs) <= 0 or args.eval_episodes < 0:
        raise ValueError("Batch sizes/counts must be positive and evaluation count nonnegative")
    if args.eval_every <= 0 or args.rhythm_period_seconds <= 0 or not 0 <= args.rhythm_jitter_fraction < 1:
        raise ValueError("Invalid evaluation cadence or rhythm distribution")
    if args.mode == "evaluate" and args.eval_episodes == 0:
        raise ValueError("Evaluation mode needs at least one episode")
    if "rhythm" in args.eval_policies and not (args.stage == "A_roll" or
            (args.stage == "D_pvp" and args.control_profile == "roll_defense")):
        raise ValueError("Rhythm baseline requires A_roll or D roll_defense")
    if "constant_light" in args.eval_policies and (args.stage != "D_pvp" or args.mode != "evaluate"):
        raise ValueError("constant_light requires D_pvp and --mode evaluate; it is never a training policy")
    if "frame_reference" in args.eval_policies and (args.mode != "evaluate" or not (
            args.stage == "A_roll" or (args.stage == "D_pvp" and args.control_profile == "roll_defense"))):
        raise ValueError("frame_reference requires evaluate-only A_roll or D roll_defense; never a training actor")
    if args.append_defense_observation and (not args.append_lifecycle_observation or args.stage == "D_pvp"):
        raise ValueError("A/P0 defense suffix requires the explicit lifecycle prefix")
    if not math.isfinite(args.roll_request_cost) or not 0 <= args.roll_request_cost <= .05:
        raise ValueError("roll request cost must be finite in [0,.05]")
    if args.a_opponent_style != "single_light" and args.stage != "A_roll":
        raise ValueError("Continuous A opponent requires A_roll")
    if {"roll_counter_v1", "roll_counter_no_facing_v1"}.intersection(args.opponent_styles) and (args.stage != "D_pvp" or args.start_protocol != "armed_commit_v2"):
        raise ValueError("roll counter styles require D_pvp and armed_commit_v2")
    if args.frozen_opponent_bundle is not None and args.stage != "D_pvp":
        raise ValueError("Frozen model opponent is available only in D_pvp")
    if args.start_protocol != "legacy" and args.stage != "D_pvp":
        raise ValueError("Armed-commit opening is available only in D_pvp")
    if (bool({"frozen_model", "frame_coverage_v1", "passive_retreat4_v1", "mirror_breakaway_v1"}.intersection(args.opponent_styles))) != (args.frozen_opponent_bundle is not None):
        raise ValueError("frozen_model opponent needs an explicit bundle, and unused bundles are rejected")
    from pvpbot2.evaluation_horizon import validate_eval_trial_seconds, trial_horizon_metadata
    validate_eval_trial_seconds(args.stage, args.eval_trial_seconds, args.attack_delay_max)
    if args.migrate_lifecycle_observation and (not args.resume or not (args.stage == "D_pvp" or args.append_lifecycle_observation)):
        raise ValueError("Explicit lifecycle migration needs --resume and a lifecycle observation backend")
    if args.migrate_defense_observation and (not args.resume or args.stage != "D_pvp"
            or not args.movement_decision_seconds or not args.sprint_decision_seconds
            or args.migrate_lifecycle_observation):
        raise ValueError("Defense migration needs an existing D model and both movement clocks")
    validate_light_wait_scope(args)
    if args.migrate_defense_semantics and (not args.resume or args.stage != "D_pvp"):
        raise ValueError("Semantic migration needs a resumed D defense model")
    if (args.migrate_defense_turn or args.sprint_hold_odds_multiplier is not None) and (not args.resume or args.stage != "D_pvp"):
        raise ValueError("Turn/sprint initialization requires an explicitly resumed D model")
    if args.sprint_hold_odds_multiplier is not None and not args.sprint_prior_evidence:
        raise ValueError("Sprint initialization requires recorded evidence source")
    if args.stage != "D_pvp" and (args.turn_stumble_onset_cost or args.turn_stumble_animation_ids):
        raise ValueError("Turn-stumble objective is currently D-only")
    if args.gae_lambda is not None and (not math.isfinite(args.gae_lambda) or not 0 < args.gae_lambda <= 1):
        raise ValueError("GAE lambda must be in (0,1]")
    if not math.isfinite(args.control_period_seconds) or not 0 < args.control_period_seconds <= .05:
        raise ValueError('Learner control period must be finite in (0,.05]')
    if not math.isfinite(args.max_round_seconds) or args.max_round_seconds <= 0:
        raise ValueError("Positive finite D fault horizon required")
    if args.max_tail_steps is None:
        args.max_tail_steps = math.ceil((args.max_round_seconds + 20) / args.control_period_seconds) + 2 if args.stage == "D_pvp" else 2000
    if args.max_tail_steps < 0:
        raise ValueError("Collector tail fault bound must be nonnegative")
    if args.sprint_cadence_mode == "hold_dwell" and (args.stage != "D_pvp"
            or args.control_profile not in {"joint_defense", "mobile_defense_light"}
            or not math.isfinite(args.movement_decision_seconds) or not 0 < args.movement_decision_seconds <= 2
            or not math.isfinite(args.sprint_decision_seconds) or not 1.4 <= args.sprint_decision_seconds <= 2):
        raise ValueError("hold_dwell requires D joint_defense or mobile_defense_light, a direction period, and sprint dwell in [1.4,2] seconds")
    timing_config = None
    if args.human_clone_contract:
        if args.resume is None:
            raise ValueError('human clone requires its bound full checkpoint')
        from pvpbot2.human_clone_contract import validate_runtime_contract
        validate_runtime_contract(args,json.loads((args.resume/'manifest.json').read_text(encoding='utf-8-sig')),
                                  full_tactics_config)
    if args.roll_timing_gate or args.roll_timing_config:
        if args.stage != "D_pvp" or (not args.roll_timing_gate and not args.human_clone_contract):
            raise ValueError("Roll timing calibration requires D_pvp --roll-timing-gate")
        if args.roll_timing_config:
            timing_config = json.loads(args.roll_timing_config.read_text(encoding="utf-8-sig"))
        from pvpbot2.roll_timing_gate import RollTimingConfig
        RollTimingConfig(**(timing_config or {}))
    gpu = require_cuda()
    if args.control_period_seconds != .05 and args.stage != 'D_pvp':
        raise ValueError('Changed learner period is currently an explicit D_pvp experiment')
    if args.migrate_control_period and (not args.resume or full_tactics_config is None):
        raise ValueError('Control-period migration requires a resumed full-tactic model')
    if args.control_period_seconds != .05 and args.max_step_gap_seconds > 1.5 * args.control_period_seconds + 1e-9:
        raise ValueError('Changed learner period requires max-step-gap no greater than 1.5 periods')
    from pvpbot2.live_env import LiveBackend
    root = args.root.resolve()
    frozen_bundle = None
    if args.frozen_opponent_bundle is not None:
        from pvpbot2.frozen_model_assets import preflight_bundle
        bundle_path = (root / args.frozen_opponent_bundle).resolve(strict=True)
        if not bundle_path.is_relative_to(root) or not bundle_path.is_file() or bundle_path.stat().st_size > 65536:
            raise ValueError("Frozen opponent bundle must be a small public JSON file inside this workspace")
        frozen_bundle = preflight_bundle(root, json.loads(bundle_path.read_text(encoding="utf-8-sig")))
    alternate_bundle = None
    alternate_path = os.environ.get('PVPBOT_TRAINING_ALTERNATE_FROZEN_BUNDLE') if args.mode == 'train' else None
    if alternate_path:
        if frozen_bundle is None or args.stage != 'D_pvp' or tuple(args.opponent_styles) != ('frozen_model',):
            raise ValueError('a second frozen opponent is only supported in mirror selfplay training')
        description = (root / alternate_path).resolve(strict=True)
        if not description.is_relative_to(root/'runs') or description.stat().st_size > 65536:
            raise ValueError('expected a local public frozen training opponent bundle')
        alternate_bundle = json.loads(description.read_text(encoding='utf-8-sig'))
        from pvpbot2.frozen_model_assets import preflight_bundle
        extra = preflight_bundle(root, alternate_bundle)
        peer_actor = json.loads((root/extra['manifest_path']).read_text(encoding='utf8'))
        if peer_actor.get('paired_sampling'):
            if (not args.resume or args.batches != 1 or extra['deterministic']
                    or peer_actor['source']['checkpoint_manifest_sha256'] != hashlib.sha256(
                        (args.resume/'manifest.json').read_bytes()).hexdigest()
                    or peer_actor['weights_sha256'] != hashlib.sha256(
                        (args.resume/'model.zip').read_bytes()).hexdigest()):
                raise ValueError('paired training requires one batch from the identical checkpoint')
    run_id = datetime.now(timezone.utc).strftime("live_%Y%m%dT%H%M%S_%fZ")
    output = (args.output or root / "runs/live" / run_id).resolve()
    if output.exists():
        raise FileExistsError("Use a new output directory; existing evidence is never overwritten")
    duel_handoff = (
        args.mode == "evaluate" and args.stage == "D_pvp"
        and (tuple(args.opponent_styles) == ("frozen_model",)
             or (tuple(args.opponent_styles) == ("mirror_breakaway_v1",)
                 and bool(os.environ.get("PVPBOT2_FROZEN_2229"))))
        and tuple(args.eval_policies) == ("model",) and not args.live_human_ppo
        and args.start_protocol == "armed_commit_v2" and alternate_bundle is None
        and abs(args.control_period_seconds - 1/30) < 1e-8
        and os.environ.get("PVPBOT2_HUMAN_SAMPLE_HANDOFF") == "1")
    profile2230 = None
    if os.environ.get("PVPBOT2_FROZEN_2230") or os.environ.get("PVPBOT2_FROZEN_2230_SOURCE"):
        # Separate, opt-in V2223 lineage. Never run the V2227 adapter chain
        # against a different archive, or allow an unbound fallback.
        from runs.analysis.rebuild2230.duel.binding30 import validate_scope
        profile2230 = validate_scope(args, duel_handoff, frozen_bundle, os.environ)
    human2230 = None
    if os.environ.get("PVPBOT2_HUMAN_2230") or os.environ.get("PVPBOT2_HUMAN_2230_SOURCE"):
        if profile2230 is not None:
            raise ValueError("conflicting V2230 human and duel profiles")
        from runs.analysis.rebuild2230.human.bind import validate_human
        human2230 = validate_human(args, frozen_human_handoff_enabled(args, os.environ),
                                   frozen_bundle, os.environ)
    human_restart = None
    if any(key.startswith("PVPBOT2_RESTART_") for key in os.environ):
        if profile2230 is not None or human2230 is not None:
            raise ValueError("Conflicting profiles for human-trained candidate")
        from runs.analysis.human_restart.binding import validate as validate_restart
        human_restart = validate_restart(args, duel_handoff,
            frozen_human_handoff_enabled(args, os.environ), frozen_bundle, os.environ)
    if args.stage == "D_pvp":
        if duel_handoff:
            from pvpbot2.frozen_duel_handoff import FrozenDuelBackend as FullPVPBackend
        elif frozen_human_handoff_enabled(args, os.environ):
            from pvpbot2.frozen_human_drain import FrozenHumanBackend as FullPVPBackend
        else:
            from pvpbot2.full_pvp_env import FullPVPBackend
        if args.sprint_attack_direction_gate and args.animation_vocabulary is None:
            raise ValueError("Sprint attack direction gate needs the categorical policy and observation schema")
        animation_vocabulary = (json.loads((root / args.animation_vocabulary).read_text(encoding="utf-8"))
                                if args.animation_vocabulary is not None else None)
        backend = FullPVPBackend(root, output, run_id, capture=not args.no_capture, seed=args.seed,
                                 control_period_s=args.control_period_seconds,max_gap_s=args.max_step_gap_seconds,
                                 opponent_opening_flame_spear=args.opponent_opening_flame_spear,
                                 opponent_styles=tuple(args.opponent_styles), max_round_seconds=args.max_round_seconds,
                                 frozen_model_bundle=frozen_bundle, alternate_frozen_bundle=alternate_bundle,
                                 start_protocol=args.start_protocol,
                                 control_profile=args.control_profile, defense_seconds=args.defense_seconds,
                                 defense_live_settlement=args.defense_live_settlement,
                                 roll_timing_gate=args.roll_timing_gate,
                                 roll_timing_config=timing_config,
                                 defense_start_distance=args.defense_start_distance,
                                 movement_decision_seconds=args.movement_decision_seconds,
                                 direction_on_roll_window=args.direction_on_roll_window,
                                 post_opening_spacing=args.post_opening_spacing,
                                 sprint_decision_seconds=args.sprint_decision_seconds,
                                 light_wait_seconds=args.light_wait_seconds,
                                 light_wait_mode=args.light_wait_mode,
                                 append_light_wait_observation=args.append_light_wait_observation,
                                 movement_feedback_observation=args.movement_feedback_observation,
                                 far_distance_cost_hp_per_second=args.far_distance_cost_hp_per_second,
                                 far_forward_direction_limit=args.far_forward_direction_limit,
                                 far_forward_turn_mode=args.far_forward_turn_mode,
                                 attack_whiff_cost_hp=args.attack_whiff_cost_hp,
                                 animation_action_contract=args.animation_action_contract,
                                 action_window_lead_s=args.action_window_lead_seconds,
                                 light_action_window_lead_s=args.light_action_window_lead_seconds,
                                 action_confirmation_timeout_s=args.action_confirmation_timeout_seconds,
                                 observed_light_candidates=args.observed_light_candidates,
                                 **({"full_tactics_config": full_tactics_config} if full_tactics_config is not None else {}),
                                 animation_vocabulary=animation_vocabulary,
                                 sprint_attack_direction_gate=args.sprint_attack_direction_gate,
                                 roll_retap_gap_s=args.learner_roll_retap_gap_seconds,
                                 sprint_cadence_mode=args.sprint_cadence_mode,
                                 sprint_turn_guard=args.sprint_turn_guard,
                                 sprint_guarded_neutral_roll=args.sprint_guarded_neutral_roll,
                                 roll_request_cost=args.roll_request_cost,
                                 frame_wait_cost_per_second=args.frame_wait_cost_per_second,
                                 rolling_roll_request_cost=rolling_roll_request_cost,
                                 rolling_roll_request_cost_scope=rolling_roll_request_cost_scope,
                                 roll_attack_animation_gate=args.roll_attack_animation_gate,
                                 turn_stumble_onset_cost=args.turn_stumble_onset_cost,
                                 guard_break_cost_hp=guard_break_cost_hp,
                                 turn_stumble_animation_ids=tuple(args.turn_stumble_animation_ids),
                                 reward_objective=args.reward_objective)
    else:
        if args.append_lifecycle_observation:
            from pvpbot2.lifecycle_observation_env import LifecycleObservationBackend
            backend_class = LifecycleObservationBackend
        else:
            backend_class = LiveBackend
        backend = backend_class(root, output, run_id, stage=args.stage, capture=not args.no_capture, seed=args.seed,
                                trial_seconds=args.trial_seconds, attack_delay_range=(args.attack_delay_min,args.attack_delay_max),
                                blank_probability=args.blank_probability,a_opponent_style=args.a_opponent_style,
                                attack_interval_range=(args.attack_interval_min,args.attack_interval_max),
                                roll_request_cost=args.roll_request_cost,
                                roll_attack_animation_gate=args.roll_attack_animation_gate,
                                **({'append_defense_cadence': args.append_defense_observation}
                                   if args.append_lifecycle_observation else {}))
    env_options = dict(clock=time.perf_counter, max_observation_age_s=args.max_observation_age_seconds,
                       max_step_gap_s=args.max_step_gap_seconds)
    if frozen_human_handoff_enabled(args, os.environ):
        # The sampler and ledger still reject ordinary gaps at the original
        # limit. Only a verified, adjacent untrainable jitter edge can exceed it.
        env_options['max_step_gap_s'] = max(args.max_step_gap_seconds, 2 * args.control_period_seconds)
    use_opening_course = args.mode == 'train' and args.training_start_distances_m is not None
    if use_opening_course:
        from pvpbot2.episode_openings import OpeningDistanceVecEnv
        env = OpeningDistanceVecEnv(backend, targets=args.training_start_distances_m, seed=args.seed, **env_options)
    else:
        env = DeferredBoundaryVecEnv(backend, **env_options)
    runtime_metadata["evidence_file"] = str(output / "python_switch_interval.json")
    stop_file = args.stop_file or output / "STOP"
    model = None
    initial_metadata = None
    observation_migration = None
    inherited_observation_migration = None
    full_tactic_migration = None
    candidate_counter = 0
    latest_candidate = None
    resource_stop = None
    checkpoint_failures = []
    evaluations = []
    training_batches = []
    started = time.perf_counter()
    normalization = backend.fixed_normalization()
    config = public_configuration(root)
    from pvpbot2.frozen_opponents import DEFENSE_VERSION
    from pvpbot2.lock_recovery import ENVIRONMENT_VERSION as LOCK_RECOVERY_VERSION, RECOVERY_GUARD_VERSION
    from pvpbot2.maintenance_resources import RESOURCE_VERSION
    frame_path = root / "data/frame_data/1.17/manifest.json"
    frame_metadata = json.loads(frame_path.read_text(encoding="utf-8"))
    base_manifest = {"run_id": run_id, "stage": args.stage, "mode": args.mode,
                     "environment_version": LOCK_RECOVERY_VERSION,
                     "maintenance_resource_version": RESOURCE_VERSION,
                     "recovery_guard_version": RECOVERY_GUARD_VERSION,
                     "code_sha256": source_manifest(root), "fixed_normalization": normalization,
                     "frame_data": {"manifest_sha256": hashlib.sha256(frame_path.read_bytes()).hexdigest(),
                                    "version": frame_metadata["version"], "catalog": frame_metadata["catalog"],
                                    "game_mod_match": frame_metadata["game_mod_match"]},
                     "paired_configuration": config, "gpu": gpu, "arguments": vars(args),
                     "python_thread_switch_interval": runtime_metadata,
                     "hp_micro_source": {"requested": args.hp_micro_source, "local_only": True},
                     "partner_hp_micro_source": {"requested": args.partner_hp_micro_source,
                         "forwarded_as_worker_argument": True},
                     "trial_horizons": trial_horizon_metadata(backend, args.eval_trial_seconds),
                     "opponent_version": ("live_env:passive" if args.stage == "P0_attack" else
                                          DEFENSE_VERSION if args.stage == "A_roll" and args.a_opponent_style == "defense_random_light" else
                                          "live_env:single_light_blank" if args.stage == "A_roll" else
                                          "frozen_reactive:" + ",".join(args.opponent_styles)),
                     "best_verified_usage_version": None}
    base_manifest["full_tactics_configuration"] = full_tactics_configuration
    if duel_handoff:
        base_manifest["frozen_duel_handoff"] = backend.handoff_manifest()
    if frozen_human_handoff_enabled(args, os.environ):
        from pvpbot2.frozen_human_drain import RELEASE_EDGE
        from pvpbot2.trajectory import HUMAN_DROP_PERIOD, HUMAN_DROP_V2, human_drop_v2_limits
        backend.frozen_human_handoff = True
        backend.allow_short_miss_pair = abs(args.control_period_seconds-HUMAN_DROP_PERIOD) < 1e-8
        backend.frozen_human_pair_v2 = backend.allow_short_miss_pair
        base_manifest["frozen_human_handoff"] = {
            "version": HUMAN_DROP_V2 if backend.frozen_human_pair_v2 else "drop_unsubmitted_adjacent_v1",
            "mode": "frozen_human_evaluation", "consecutive_misses_allowed": 2 if backend.allow_short_miss_pair else 1,
            "short_miss_pair": human_drop_v2_limits() if backend.frozen_human_pair_v2 else None,
            "missed_decision_trainable": False, "replay_expired_action": False,
            "isolated_jitter_limit_s": 2 * args.control_period_seconds,
            "first_death_release_read": RELEASE_EDGE,
            "isolated_jitter_trainable": False}
    if getattr(backend, "defense_mode", False):
        from pvpbot2.full_pvp_env import FINITE_DEFENSE_BOUNDARY
        # Current run semantics; resume_from keeps the source's historical
        # contract distinct. This metadata never migrates model/Adam state.
        base_manifest["finite_defense_boundary"] = copy.deepcopy(FINITE_DEFENSE_BOUNDARY)
    if frozen_bundle is not None:
        base_manifest["frozen_model_opponent"] = dict(frozen_bundle)
        base_manifest["opponent_version"] += ":actor_manifest_sha256=" + frozen_bundle["manifest_sha256"]
    # Capture exact startup source bytes before either device acquires input.
    # A hash alone cannot recover this non-Git workspace after later edits.
    from pvpbot2.source_snapshot import save_source_snapshot
    base_manifest["source_snapshot"] = save_source_snapshot(root, output / "source_snapshot",
                                                           base_manifest["code_sha256"])
    base_manifest["cyclic_gc_policy"] = {
        "automatic_during_live_scope": False, "explicit_collection": "final_stopped_or_faulted_controller_only",
        "reference_counting_unchanged": True, "cause_of_prior_stall_confirmed": False,
        "documentation": "https://docs.python.org/3.12/library/gc.html"}
    gc_guard = None
    gc_boundary_key = None

    def collect_closed_gc(label):
        nonlocal gc_boundary_key
        if gc_guard is None:
            return
        if not offline_gc_ready(backend):
            return
        key = (len(backend.episodes), None if model is None else model.num_timesteps)
        if key == gc_boundary_key:
            return
        with backend.paused_gc_boundary():
            paused = (not backend.active and (backend.local is None
                      or not backend.local.runtime.snapshot().get("enabled", True)))
            record = gc_guard.closed_collect(label, inputs_paused=paused)
            gc_boundary_key = key
            append_jsonl(output / "gc_collections.jsonl", record)
            write_json(output / "gc_boundary.json", gc_guard.snapshot())

    def checkpoint(label, *, raise_resource_stop=True):
        nonlocal candidate_counter, latest_candidate, resource_stop
        if model is None:
            return None
        if backend.active:
            raise RuntimeError("Checkpoint/resource monitoring requires a closed battle boundary")
        candidate_counter += 1
        tainted = bool(model._optimizer_tainted)
        path = output / ("failed_candidates" if tainted else "candidates") / f"{candidate_counter:04d}_{label}"
        metadata = {**base_manifest, "policy_id": f"{run_id}:v{model.boundary_policy_version}:{label}",
                    "policy_version": model.boundary_policy_version, "status": "optimizer_failed" if tainted else "candidate_not_certified",
                    "resume_from": str(args.resume) if args.resume else None, "last_stop_reason": model.last_stop_reason,
                    "observation_migration": observation_migration or inherited_observation_migration,
                    "this_run_observation_migration": observation_migration,
                    "policy_class": f"{type(model.policy).__module__}.{type(model.policy).__name__}",
                    "policy_variant": getattr(model, "policy_variant", "native_mlp_tanh"),
                    "architecture_migration": getattr(model, "architecture_migration_manifest", None),
                    "exploration_migration": getattr(model, "exploration_migration_manifest", None),
                    "frame_wait_imitation_initialization": getattr(model, "frame_wait_imitation_initialization", None),
                    "roll_temperature_transfer": getattr(model, "roll_temperature_transfer_manifest", None),
                    "timing_actor_hp_invariance": getattr(model, "timing_actor_hp_invariance", None)}
        inherited_manifest = (initial_metadata or {}).get("manifest", {})
        for provenance_key in ("consumed_pending_batch_ids", "pending_rollout_reservations",
                               "pending_prefix_update", "source_pending_artifact", "pending_consumer_source",
                               "pending_consumer_snapshot"):
            if provenance_key in inherited_manifest:
                metadata[provenance_key] = copy.deepcopy(inherited_manifest[provenance_key])
        phase = "resource_monitor"
        committed = False
        previous_candidate = latest_candidate
        try:
            with backend.paused_pump():
                resources = resource_snapshot(model, output, include_nvidia_smi=not args.no_nvidia_smi)
                resources.update(label=label, policy_version=model.boundary_policy_version,
                                 num_timesteps=model.num_timesteps, optimizer_tainted=tainted,
                                 completed_batches=len(training_batches), inputs_paused=True,
                                 sampling_boundary=("external_stop" if label == "exception" or model.last_stop_reason
                                                    else "initial_or_completed_episode"))
                append_jsonl(output / "resources.jsonl", resources)
            if resources["stop_reasons"]:
                resource_stop = {"reasons": resources["stop_reasons"], "at_utc": resources["at_utc"],
                                 "policy_version": model.boundary_policy_version, "checkpoint_label": label}
            metadata["resources_at_save"] = resources
            metadata["resource_stop"] = resource_stop
            with backend.paused_pump():
                try:
                    metadata["journal_flush"] = backend.flush_journals(timeout=2.)
                except Exception as journal_error:
                    # A broken journal stops sampling, but must not prevent
                    # preserving the current model/Adam/RNG for a new episode.
                    reason = f"journal_flush_failed:{type(journal_error).__name__}:{journal_error}"
                    backend.stop(reason)
                    metadata["journal_flush"] = {"complete": False, "error": reason}
                    resource_stop = {"reasons": [reason], "at_utc": resources["at_utc"],
                                     "policy_version": model.boundary_policy_version, "checkpoint_label": label}
                    metadata["resource_stop"] = resource_stop
                try:
                    metadata["actual_live_configuration"] = copy.deepcopy(backend.public_configuration())
                except Exception as snapshot_error:
                    # Failed startup may have no partner observation yet.
                    metadata["actual_live_configuration"] = {"available": False,
                        "error": f"{type(snapshot_error).__name__}: {snapshot_error}"}
                metadata = json.loads(json.dumps(metadata, default=json_default))
                phase = "checkpoint_files"
                save_checkpoint(model, path, manifest=metadata, fixed_normalization=normalization,
                                generators={"scenario": backend.rng}, extra_state={
                                    "run_id": run_id, "completed_batches": len(training_batches),
                                    "episodes_completed": len(backend.episodes), "stage": args.stage,
                                    "restart_requires_new_episode": True, "optimizer_tainted": tainted})
                committed = True
                phase = "version_pointer"
                if not tainted:
                    next_candidate = str(path.resolve())
                    write_json(output / "versions.json", {"latest_recoverable_candidate": next_candidate,
                        "best_verified_usage_version": None, "note": "No usage version is certified by this bounded experiment"})
                    latest_candidate = next_candidate
                phase = "paused_monitor_exit"
        except BaseException as save_error:
            failure = {"at_utc": datetime.now(timezone.utc).isoformat(), "label": label, "phase": phase,
                       "destination": str(path.resolve()), "checkpoint_committed": committed,
                       "optimizer_tainted": tainted, "previous_recoverable_candidate": previous_candidate,
                       "latest_recoverable_candidate": latest_candidate,
                       "error": f"{type(save_error).__name__}: {save_error}"}
            try:
                failure["retained_artifacts"] = checkpoint_artifacts(path)
            except Exception as inventory_error:
                failure["inventory_error"] = type(inventory_error).__name__
            checkpoint_failures.append(failure)
            try:
                append_jsonl(output / "checkpoint_failures.jsonl", failure)
            except Exception:
                # Full disks may reject even diagnostic files; retain stderr.
                pass
            print(json.dumps({"checkpoint_failure": failure}, ensure_ascii=False), file=sys.stderr, flush=True)
            raise
        if resource_stop is not None:
            # The resource snapshot and recoverable checkpoint are already
            # durable. Stop before any complete GC; no new battle can open.
            backend.stop("resource_stop:" + ";".join(resource_stop["reasons"]))
        if resource_stop is not None and raise_resource_stop:
            raise ResourceStop("resource_stop:" + ";".join(resource_stop["reasons"]))
        collect_closed_gc("checkpoint:" + label)
        return str(path.resolve())

    def save_report(status, error=None, *, final=False):
        if final:
            stop_for_final_report(backend, status)
            collect_closed_gc("report:" + status)
        with backend.paused_pump():
            write_json(output / "run_summary.json", {"run_id": run_id, "status": status, "error": error,
                "stage": args.stage, "mode": args.mode, "gpu": gpu, "warmup": warmup,
                "wall_seconds": time.perf_counter() - started, "latest_recoverable_candidate": latest_candidate,
                "best_verified_usage_version": None, "num_timesteps": model.num_timesteps if model else 0,
                "last_stop_reason": model.last_stop_reason if model else None,
                "training_batches": training_batches, "evaluations": evaluations,
                "resource_stop": resource_stop, "checkpoint_failures": checkpoint_failures,
                "resources_file": str(output / "resources.jsonl"),
                "stop_file": str(stop_file.resolve()), "initial_checkpoint_metadata": initial_metadata,
                "observation_migration": observation_migration,
                "inherited_observation_migration": inherited_observation_migration,
                "full_tactic_migration": getattr(model, "full_tactic_migration_manifest", None) if model else None,
                "this_run_full_tactic_migration": full_tactic_migration,
                "claim_boundary": "Development experiments only; no stable PVP ability or best policy is certified."})

    warmup = None
    try:
        if args.resume:
            model, initial_metadata, _ = load_checkpoint(args.resume, env=None, model_class=BoundaryMaskablePPO,
                                                         device="cuda", generators={"scenario": backend.rng})
            old_normalization = initial_metadata["normalization"]["config"]
            frozen_release = (type(model.policy).__module__ in ('pvpbot2.release2225','pvpbot2.release2226','pvpbot2.release2227')
                              or initial_metadata['manifest'].get('policy_class') in
                              ('pvpbot2.release2225.ReleasePolicy','pvpbot2.release2226.ReleasePolicy','pvpbot2.release2227.ReleasePolicy'))
            if (type(model.policy).__module__ in ('pvpbot2.running_heavy_readout','pvpbot2.neutral_light_readout')
                    or initial_metadata['manifest'].get('policy_class') in ('pvpbot2.running_heavy_readout.RunningHeavyPolicy',
                                                                       'pvpbot2.neutral_light_readout.NeutralLightPolicy')):
                if human_restart is None or frozen_release:
                    raise ValueError('running-heavy sibling requires its bound evaluation profile')
                frozen_release = True
            if frozen_release:
                validate_frozen_release2225(model, initial_metadata, normalization, full_tactics_config, args)
                r1, r2, r3, r4, r5 = (os.environ.get(f'PVPBOT2_FROZEN_2227R{i}') for i in (1,2,3,4,5))
                adapter = os.environ.get('PVPBOT2_FROZEN_2228')
                candidate = os.environ.get('PVPBOT2_FROZEN_2229')
                if sum(map(bool,(r1,r2,r3,r4,r5,adapter,candidate))) > 1:
                    raise ValueError('multiple frozen evaluation revisions')
                if candidate:
                    from pvpbot2 import profile2229 as v29
                    from hashlib import sha256 as adapter_digest
                    if (model.boundary_policy_version != 2227 or args.mode != 'evaluate'
                            or adapter_digest((Path(args.resume)/'manifest.json').read_bytes()).hexdigest()!=v29.BACKBONE
                            or v29.signature()!=candidate):
                        raise ValueError('V2229 frozen evaluation mismatch')
                    v29.equip(model.policy)
                    v29.attach(backend)
                    write_json(output/'profile2229.json',
                               dict(signature=candidate,variant='V2229',weights_version=2227,learning=False))
                if adapter:
                    from pvpbot2 import profile2228 as v28
                    parent_digest = v28.BACKBONE
                    if adapter != v28.signature():
                        from pvpbot2 import profile2228b as v28
                    if adapter != v28.signature():
                        from pvpbot2 import profile2228c as v28
                    from hashlib import sha256 as adapter_digest
                    if (model.boundary_policy_version != 2227 or args.mode != 'evaluate'
                            or adapter_digest((Path(args.resume)/'manifest.json').read_bytes()).hexdigest()!=parent_digest
                            or v28.signature()!=adapter):
                        raise ValueError('V2228 frozen evaluation mismatch')
                    v28.equip(model.policy)
                    v28.attach(backend)
                    write_json(output/'profile2228.json',
                               dict(signature=adapter,variant='V2228'+v28.__name__.split('2228')[-1].upper(),
                                    weights_version=2227,learning=False))
                profile_sha = r5 or r4 or r3 or r2 or r1
                if profile_sha:
                    index = 5 if r5 else 4 if r4 else 3 if r3 else 2 if r2 else 1
                    if r5:
                        from pvpbot2 import profile2227r5 as revision
                    elif r4:
                        from pvpbot2 import profile2227r4 as revision
                    elif r3:
                        from pvpbot2 import profile2227r3 as revision
                    elif r2:
                        from pvpbot2 import profile2227r2 as revision
                    else:
                        from pvpbot2 import profile2227r1 as revision
                    if (model.boundary_policy_version != 2227 or args.mode != 'evaluate'
                            or revision.signature() != profile_sha):
                        raise ValueError('V2227 frozen evaluation revision mismatch')
                    revision.equip(model.policy)
                    revision.attach(backend)
                    write_json(output/f'profile2227r{index}.json',
                               dict(signature=profile_sha,variant=f'V2227-R{index}',
                                    weights_version=2227,learning=False))
            if args.migrate_control_period:
                from pvpbot2.cadence_migration import prepare_cadence_checkpoint
                cadence_migration = prepare_cadence_checkpoint(model,old_normalization,normalization)
                write_json(output/'control_period_migration.json',cadence_migration)
                base_manifest['control_period_migration']=cadence_migration
                old_normalization=copy.deepcopy(normalization)
            inherited_observation_migration = (initial_metadata.get("manifest", {}).get("observation_migration")
                or getattr(model, "observation_migration_manifest", None))
            if full_tactics_config is not None and not frozen_release:
                from pvpbot2.punish_light_exploration import validate_config
                if validate_config(full_tactics_config.get('punish_light_exploration')) != getattr(model.policy,'punish_light_exploration',None):
                    raise ValueError('saved policy and live punish exploration contracts differ; explicit offline migration required')
                full_tactic_migration = prepare_full_tactics_checkpoint(model, old_normalization, normalization,
                    migrate=args.migrate_full_tactics, source_manifest=initial_metadata['manifest'])
                from pvpbot2.full_tactic_policy import prepare_attack_facing_rule
                facing_migration=prepare_attack_facing_rule(model,full_tactics_config.get('attack_facing_rule'),
                    migrate=args.migrate_attack_facing_rule)
                if facing_migration is not None:
                    write_json(output/'attack_facing_migration.json',facing_migration)
                from pvpbot2.full_tactic_policy import prepare_heavy_tap_scope
                from pvpbot2.guard_reset_exploration import prepare_guard_reset_exploration
                prepare_guard_reset_exploration(model,full_tactics_config.get('guard_reset_exploration'))
                if 'followup_light_calibration' in full_tactics_config and (
                        model.policy.light_choice_exploration!=full_tactics_config['followup_light_calibration']):
                    raise ValueError('stored follow-up choice differs from learner configuration')
                from pvpbot2.retreat_roll_exploration import prepare as prepare_retreat
                prepare_retreat(model,full_tactics_config.get('retreat_roll_exploration'))
                heavy_scope_migration=prepare_heavy_tap_scope(model,full_tactics_config.get('heavy_tap_scope'),
                    migrate=getattr(args,'migrate_heavy_tap_scope',False))
                if heavy_scope_migration is not None:
                    write_json(output/'heavy_tap_scope_migration.json',heavy_scope_migration)
                if full_tactic_migration is not None:
                    # Only the strictly checked prefix/action append has been
                    # applied. Retain the original source config in metadata.
                    old_normalization = copy.deepcopy(normalization)
                    write_json(output / "full_tactic_migration.json", full_tactic_migration)
            if args.initialize_explicit_light_wait:
                from pvpbot2.light_wait_prior import migrate_explicit_light_wait
                light_wait_prior = migrate_explicit_light_wait(model,
                    wait_to_none_odds=args.initial_wait_to_none_odds,
                    none_bias_shift=args.initial_none_logit_shift,
                    evidence_source=args.light_wait_prior_evidence)
                write_json(output / "light_wait_prior_initialization.json", light_wait_prior)
            saved_wait_contract = getattr(model, "light_wait_action_contract", {}) or {}
            if saved_wait_contract.get("mode", "none") != args.light_wait_mode:
                raise ValueError("Checkpoint Light-wait action semantics differ; use the matching mode or explicit one-time initialization")
            if args.sprint_hold_odds_multiplier is not None:
                from pvpbot2.sprint_prior import migrate_sprint_hold_prior
                sprint_migration = migrate_sprint_hold_prior(model,
                    odds_multiplier=args.sprint_hold_odds_multiplier,
                    evidence_source=args.sprint_prior_evidence)
                write_json(output / "sprint_migration.json", sprint_migration)
            if args.migrate_defense_turn:
                from pvpbot2.defense_semantic_policy import migrate_defense_turn_policy
                turn_migration = migrate_defense_turn_policy(model, observation_schema=normalization["schema"])
                write_json(output / "turn_migration.json", turn_migration)
            if structural_normalization(old_normalization) != structural_normalization(normalization):
                if not (args.migrate_lifecycle_observation or args.migrate_defense_observation or args.migrate_light_wait_observation):
                    raise ValueError("Observation/action normalization schema differs; explicit model migration is required")
                from pvpbot2.model_migration import migrate_appended_observations
                observation_migration = migrate_appended_observations(model, env,
                    old_normalization=old_normalization, new_normalization=normalization)
                write_json(output / "observation_migration.json", observation_migration)
            else:
                if args.migrate_lifecycle_observation or args.migrate_defense_observation or args.migrate_light_wait_observation:
                    raise ValueError("The checkpoint already has this layout; do not request a repeated migration")
                model.set_env(env, force_reset=True)
            if (model._optimizer_tainted or getattr(model, "_architecture_migration_failed", False)
                    or getattr(model, "_exploration_migration_failed", False)):
                raise ValueError("The requested checkpoint contains an incomplete optimizer update")
            if profile2230 is not None:
                from runs.analysis.rebuild2230.duel.binding30 import install
                install(profile2230, model, backend, initial_metadata)
                write_json(output / "profile2230.json", profile2230)
            if human2230 is not None:
                from runs.analysis.rebuild2230.human.bind import install_human
                install_human(human2230, model, backend, initial_metadata)
                write_json(output / "profile2230.json", human2230)
            if human_restart is not None:
                from runs.analysis.human_restart.binding import install as install_restart
                install_restart(human_restart, model, backend, initial_metadata)
                write_json(output / "profile_restart.json", human_restart)
            # The source stop reason remains in initial_metadata. This run
            # begins a new episode; its status must describe new execution.
            model.last_stop_reason = None
            latest_candidate = str(args.resume.resolve())
            model.n_steps = args.steps_per_batch
            model.batch_size = args.minibatch_size
            model.n_epochs = args.epochs
            model.max_tail_steps = args.max_tail_steps
            model.interruption_dir = str(output / "interruptions")
            env._reset_seeds()  # The restored named scenario RNG takes priority over SB3's pending initial seed.
        else:
            model = BoundaryMaskablePPO("MlpPolicy", env, device="cuda", seed=args.seed,
                n_steps=args.steps_per_batch, batch_size=args.minibatch_size, n_epochs=args.epochs,
                gamma=.995, gae_lambda=.97, policy_kwargs={"net_arch": dict(pi=[128, 128], vf=[128, 128])},
                max_tail_steps=args.max_tail_steps, interruption_dir=output / "interruptions")
        base_manifest["gamma_override"] = apply_gamma_override(model, gamma_override)
        if args.gae_lambda is not None:
            model.gae_lambda = args.gae_lambda
            model.rollout_buffer.gae_lambda = args.gae_lambda
        from pvpbot2.policy_training_scope import configure_frame_timing_feature_freeze, apply_saved_training_scope
        if args.freeze_frame_timing_features:
            training_scope = configure_frame_timing_feature_freeze(model)
            if not training_scope["enabled"]:
                raise ValueError("explicit frame-timing feature freeze requires imitation initializer provenance")
        else:
            training_scope = apply_saved_training_scope(model)
        base_manifest["policy_training_scope"] = training_scope
        base_manifest["learning_rate_override"] = apply_learning_rate_override(model, learning_rate_override)
        base_manifest["target_kl_override"] = apply_target_kl_override(model, target_kl_override)
        base_manifest["entropy_coef_override"] = apply_entropy_coef_override(model, entropy_coef_override)
        base_manifest["direction_entropy_override"] = apply_direction_entropy_override(model, direction_entropy_override)
        # Explicit CLI choice applies to both new and resumed models. Each
        # collection creates its own snapshot; no copy survives an update.
        model.rollout_inference_device = args.rollout_inference_device
        base_manifest["rollout_inference"] = {
            "requested_device": args.rollout_inference_device,
            "training_device": str(model.device), "sync": "fresh_copy_before_each_frozen_batch",
            "sampling_rng": "torch_cpu" if args.rollout_inference_device == "cpu" else "torch_cuda",
            "checkpoint_rng": "existing_full_cpu_and_cuda_rng_state",
            "same_seed_same_cuda_action_sequence_claimed": False}
        if args.migrate_defense_semantics:
            from pvpbot2.defense_semantic_policy import migrate_defense_semantic_policy
            semantic_migration = migrate_defense_semantic_policy(model, observation_schema=normalization["schema"])
            write_json(output / "semantic_migration.json", semantic_migration)
        base_manifest.update(
            policy_class=f"{type(model.policy).__module__}.{type(model.policy).__name__}",
            policy_variant=getattr(model, "policy_variant", "native_mlp_tanh"),
            architecture_migration=getattr(model, "architecture_migration_manifest", None),
            exploration_migration=getattr(model, "exploration_migration_manifest", None),
            defense_semantic_migration=getattr(model, "defense_semantic_migration_manifest", None))
        base_manifest["defense_turn_migration"] = getattr(model, "defense_turn_migration_manifest", None)
        base_manifest["light_candidate_migration"] = getattr(model, "light_candidate_migration_manifest", None)
        base_manifest["animation_category_migration"] = getattr(model, "animation_category_migration_manifest", None)
        base_manifest["full_tactic_migration"] = getattr(model, "full_tactic_migration_manifest", None)
        base_manifest["this_run_full_tactic_migration"] = full_tactic_migration
        base_manifest['attack_facing_rule']=getattr(model.policy,'attack_facing_rule',None)
        base_manifest['attack_facing_migration']=getattr(model,'attack_facing_migration_manifest',None)
        base_manifest['heavy_tap_scope']=getattr(model.policy,'heavy_tap_scope',None)
        base_manifest['heavy_tap_scope_migration']=getattr(model,'heavy_tap_scope_migration_manifest',None)
        if args.sprint_attack_direction_gate:
            from pvpbot2.sprint_attack_distribution import SprintAttackPolicyMixin
            if not isinstance(model.policy, SprintAttackPolicyMixin):
                raise ValueError("Direction-conditioned masks require matching sampling/evaluation policy")
        base_manifest["sprint_prior_migration"] = getattr(model, "sprint_prior_manifest", None)
        base_manifest["light_wait_action_contract"] = getattr(model, "light_wait_action_contract", None)
        base_manifest["light_wait_prior_initialization"] = getattr(model, "light_wait_prior_manifest", None)
        base_manifest["none_prior_initialization"] = getattr(model, "none_prior_manifest", None)
        base_manifest["native_credit_assignment"] = dict(gamma=model.gamma, gae_lambda=model.gae_lambda,
            nominal_step_seconds=args.control_period_seconds,
            advantage_weight_decay_seconds=(-args.control_period_seconds / math.log(model.gamma * model.gae_lambda)
                if 0 < model.gamma * model.gae_lambda < 1 else None),
            implementation="unchanged native MaskablePPO GAE")
        warmup = cuda_warmup(model)
        with backend.paused_pump():
            write_json(output / "configuration.json", {**base_manifest, "warmup": warmup})
        if args.validate_only:
            save_report("validated_without_device_start")
            print(json.dumps({"output": str(output), "status": "validated_without_device_start", "gpu": gpu}, ensure_ascii=False))
            return 0
        if stop_file.exists():
            raise ExternalInterruption("stop_file_exists_before_start")
        from pvpbot2.gc_boundary import GCBoundary
        gc_guard = GCBoundary(disable_automatic=True)
        gc_guard.__enter__()
        backend.start()
        checkpoint("initial")

        def run_evaluation(label):
            result = evaluate_frozen(model, env, backend, kinds=args.eval_policies, episodes=args.eval_episodes,
                seed=args.eval_seed, deterministic=args.deterministic_evaluation,
                rhythm_period=args.rhythm_period_seconds, rhythm_jitter=args.rhythm_jitter_fraction,
                stop_file=stop_file, eval_trial_seconds=args.eval_trial_seconds,
                trial_offset=args.eval_trial_offset, frame_reference_lead_seconds=args.frame_reference_lead_seconds,
                inference_device=args.eval_inference_device,
                allow_stochastic_cpu=args.cpu_stochastic_evaluation)
            evaluations.append({"label": label, "policy_version": model.boundary_policy_version, "results": result})
            with backend.paused_pump():
                write_json(output / "evaluations" / f"{label}.json", evaluations[-1])
            save_report("evaluation_complete")

        if args.eval_episodes and not (args.mode == "train" and args.skip_initial_evaluation):
            run_evaluation("before_training" if args.mode == "train" else "frozen")
        if args.mode == "train":
            for batch in range(1, args.batches + 1):
                if stop_file.exists():
                    break
                backend.emit("execution_mode", mode="training", batch=batch,
                             trial_seconds=base_manifest["trial_horizons"]["training_trial_seconds"],
                             policy_version=model.boundary_policy_version)
                before_steps = model.num_timesteps
                began = time.perf_counter()
                callback = StopFileCallback(stop_file)
                if args.export_each_rollout_diagnostics or (args.export_first_rollout_diagnostics and batch == 1):
                    from stable_baselines3.common.callbacks import CallbackList
                    from pvpbot2.rollout_diagnostics import CompleteBatchDiagnosticCallback
                    callback = CallbackList([callback, CompleteBatchDiagnosticCallback(
                        output / "diagnostics" / ("first_complete_rollout" if batch == 1 else f"batch_{batch:04d}"),
                        metadata=dict(source_checkpoint=str(latest_candidate), source_config=str(output / "configuration.json"),
                                      policy_version=model.boundary_policy_version, gamma=model.gamma,
                                      gae_lambda=model.gae_lambda), paused_pump=backend.paused_pump)])
                from contextlib import nullcontext
                training_opening_scope = env.training_batch(model.num_timesteps) if use_opening_course else nullcontext()
                first_training_episode = len(backend.episodes)
                opponent_scope = (backend.alternate_training_opponents((args.seed + batch) % 2)
                                  if alternate_bundle is not None else nullcontext())
                with training_opening_scope, opponent_scope:
                    # One native update even if the session timer closes the final batch early.
                    timed = args.live_human_ppo and os.environ.get("PVPBOT_HUMAN_FINISH_AT")
                    if timed:
                        model.get_env().human_finish_at = float(timed)
                    model.learn(1 if timed else args.steps_per_batch, reset_num_timesteps=False, callback=callback)
                training_batches.append({"batch": batch, "sampled_steps": model.num_timesteps - before_steps,
                    "seconds": time.perf_counter() - began, "rollout": copy.deepcopy(model.last_rollout_audit),
                    "stop_reason": model.last_stop_reason, "policy_version": model.boundary_policy_version,
                    "native_train_metrics": ({key: float(value) if np.isfinite(value) else None
                        for key, value in model.logger.name_to_value.items()
                        if key.startswith("train/") and isinstance(value, (int, float, np.number))}
                        if model.last_rollout_audit.get("optimizer_completed") else None),
                    "native_train_metrics_scope": "native_logger_last_completed_update_only_not_per_minibatch",
                    "recent_collector_events": copy.deepcopy(model.boundary_events[-8:])})
                if alternate_bundle is not None:
                    fields=('episode_id','policy_version','opponent_model_manifest_sha256','opponent_arm_verified_sha',
                            'outcome','steps','terminal','truncated')
                    training_batches[-1]['frozen_opponent_bouts'] = [
                        {k:ep[k] for k in fields} for ep in backend.episodes[first_training_episode:]]
                backend.emit("GPU_update_accounting", batch=batch,
                    policy_version=model.boundary_policy_version,
                    sampled_steps=model.num_timesteps-before_steps,
                    native_optimizer_step_calls=model.last_rollout_audit.get("native_optimizer_step_calls"),
                    configured_epochs=model.n_epochs, configured_minibatch_size=model.batch_size,
                    optimizer_completed=model.last_rollout_audit.get("optimizer_completed", False),
                    sample_count_is_not_gradient_coverage=True)
                checkpoint(f"batch_{batch:04d}" if model.last_stop_reason is None else f"interrupted_{batch:04d}")
                save_report("sampling_interrupted" if model.last_stop_reason else "candidate_saved")
                if model.last_stop_reason is not None:
                    break
                if args.eval_episodes and batch % args.eval_every == 0:
                    run_evaluation(f"after_batch_{batch:04d}")
                print(json.dumps({"batch": batch, "steps": model.num_timesteps,
                    "candidate": latest_candidate, "policy_version": model.boundary_policy_version}, ensure_ascii=False), flush=True)
        final_status = ("sampling_interrupted" if model.last_stop_reason is not None else
                        "stop_requested" if stop_file.exists() else "stopped_after_bounded_run")
        save_report(final_status, final=True)
        return 0
    except ResourceStop as error:
        save_report("resource_stop", str(error), final=True)
        print(json.dumps({"status": "resource_stop", "resource_stop": resource_stop,
                          "latest_recoverable_candidate": latest_candidate}, ensure_ascii=False), flush=True)
        return 0
    except BaseException as error:
        backend.stop(f"entrypoint_error:{type(error).__name__}")
        try:
            # A failed write is retained, never blindly retried into another
            # partial checkpoint on a full disk. An optimizer OOM stays tainted
            # and cannot replace the preceding recoverable CUDA candidate.
            if model is not None and backend.started and not checkpoint_failures:
                checkpoint("exception", raise_resource_stop=False)
            save_report("failed_or_interrupted", f"{type(error).__name__}: {error}", final=True)
        except BaseException as save_error:
            print(f"Save/paused-monitor failure: {type(save_error).__name__}: {save_error}", file=sys.stderr, flush=True)
        raise
    finally:
        try:
            backend.close()
        finally:
            if gc_guard is not None:
                gc_guard.__exit__(None, None, None)
                try:
                    write_json(output / "gc_boundary_final.json", gc_guard.snapshot())
                except OSError as diagnostic_error:
                    print(json.dumps({"gc_diagnostic_write_failed": type(diagnostic_error).__name__,
                                      "devices_already_closed": backend.closed}), file=sys.stderr, flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
