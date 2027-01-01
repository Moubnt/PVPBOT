"""Write one completed boundary PPO batch for offline diagnostics.

Importing this module performs no I/O.  Exports are deliberately diagnostic
artifacts: the saved data must never be replayed as a new PPO rollout.
"""
from __future__ import annotations

import hashlib
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from .boundary_ppo import BoundaryMaskablePPO, DeferredBoundaryVecEnv


SCHEMA_VERSION = 1
_ARRAY_ATTRIBUTES = {
    "observations": "observations",
    "actions": "actions",
    "action_masks": "action_masks",
    "old_logprobs": "log_probs",
    "values": "values",
    "rewards": "rewards",
    "returns": "returns",
    "advantages": "advantages",
    "episode_starts": "episode_starts",
}
_TAINT_FLAGS = (
    "_optimizer_tainted",
    "_architecture_migration_failed",
    "_observation_migration_failed",
)


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _json_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(metadata, Mapping):
        raise TypeError("metadata must be a mapping")
    missing = [key for key in ("source_checkpoint", "source_config")
               if not isinstance(metadata.get(key), str) or not metadata[key].strip()]
    if missing:
        raise ValueError("metadata must provide nonempty " + ", ".join(missing) + " identifiers")
    try:
        return json.loads(json.dumps(dict(metadata), ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ValueError("metadata must be JSON-compatible and finite") from error


def _require_exportable(model: Any) -> DeferredBoundaryVecEnv:
    if type(model) is not BoundaryMaskablePPO:
        raise TypeError("requires a direct BoundaryMaskablePPO instance")
    env = model.get_env()
    from .episode_openings import OpeningDistanceVecEnv
    if type(env) not in (DeferredBoundaryVecEnv, OpeningDistanceVecEnv) or env.num_envs != 1:
        raise ValueError("requires the direct one-environment DeferredBoundaryVecEnv")
    if not env.waiting_for_begin or env.updating or env._pending_action is not None:
        raise RuntimeError("requires a closed, idle boundary without a pending action")
    tainted = [flag for flag in _TAINT_FLAGS if getattr(model, flag, False)]
    if tainted:
        raise RuntimeError("refuses tainted model state: " + ", ".join(tainted))
    audit = getattr(model, "last_rollout_audit", None)
    if not isinstance(audit, dict) or audit.get("status") != "complete_boundary":
        raise RuntimeError("requires a completed-boundary rollout audit")
    if audit.get("optimizer_completed") is not False:
        raise RuntimeError("requires a ready batch before native PPO training")
    if not getattr(model, "_batch_ready", False):
        raise RuntimeError("requires one ready, unconsumed batch")
    buffer = model.rollout_buffer
    if not getattr(buffer, "full", False) or buffer.pos != buffer.buffer_size or buffer.buffer_size < 2:
        raise RuntimeError("requires a full complete batch suitable for native PPO")
    return env


def _arrays(model: BoundaryMaskablePPO) -> dict[str, np.ndarray]:
    buffer = model.rollout_buffer
    arrays: dict[str, np.ndarray] = {}
    for saved_name, attribute in _ARRAY_ATTRIBUTES.items():
        value = getattr(buffer, attribute, None)
        if not isinstance(value, np.ndarray):
            raise RuntimeError(f"native rollout buffer has no ndarray {attribute}")
        if value.shape[0] != buffer.buffer_size:
            raise RuntimeError(f"native rollout buffer {attribute} has incomplete leading shape")
        arrays[saved_name] = value
    return arrays


def export_rollout_diagnostics(
    model: BoundaryMaskablePPO,
    destination: str | Path,
    *,
    metadata: Mapping[str, Any],
) -> Path:
    """Atomically save one ready native batch without consuming or changing it.

    ``metadata`` must include nonempty ``source_checkpoint`` and
    ``source_config`` identifiers.  The output contains ``rollout.npz`` and a
    manifest whose training disposition explicitly prohibits replay.
    """
    caller_metadata = _json_metadata(metadata)
    env = _require_exportable(model)
    arrays = _arrays(model)
    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Refusing to replace existing diagnostics: {destination}")
    staging = destination.with_name(f".{destination.name}.partial-{uuid.uuid4().hex}")
    staging.mkdir()
    try:
        rollout_file = staging / "rollout.npz"
        np.savez_compressed(rollout_file, **arrays)
        manifest = {
            "schema": "pvpbot2_rollout_diagnostics",
            "schema_version": SCHEMA_VERSION,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "algorithm": f"{type(model).__module__}.{type(model).__name__}",
            "policy_version": int(model.boundary_policy_version),
            "native_counters": {
                "num_timesteps": int(model.num_timesteps),
                "n_updates": int(getattr(model, "_n_updates", 0)),
                "episode_num": int(getattr(model, "_episode_num", 0)),
            },
            "boundary": {
                "waiting_for_begin": bool(env.waiting_for_begin),
                "updating": bool(env.updating),
                "pending_action": False,
                "audit_status": model.last_rollout_audit["status"],
                "optimizer_completed": model.last_rollout_audit["optimizer_completed"],
            },
            "buffer": {
                "buffer_size": int(model.rollout_buffer.buffer_size),
                "pos": int(model.rollout_buffer.pos),
                "full": bool(model.rollout_buffer.full),
                "arrays": {name: {"source_attribute": _ARRAY_ATTRIBUTES[name],
                                  "shape": list(value.shape), "dtype": value.dtype.str}
                           for name, value in arrays.items()},
            },
            "caller_metadata": caller_metadata,
            "training_disposition": "diagnostic_only_complete_batch_not_a_replay_source",
            "native_gae": "already_computed_before_export_no_bootstrap_recalculation",
            "files": {"rollout.npz": _sha256(rollout_file)},
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )
        # Same-parent rename mirrors checkpoint.save_checkpoint: a completed
        # directory appears only after both data and manifest are written.
        os.rename(staging, destination)
    except BaseException:
        # Preserve a failed staging directory for inspection, as checkpoints do.
        raise
    return destination


class CompleteBatchDiagnosticCallback(BaseCallback):
    """Explicit one-shot export at native on_rollout_end, before optimization.

    The caller supplies its existing closed-boundary heartbeat context. This
    callback owns no device, sampling loop or retry mechanism.
    """

    def __init__(self, destination, *, metadata, paused_pump):
        super().__init__()
        self.destination = destination
        self.metadata = _json_metadata(metadata)
        self.paused_pump = paused_pump
        self.exported = None

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        if self.exported is not None:
            return
        with self.paused_pump():
            self.exported = export_rollout_diagnostics(
                self.model, self.destination, metadata=self.metadata)
