"""Immutable SB3 training checkpoints. Importing this module performs no I/O.

Checkpoint loading is for trusted local files: SB3 and the auxiliary state use
Python pickle. Resume always resets the environment; game trajectories must not
be joined across a disconnect or an optimizer pause.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import pickle
import random
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch


def capture_rng_state(generators: dict[str, np.random.Generator] | None = None) -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "generators": {name: rng.bit_generator.state for name, rng in (generators or {}).items()},
    }


def restore_rng_state(state: dict, generators: dict[str, np.random.Generator] | None = None) -> None:
    provided = generators or {}
    missing = set(state.get("generators", {})) - set(provided)
    if missing:
        raise ValueError(f"Missing named random generators: {sorted(missing)}")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if state.get("torch_cuda") is not None:
        if not torch.cuda.is_available():
            raise RuntimeError("Checkpoint contains CUDA RNG state but CUDA is unavailable")
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    for name, rng_state in state.get("generators", {}).items():
        provided[name].bit_generator.state = rng_state


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save_checkpoint(
    model: Any,
    destination: str | Path,
    *,
    manifest: dict,
    extra_state: Any = None,
    generators: dict[str, np.random.Generator] | None = None,
    fixed_normalization: dict | None = None,
) -> Path:
    """Save weights, optimizer, counters, normalization, RNG and caller metadata.

    Destination must be new. Incomplete writes stay in a uniquely named staging
    directory for diagnosis; they are never exposed as a complete checkpoint.
    SB3's model zip already includes policy.optimizer state and model counters.
    Caller metadata should identify code/config/frame data/opponent and progress.
    """
    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Refusing to replace existing checkpoint: {destination}")
    staging = destination.with_name(f".{destination.name}.partial-{uuid.uuid4().hex}")
    staging.mkdir()
    rng_state = capture_rng_state(generators)
    model.save(staging / "model.zip")
    normalizer = model.get_vec_normalize_env()
    if normalizer is not None:
        normalizer.save(staging / "vecnormalize.pkl")
        normalization = {"kind": "VecNormalize", "file": "vecnormalize.pkl"}
    else:
        normalization = {"kind": "fixed" if fixed_normalization else "none", "config": fixed_normalization}
    with (staging / "rng.pkl").open("wb") as handle:
        pickle.dump(rng_state, handle, protocol=pickle.HIGHEST_PROTOCOL)
    with (staging / "extra_state.pkl").open("wb") as handle:
        pickle.dump(extra_state, handle, protocol=pickle.HIGHEST_PROTOCOL)
    versions = {}
    for package in ("stable-baselines3", "sb3-contrib", "gymnasium", "torch", "numpy"):
        versions[package] = importlib.metadata.version(package)
    metadata = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "algorithm": f"{type(model).__module__}.{type(model).__name__}",
        "num_timesteps": int(model.num_timesteps),
        "n_updates": int(getattr(model, "_n_updates", 0)),
        "resume_boundary": "new_episode_required",
        "normalization": normalization,
        "versions": versions,
        "manifest": manifest,
        "files": {path.name: _sha256(path) for path in staging.iterdir() if path.is_file()},
    }
    (staging / "manifest.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    # Both directories have the same parent/volume; Windows rename does not
    # replace an existing nonempty checkpoint.
    os.rename(staging, destination)
    return destination


def load_checkpoint(
    source: str | Path,
    *,
    env: Any,
    model_class: Any = None,
    device: str = "cpu",
    restore_rng: bool = True,
    generators: dict[str, np.random.Generator] | None = None,
) -> tuple[Any, dict, Any]:
    """Verify file integrity, load training state, then restore sampling RNG.

    Pass an unnormalized VecEnv when a saved VecNormalize exists. No environment
    state is restored: the next learn call must obtain a fresh first observation.
    """
    source = Path(source).resolve()
    metadata = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if metadata.get("schema_version") != 1:
        raise ValueError("Unsupported checkpoint schema")
    required = {"model.zip", "rng.pkl", "extra_state.pkl"}
    if metadata.get("normalization", {}).get("kind") == "VecNormalize":
        required.add("vecnormalize.pkl")
    if not required.issubset(metadata.get("files", {})):
        raise ValueError("Incomplete checkpoint manifest")
    for filename, expected in metadata["files"].items():
        path = (source / filename).resolve()
        if path.parent != source or not path.is_file() or _sha256(path) != expected:
            raise ValueError(f"Checkpoint integrity failure: {filename}")
    if model_class is None:
        from sb3_contrib import MaskablePPO
        model_class = MaskablePPO
    if metadata["normalization"]["kind"] == "VecNormalize":
        from stable_baselines3.common.vec_env import VecNormalize
        if isinstance(env, VecNormalize):
            raise ValueError("Pass an unnormalized VecEnv when loading saved VecNormalize")
        env = VecNormalize.load(str(source / "vecnormalize.pkl"), env)
    model = model_class.load(source / "model.zip", env=env, device=device, force_reset=True)
    # `requires_grad` is not represented in a policy state dict.  Saved scope
    # metadata lives on the SB3 model object and is re-applied without touching
    # weights, optimizer state, counters, or RNG.
    from .policy_training_scope import apply_saved_training_scope
    apply_saved_training_scope(model)
    with (source / "extra_state.pkl").open("rb") as handle:
        extra_state = pickle.load(handle)
    if restore_rng:
        with (source / "rng.pkl").open("rb") as handle:
            restore_rng_state(pickle.load(handle), generators)
    return model, metadata, extra_state
