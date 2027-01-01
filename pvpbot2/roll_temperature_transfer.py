"""One detached, checkpoint-time None/Roll action-head temperature transfer."""
from __future__ import annotations

from copy import deepcopy
import math
from numbers import Number
import uuid

import numpy as np
import torch
from torch import nn
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer

from .checkpoint import capture_rng_state, restore_rng_state
from .model_migration import optimizer_state_hashes, parameter_hashes

SCHEMA = "pvpbot2_roll_temperature_transfer_v1"
NONE_ROW, ROLL_ROW = 12, 13
ROWS = (NONE_ROW, ROLL_ROW)
SCALE = .05


def migrate_roll_temperature(model, *, scale=SCALE, evidence_source: str):
    """Scale exactly action-head rows 12/13 once; this is never a runtime rule."""
    rng = capture_rng_state()
    try:
        return _migrate(model, scale=scale, evidence_source=evidence_source)
    finally:
        restore_rng_state(rng)


def _migrate(model, *, scale, evidence_source):
    if (isinstance(scale, bool) or not isinstance(scale, Number) or not math.isfinite(float(scale))
            or float(scale) != SCALE):
        raise ValueError("only the reviewed scale 0.05 (temperature 20) is supported")
    if not isinstance(model, MaskablePPO) or model.get_env() is not None:
        raise ValueError("requires a detached MaskablePPO checkpoint")
    if hasattr(model, "roll_temperature_transfer_manifest"):
        raise ValueError("roll temperature transfer was already applied")
    if any(getattr(model, name, False) for name in
           ("_optimizer_tainted", "_architecture_migration_failed", "_observation_migration_failed", "_batch_ready")):
        raise ValueError("cannot transfer a tainted checkpoint or pending rollout")
    if not isinstance(evidence_source, str) or not evidence_source.strip():
        raise ValueError("nonempty evidence_source is required")
    policy = model.policy
    if (not np.array_equal(getattr(model.action_space, "nvec", None), [9, 3, 4])
            or type(policy.action_net) is not nn.Linear or policy.action_net.out_features != 16
            or policy.action_net.bias is None or policy.action_net.weight.dtype != torch.float32
            or type(policy.optimizer) is not torch.optim.Adam or len(policy.optimizer.param_groups) != 1
            or type(model.rollout_buffer) is not MaskableRolloutBuffer):
        raise ValueError("requires native float32 [9,3,4] action head, Adam, and maskable buffer")
    named = dict(policy.named_parameters())
    weight, bias = policy.action_net.weight, policy.action_net.bias
    if named.get("action_net.weight") is not weight or named.get("action_net.bias") is not bias:
        raise ValueError("action-head parameter mapping is not native")
    grouped = [p for group in policy.optimizer.param_groups for p in group["params"]]
    if len(grouped) != len(set(grouped)) or set(grouped) != set(named.values()):
        raise ValueError("Adam membership must exactly match policy parameters")
    states = {}
    for name, parameter in (("action_net.weight", weight), ("action_net.bias", bias)):
        state = policy.optimizer.state.get(parameter)
        if not state or not all(isinstance(state.get(k), torch.Tensor) and state[k].shape == parameter.shape
                                for k in ("exp_avg", "exp_avg_sq")):
            raise ValueError("action-head Adam moments must exist with native shapes")
        step = state.get("step")
        if not ((isinstance(step, torch.Tensor) and step.numel() == 1) or isinstance(step, Number)):
            raise ValueError("action-head Adam step is invalid")
        states[name] = state
    before_parameters, before_adam = parameter_hashes(model), optimizer_state_hashes(model)
    counters = {name: getattr(model, name) for name in ("num_timesteps", "_n_updates", "_episode_num")}
    if hasattr(model, "boundary_policy_version"):
        counters["boundary_policy_version"] = model.boundary_policy_version
    discarded = {"buffer_size": model.rollout_buffer.buffer_size, "pos": model.rollout_buffer.pos,
                 "full": model.rollout_buffer.full, "last_observation_present": model._last_obs is not None}
    snapshots = {name: (parameter.detach()[list(ROWS)].clone(), state["exp_avg"][list(ROWS)].clone(),
                        state["exp_avg_sq"][list(ROWS)].clone())
                 for name, parameter, state in (("action_net.weight", weight, states["action_net.weight"]),
                                                 ("action_net.bias", bias, states["action_net.bias"]))}
    old_runtime = (model._last_obs, model._last_original_obs, model._last_episode_starts,
                   model.rollout_buffer.pos, model.rollout_buffer.full, getattr(model, "_batch_ready", None))
    try:
        with torch.no_grad():
            for parameter, state in ((weight, states["action_net.weight"]), (bias, states["action_net.bias"])):
                indices = torch.as_tensor(ROWS, device=parameter.device)
                parameter.index_copy_(0, indices, parameter.index_select(0, indices) * SCALE)
                state["exp_avg"].index_fill_(0, indices, 0.)
                state["exp_avg_sq"].index_fill_(0, indices, 0.)
        model.rollout_buffer.reset(); model._last_obs = model._last_original_obs = None
        model._last_episode_starts = np.ones(model.n_envs, dtype=bool)
        if hasattr(model, "_batch_ready"): model._batch_ready = False
        after_parameters, after_adam = parameter_hashes(model), optimizer_state_hashes(model)
        if any(after_parameters[name] != digest for name, digest in before_parameters.items()
               if name not in ("action_net.weight", "action_net.bias")):
            raise RuntimeError("a non-None/Roll parameter changed")
        if counters != {name: getattr(model, name) for name in counters}:
            raise RuntimeError("training counters changed")
        manifest = {"schema": SCHEMA, "migration_id": uuid.uuid4().hex, "evidence_source": evidence_source,
                    "action_dimensions": [9, 3, 4], "action_head_rows": {"none": NONE_ROW, "roll": ROLL_ROW},
                    "scale": SCALE, "temperature": 20., "runtime_temperature": False,
                    "runtime_probability_floor": False, "forced_actions": False,
                    "changed_parameters": ["action_net.weight", "action_net.bias"], "changed_rows_only": list(ROWS),
                    "other_action_head_rows_preserved": True,
                    "adam": {"reset_rows": list(ROWS), "reset_fields": ["exp_avg", "exp_avg_sq"],
                             "shared_step_preserved": True, "other_rows_preserved": True,
                             "optimizer_object_preserved": True},
                    "counters": counters, "rng": "all_global_rng_restored_after_migration",
                    "discarded_rollout": discarded, "rollout_replay_allowed": False,
                    "resume_boundary": "fresh_episode_required", "training_performed": False,
                    "policy_parameters_before": before_parameters, "policy_parameters_after": after_parameters,
                    "adam_state_before": before_adam, "adam_state_after": after_adam}
        model.roll_temperature_transfer_manifest = deepcopy(manifest)
        model.policy_variant = str(getattr(model, "policy_variant", "native")) + "+roll_temperature_transfer_t20_v1"
        return manifest
    except BaseException:
        with torch.no_grad():
            for name, parameter, state in (("action_net.weight", weight, states["action_net.weight"]),
                                           ("action_net.bias", bias, states["action_net.bias"])):
                old, avg, sq = snapshots[name]
                indices = torch.as_tensor(ROWS, device=parameter.device)
                parameter.index_copy_(0, indices, old)
                state["exp_avg"].index_copy_(0, indices, avg)
                state["exp_avg_sq"].index_copy_(0, indices, sq)
        model._last_obs, model._last_original_obs, model._last_episode_starts, model.rollout_buffer.pos, model.rollout_buffer.full, ready = old_runtime
        if hasattr(model, "_batch_ready"): model._batch_ready = ready
        raise
