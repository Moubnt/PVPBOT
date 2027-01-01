"""Native PPO update of an explicitly reserved, never-optimized closed batch.

No environment, network, reader or input is constructed here. Integrity and
single-consumption checks live in pending_rollout; GAE and SGD remain upstream.
"""
from __future__ import annotations

import time
import numpy as np
import torch
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer


def prepare_buffer(model, arrays, *, closed_ends, tolerance=2e-5, behavior_inference_device="model"):
    """Verify saved behavior probabilities/values without drawing an action."""
    if model.device.type != 'cuda' or model._optimizer_tainted:
        raise ValueError('requires CUDA and an untainted checkpoint')
    size = len(arrays['reward'])
    shape = tuple(model.observation_space.shape)
    dimensions = len(model.action_space.nvec)
    expected = dict(obs=((size, 1, *shape), np.float32),
        action=((size, 1, dimensions), np.int64), reward=((size, 1), np.float32),
        raw_reward=((size, 1), np.float32), episode_start=((size, 1), np.bool_),
        value=((size, 1, 1), np.float32), log_prob=((size, 1), np.float32),
        mask=((size, 1, int(sum(model.action_space.nvec))), np.bool_))
    for key, (expected_shape, dtype) in expected.items():
        array = arrays[key]
        if array.shape != expected_shape or array.dtype != dtype or not np.isfinite(array).all():
            raise ValueError('native array shape/dtype/finite mismatch: ' + key)
    if size < 2 or not closed_ends or closed_ends[-1] != size:
        raise ValueError('requires a closed batch of at least two transitions')
    if sorted(set(closed_ends)) != list(closed_ends) or closed_ends[0] <= 0:
        raise ValueError('invalid episode boundaries')
    starts = np.zeros(size, dtype=bool)
    starts[[0] + list(closed_ends[:-1])] = True
    if not np.array_equal(arrays['episode_start'][:, 0], starts):
        raise ValueError('saved episode starts do not match closed receipts')
    if not np.array_equal(arrays['raw_reward'], arrays['reward']):
        raise ValueError('this consumer supports true death batches only')
    if behavior_inference_device not in ('model', 'cpu'):
        raise ValueError('unknown behavior inference device')
    if behavior_inference_device == 'cpu' and getattr(model, 'rollout_inference_device', None) != 'cpu':
        raise ValueError('CPU behavior verification requires saved CPU rollout provenance')
    model.policy.set_training_mode(False)
    def errors(policy, device, chunk):
        maximum_log = maximum_value = 0.
        with torch.no_grad():
            for offset in range(0, size, chunk):
                part = slice(offset, offset + chunk)
                values, logs, _ = policy.evaluate_actions(
                    torch.as_tensor(arrays['obs'][part, 0], device=device),
                    torch.as_tensor(arrays['action'][part, 0], device=device),
                    action_masks=arrays['mask'][part, 0])
                log_error = np.abs(logs.cpu().numpy() - arrays['log_prob'][part, 0])
                value_error = np.abs(values.cpu().numpy() - arrays['value'][part, 0])
                if not np.isfinite(log_error).all() or not np.isfinite(value_error).all():
                    raise ValueError('nonfinite behavior verification')
                maximum_log = max(maximum_log, float(log_error.max()))
                maximum_value = max(maximum_value, float(value_error.max()))
        return maximum_log, maximum_value
    cuda_errors = errors(model.policy, model.device, 128)
    maximum_log_error, maximum_value_error = cuda_errors
    if behavior_inference_device == 'cpu':
        # Verify against the actual saved sampler, including its one-row GEMM.
        # CUDA float32 re-evaluation is a separate, bounded numerical check.
        from .frozen_inference import frozen_rollout_policy
        policy, device = frozen_rollout_policy(model, device='cpu')
        maximum_log_error, maximum_value_error = errors(policy, device, 1)
        if max(cuda_errors) > 1e-4:
            raise ValueError(f'CPU/CUDA policy numerical discrepancy: {cuda_errors}')
    if maximum_log_error > tolerance or maximum_value_error > tolerance:
        raise ValueError(f'behavior checkpoint mismatch: log={maximum_log_error}, value={maximum_value_error}')
    buffer = MaskableRolloutBuffer(size, model.observation_space, model.action_space,
        model.device, gamma=model.gamma, gae_lambda=model.gae_lambda,
        n_envs=1, **model.rollout_buffer_kwargs)
    for index in range(size):
        buffer.add(arrays['obs'][index], arrays['action'][index], arrays['reward'][index],
            arrays['episode_start'][index], torch.as_tensor(arrays['value'][index], device=model.device),
            torch.as_tensor(arrays['log_prob'][index], device=model.device),
            action_masks=arrays['mask'][index])
    buffer.compute_returns_and_advantage(last_values=torch.zeros(1, device=model.device),
                                         dones=np.ones(1, dtype=bool))
    if not np.isfinite(buffer.returns).all() or not np.isfinite(buffer.advantages).all():
        raise ValueError('nonfinite native returns')
    return buffer, dict(steps=size, max_log_probability_error=maximum_log_error,
        max_value_error=maximum_value_error, tolerance=tolerance,
        behavior_inference_device=behavior_inference_device,
        cuda_max_log_probability_error=cuda_errors[0], cuda_max_value_error=cuda_errors[1],
        gae='sb3_contrib.MaskableRolloutBuffer.compute_returns_and_advantage',
        last_done=True, episode_starts=np.flatnonzero(starts).tolist())


def native_update(model, buffer):
    """One upstream update; callers MUST reserve the artifact before entry."""
    if model.device.type != 'cuda' or model._optimizer_tainted or not buffer.full:
        raise ValueError('CUDA, untainted optimizer and full buffer required')
    size = buffer.buffer_size
    if size < 2:
        raise ValueError('batch too small')
    configured = model.batch_size
    effective = min(configured or size, size)
    if model.normalize_advantage:
        while effective >= 2 and size % effective == 1:
            effective -= 1
        if effective < 2:
            effective = size
    before_steps, before_epochs = model.num_timesteps, model._n_updates
    before_version = model.boundary_policy_version
    model.rollout_buffer = buffer
    model.batch_size = effective
    model._current_progress_remaining = max(0., model._current_progress_remaining)
    model._optimizer_tainted = True
    began = time.perf_counter()
    try:
        # Deliberately no live BoundaryBackend hook: the source run is stopped,
        # and this offline consumer cannot start or observe another fight.
        MaskablePPO.train(model)
        torch.cuda.synchronize(model.device)
        if model.num_timesteps != before_steps or model._n_updates <= before_epochs:
            raise RuntimeError('native update counters inconsistent')
        if not all(torch.isfinite(p).all().item() for p in model.policy.parameters()):
            raise RuntimeError('nonfinite optimized parameter')
        if not all(torch.isfinite(value).all().item()
                   for state in model.policy.optimizer.state.values()
                   for value in state.values() if isinstance(value, torch.Tensor)):
            raise RuntimeError('nonfinite optimized Adam state')
        model.boundary_policy_version = before_version + 1
        model._optimizer_tainted = False
    finally:
        model.batch_size = configured
        model._batch_ready = False
        model._last_obs = None
        model._last_episode_starts = np.ones(1, dtype=bool)
    return dict(steps_optimized=size, optimizer_wall_seconds=time.perf_counter()-began,
        configured_batch_size=configured, effective_batch_size=effective,
        native_epochs_added=model._n_updates-before_epochs,
        policy_version_before=before_version, policy_version_after=model.boundary_policy_version,
        num_timesteps_before=before_steps, num_timesteps_after=model.num_timesteps,
        new_sampling_steps=0, environment_started=False)
