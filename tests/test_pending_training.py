import copy
import numpy as np
import pytest
import torch
import gymnasium as gym
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer
from stable_baselines3.common.logger import configure

from pvpbot2.boundary_ppo import BoundaryMaskablePPO
from pvpbot2.checkpoint import capture_rng_state, restore_rng_state
from pvpbot2.pending_training import prepare_buffer, native_update

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA update required')


class NoInputEnv(gym.Env):
    observation_space = gym.spaces.Box(-10, 10, (6,), dtype=np.float32)
    action_space = gym.spaces.MultiDiscrete([9, 3, 4])

    def reset(self, **kwargs):
        raise AssertionError('offline update must never reset an environment')

    def step(self, action):
        raise AssertionError('offline update must never act')


def fixture():
    torch.set_num_threads(1)
    model = BoundaryMaskablePPO('MlpPolicy', NoInputEnv(), n_steps=6, batch_size=4,
        n_epochs=2, gamma=.9, gae_lambda=1., seed=43, device='cuda')
    model.env = None
    model.set_logger(configure(format_strings=[]))
    model.num_timesteps = 19
    model.boundary_policy_version = 7
    arrays = dict(obs=np.random.default_rng(91).normal(size=(6, 1, 6)).astype(np.float32),
        mask=np.ones((6, 1, 16), dtype=bool),
        episode_start=np.array([[1], [0], [0], [1], [0], [0]], dtype=bool),
        reward=np.array([[0], [0], [2], [0], [0], [-3]], dtype=np.float32))
    arrays['raw_reward'] = arrays['reward'].copy()
    # Include singleton-maintenance categories; their old logp is retained.
    arrays['mask'][2, 0, :] = False
    arrays['mask'][2, 0, [0, 9, 12]] = True
    with torch.no_grad():
        action, value, log = model.policy(torch.as_tensor(arrays['obs'][:, 0], device='cuda'),
                                          action_masks=arrays['mask'][:, 0])
    arrays.update(action=action.cpu().numpy()[:, None], value=value.cpu().numpy()[:, None],
                  log_prob=log.cpu().numpy()[:, None])
    return model, arrays


def test_native_returns_preserve_episode_boundaries_and_zero_choice_rows():
    model, arrays = fixture()
    rng = capture_rng_state()
    buffer, audit = prepare_buffer(model, arrays, closed_ends=[3, 6])
    after = capture_rng_state()
    assert torch.equal(rng['torch_cpu'], after['torch_cpu'])
    assert all(torch.equal(a, b) for a, b in zip(rng['torch_cuda'], after['torch_cuda']))
    np.testing.assert_array_equal(rng['numpy'][1], after['numpy'][1])
    np.testing.assert_allclose(buffer.returns[:, 0], [1.62, 1.8, 2, -2.43, -2.7, -3], atol=2e-6)
    np.testing.assert_array_equal(buffer.action_masks, arrays['mask'])
    assert buffer.log_probs[2, 0] == 0 and audit['episode_starts'] == [0, 3]


def test_cpu_sampler_verification_keeps_gpu_training_and_rejects_changed_logp():
    from pvpbot2.frozen_inference import frozen_rollout_policy
    model, arrays = fixture()
    model.rollout_inference_device = 'cpu'
    policy, device = frozen_rollout_policy(model, device='cpu')
    with torch.no_grad():
        for i in range(6):
            action, value, log = policy(torch.as_tensor(arrays['obs'][i], device=device),
                                       action_masks=arrays['mask'][i])
            arrays['action'][i] = action.numpy()
            arrays['value'][i] = value.numpy()
            arrays['log_prob'][i] = log.numpy()
    before = capture_rng_state()
    buffer, audit = prepare_buffer(model, arrays, closed_ends=[3,6], behavior_inference_device='cpu')
    assert buffer.device.type == 'cuda' and audit['max_log_probability_error'] < 2e-5
    assert audit['behavior_inference_device'] == 'cpu'
    assert torch.equal(before['torch_cpu'], capture_rng_state()['torch_cpu'])
    arrays['log_prob'][0,0] += .01
    with pytest.raises(ValueError):
        prepare_buffer(model, arrays, closed_ends=[3,6], behavior_inference_device='cpu')


def test_update_matches_direct_upstream_parameters_adam_and_rng():
    model, arrays = fixture()
    reference = copy.deepcopy(model)
    reference.set_logger(configure(format_strings=[]))
    buffer, _ = prepare_buffer(model, arrays, closed_ends=[3, 6])
    direct = MaskableRolloutBuffer(6, model.observation_space, model.action_space, 'cuda',
                                   gamma=.9, gae_lambda=1., n_envs=1)
    for i in range(6):
        direct.add(arrays['obs'][i], arrays['action'][i], arrays['reward'][i], arrays['episode_start'][i],
            torch.as_tensor(arrays['value'][i], device='cuda'),
            torch.as_tensor(arrays['log_prob'][i], device='cuda'), action_masks=arrays['mask'][i])
    direct.compute_returns_and_advantage(torch.zeros(1, device='cuda'), np.ones(1, dtype=bool))
    reference.rollout_buffer = direct
    rng = capture_rng_state()
    MaskablePPO.train(reference)
    expected_rng = capture_rng_state()
    restore_rng_state(rng)
    result = native_update(model, buffer)
    for name, parameter in model.policy.state_dict().items():
        assert torch.equal(parameter, reference.policy.state_dict()[name]), name
    actual_adam = model.policy.optimizer.state_dict()['state']
    expected_adam = reference.policy.optimizer.state_dict()['state']
    for key, state in actual_adam.items():
        for field, value in state.items():
            assert torch.equal(value, expected_adam[key][field]), (key, field)
    np.testing.assert_array_equal(capture_rng_state()['numpy'][1], expected_rng['numpy'][1])
    assert result['new_sampling_steps'] == 0 and model.num_timesteps == 19
    assert model._n_updates == 2 and model.boundary_policy_version == 8
    assert model._optimizer_tainted is False


@pytest.mark.parametrize('corruption', ['start', 'logp', 'value', 'reward', 'value_shape'])
def test_reject_bad_saved_behavior_without_update(corruption):
    model, arrays = fixture()
    if corruption == 'start':
        arrays['episode_start'][3, 0] = False
    elif corruption == 'logp':
        arrays['log_prob'][1, 0] += .1
    elif corruption == 'value':
        arrays['value'][1, 0, 0] += .1
    elif corruption == 'value_shape':
        arrays['value'] = arrays['value'][:, :, 0]
    else:
        arrays['reward'][1, 0] += 1
    with pytest.raises(ValueError):
        prepare_buffer(model, arrays, closed_ends=[3, 6])
    assert model._n_updates == 0 and model.num_timesteps == 19


def test_partial_optimizer_failure_keeps_tainted_state(monkeypatch):
    model, arrays = fixture()
    buffer, _ = prepare_buffer(model, arrays, closed_ends=[3, 6])
    original = model.policy.optimizer.step
    def failed_step(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError('after_real_adam')
    monkeypatch.setattr(model.policy.optimizer, 'step', failed_step)
    with pytest.raises(RuntimeError, match='after_real_adam'):
        native_update(model, buffer)
    assert model._optimizer_tainted and model.boundary_policy_version == 7
    with pytest.raises(ValueError):
        native_update(model, buffer)
