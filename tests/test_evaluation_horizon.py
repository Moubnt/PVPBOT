"""Frozen evaluation duration changes with synthetic closed boundaries only."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from pvpbot2.evaluation_horizon import EvaluationHorizon, validate_eval_trial_seconds, trial_horizon_metadata
from scripts.train_live import evaluate_frozen, main, parser


class Backend:
    stage = 'A_roll'
    attack_delay_range = (.25, 2.8)

    def __init__(self, seconds=120.):
        self._trial_seconds = seconds
        self.active = False
        self.rng = np.random.default_rng(123)
        self.episodes, self.events, self.trace, self.streams = [], [], [], []
        self.need_reset = False

    @property
    def trial_seconds(self):
        return self._trial_seconds

    @trial_seconds.setter
    def trial_seconds(self, value):
        assert not self.active
        self.trace.append(('horizon_write', value))
        self._trial_seconds = value

    def emit(self, event, **values):
        self.events.append(dict(event=event, **values))

    def record_policy_sample(self, **values):
        pass


class Env:
    def __init__(self, backend, *, fail_step=False, fail_stop=False):
        self.backend = backend
        self.waiting_for_begin, self.updating, self._pending_action = True, False, None
        self.latest_frame = None
        self.now, self.count = 0., 0
        self.fail_step, self.fail_stop = fail_step, fail_stop

    def clock(self):
        return self.now

    def begin_next_episode(self, version):
        assert self.waiting_for_begin and not self.backend.active
        self.backend.active, self.waiting_for_begin = True, False
        self.count += 1
        self.now += .1
        self.latest_frame = SimpleNamespace(sampled_at=self.now, episode_id=str(self.count))
        self.backend.streams.append((self.backend.trial_seconds, float(self.backend.rng.random())))
        return np.zeros((1, 2), dtype=np.float32)

    def action_masks(self):
        mask = np.zeros((1, 16), dtype=bool)
        mask[0, [0, 9, 12, 13]] = True
        return mask

    def step(self, action):
        if self.fail_step:
            raise RuntimeError('fixture sampling failure')
        self.now += self.backend.trial_seconds
        self.latest_frame = SimpleNamespace(sampled_at=self.now, episode_id=str(self.count))
        self.backend.episodes.append(dict(damage_dealt=0., damage_taken=1.))
        self.backend.active, self.waiting_for_begin = False, True
        return np.zeros((1, 2), dtype=np.float32), np.array([-.1]), np.array([True]), [{}]

    def stop(self, reason):
        self.backend.trace.append(('stop', self.backend.trial_seconds, reason))
        self.backend.active, self.waiting_for_begin = False, True
        self._pending_action, self.updating = None, False
        if self.fail_stop:
            raise RuntimeError('fixture stop reporting failure after release')


class Policy:
    def set_training_mode(self, value):
        assert value is False

    def predict_values(self, observation):
        assert observation.device.type == 'cpu'
        return torch.tensor([.25])

    def __call__(self, observation, **kwargs):
        return torch.tensor([[0, 0, 0]]), self.predict_values(observation), torch.tensor([-.69314718])

    def get_distribution(self, observation, **kwargs):
        return SimpleNamespace(distributions=[None, None, SimpleNamespace(probs=torch.tensor([[.5, .5, 0., 0.]]))])


class EvaluationHorizonTests(unittest.TestCase):
    def run_frozen(self, backend, env, *, override=None, kinds=('noop', 'random', 'rhythm', 'model')):
        model = SimpleNamespace(_n_updates=8, boundary_policy_version=21, policy=Policy(), device=torch.device('cpu'))
        def restore(saved, generators):
            backend.trace.append(('rng_restore', backend.trial_seconds))
            backend.rng.bit_generator.state = saved
        with tempfile.TemporaryDirectory() as directory, \
                patch('scripts.train_live.capture_rng_state', side_effect=lambda generators: deepcopy(backend.rng.bit_generator.state)), \
                patch('scripts.train_live.restore_rng_state', side_effect=restore), \
                patch('scripts.train_live.torch.manual_seed'), patch('torch.cuda.is_available', return_value=False):
            result = evaluate_frozen(model, env, backend, kinds=kinds, episodes=2, seed=907,
                deterministic=False, rhythm_period=.4, rhythm_jitter=.1,
                stop_file=Path(directory) / 'STOP', eval_trial_seconds=override)
        self.assertEqual(model._n_updates, 8)
        self.assertIsNone(model._last_obs)
        return result

    def test_all_policy_streams_share_override_then_training_duration_is_restored(self):
        backend = Backend()
        original_rng = deepcopy(backend.rng.bit_generator.state)
        results = self.run_frozen(backend, Env(backend), override=30.)
        self.assertEqual(backend.trial_seconds, 120.)
        self.assertEqual(backend.trace, [('horizon_write', 30.), ('horizon_write', 120.), ('rng_restore', 120.)])
        self.assertEqual(backend.rng.bit_generator.state, original_rng)
        self.assertEqual(len(backend.streams), 8)
        self.assertTrue(all(stream == backend.streams[:2] for stream in
            (backend.streams[2:4], backend.streams[4:6], backend.streams[6:8])))
        self.assertTrue(all(event['evaluation_trial_seconds'] == 30. for event in backend.events))
        for result in results:
            self.assertEqual(result['evaluation_trial_seconds'], 30.)
            self.assertTrue(all(row['evaluation_trial_seconds'] == 30. and abs(row['combat_seconds'] - 30.) < 1e-9
                                for row in result['rows']))

    def test_default_none_does_not_write_configuration(self):
        backend = Backend(30.)
        results = self.run_frozen(backend, Env(backend), kinds=('noop',))
        self.assertEqual(backend.trace, [('rng_restore', 30.)])
        self.assertEqual(results[0]['evaluation_trial_seconds'], 30.)

    def test_rhythm_can_evaluate_mixed_move_roll_defense_without_learning_or_duration_change(self):
        backend = Backend(60.)
        backend.stage, backend.control_profile = 'D_pvp', 'roll_defense'
        backend.defense_mode, backend.defense_seconds = True, 60.
        results = self.run_frozen(backend, Env(backend), kinds=('rhythm',))
        self.assertEqual(results[0]['decision'], 'private_clock_schedule')
        self.assertEqual(results[0]['evaluation_trial_seconds'], 60.)
        self.assertEqual(results[0]['model_n_updates'], 8)
        self.assertEqual(backend.trial_seconds, 60.)
        backend.control_profile = 'standard'
        with self.assertRaisesRegex(ValueError, 'D roll_defense'):
            self.run_frozen(backend, Env(backend), kinds=('rhythm',))

    def test_inference_timing_persists_after_completed_or_failed_sampling(self):
        for fail in (False, True):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as directory:
                backend = Backend(30.)
                backend.output = Path(directory)
                env = Env(backend, fail_step=fail)
                if fail:
                    with self.assertRaisesRegex(RuntimeError, 'fixture sampling failure'):
                        self.run_frozen(backend, env, kinds=('model',))
                else:
                    self.run_frozen(backend, env, kinds=('model',))
                saved = json.loads((backend.output / 'frozen_inference_timing.json').read_text())
                self.assertEqual(saved['timing']['cycles'], 1 if fail else 2)
                self.assertLessEqual(len(saved['timing']['slow_cycles']), 128)
                self.assertIn('policy_forward_or_reference', saved['timing']['stage_totals'])
                self.assertIn('action_masks', saved['timing']['stage_totals'])
                self.assertEqual(saved['error'] is not None, fail)
                self.assertTrue(env.waiting_for_begin)
                self.assertFalse(backend.active)

    def test_sampling_and_stop_reporting_failures_restore_only_after_stop(self):
        for stop_fails in (False, True):
            with self.subTest(stop_fails=stop_fails):
                backend = Backend()
                with self.assertRaisesRegex(RuntimeError, 'fixture'):
                    self.run_frozen(backend, Env(backend, fail_step=True, fail_stop=stop_fails), override=30.)
                self.assertEqual(backend.trial_seconds, 120.)
                self.assertEqual(backend.trace[0], ('horizon_write', 30.))
                self.assertEqual(backend.trace[1][0:2], ('stop', 30.))
                self.assertEqual(backend.trace[2:], [('horizon_write', 120.), ('rng_restore', 120.)])

    def test_open_or_pending_boundary_cannot_be_mutated(self):
        for state in ('active', 'updating', 'pending'):
            backend = Backend()
            env = Env(backend)
            if state == 'active':
                backend.active = True
            elif state == 'updating':
                env.updating = True
            else:
                env._pending_action = [0, 0, 0]
            with self.assertRaisesRegex(RuntimeError, 'closed'):
                EvaluationHorizon(backend, env, 30.).activate()
            self.assertEqual(backend.trial_seconds, 120.)

    def test_validation_and_checkpoint_duration_metadata(self):
        for stage, seconds, delay in (('P0_attack', 30., 1.4), ('D_pvp', 30., 1.4),
                ('A_roll', 2.999, 0.), ('A_roll', float('nan'), 1.), ('A_roll', 3., 1.01)):
            with self.assertRaises(ValueError):
                validate_eval_trial_seconds(stage, seconds, delay)
        validate_eval_trial_seconds('A_roll', 3., 1.)
        validate_eval_trial_seconds('D_pvp', None, 1.4)
        self.assertIsNone(parser().parse_args([]).eval_trial_seconds)
        metadata = trial_horizon_metadata(Backend(), 30.)
        self.assertEqual(metadata['training_trial_seconds'], 120.)
        self.assertEqual(metadata['evaluation_trial_seconds'], 30.)
        for stage in ('D_pvp', 'P0_attack'):
            with patch('scripts.train_live.require_cuda') as cuda:
                with self.assertRaisesRegex(ValueError, 'only allowed'):
                    main(['--stage', stage, '--eval-trial-seconds', '30'])
                cuda.assert_not_called()


if __name__ == '__main__':
    unittest.main()


def test_frozen_evaluation_uses_same_forced_none_commit_hook(tmp_path):
    class HookBackend(Backend):
        def __init__(self):
            super().__init__()
            self.samples, self.proofs = [], []
        def prepare_forced_none_sampling(self, mask, *, decision_committed_at):
            assert np.array_equal(np.flatnonzero(mask), [0, 9, 12])
            return dict(source_sample_id="eval:0", decision_committed_at=decision_committed_at,
                        mask=tuple(bool(value) for value in mask))
        def verify_forced_none_sampling(self, token, *, action, log_probability, mask, inference_completed_at):
            assert tuple(int(value) for value in action) == (0, 0, 0)
            assert log_probability == 0.
            assert tuple(bool(value) for value in mask) == token["mask"]
            self.proofs.append(dict(token, inference_completed_at=inference_completed_at))
        def emit_forced_none_sampling(self, token, *, inference_completed_at):
            self.emit("forced_none_sampling_timing", **token, inference_completed_at=inference_completed_at)
        def record_policy_sample(self, **values):
            self.samples.append(values)

    class HookEnv(Env):
        def action_masks(self):
            mask = np.zeros((1, 16), dtype=bool)
            mask[0, [0, 9, 12]] = True
            return mask

    class NonePolicy(Policy):
        def __call__(self, observation, **kwargs):
            return torch.tensor([[0, 0, 0]]), self.predict_values(observation), torch.tensor([0.])

    backend = HookBackend()
    env = HookEnv(backend)
    model = SimpleNamespace(_n_updates=8, boundary_policy_version=21,
                            policy=NonePolicy(), device=torch.device("cpu"))
    with patch("scripts.train_live.capture_rng_state", side_effect=lambda generators: deepcopy(backend.rng.bit_generator.state)), \
            patch("scripts.train_live.restore_rng_state", side_effect=lambda saved, generators: setattr(backend.rng.bit_generator, "state", saved)), \
            patch("scripts.train_live.torch.manual_seed"), patch("torch.cuda.is_available", return_value=False):
        evaluate_frozen(model, env, backend, kinds=("model",), episodes=1, seed=907,
            deterministic=True, rhythm_period=.4, rhythm_jitter=.1, stop_file=tmp_path / "STOP")
    assert backend.samples[0]["sampled_at"] == backend.proofs[0]["decision_committed_at"]
    assert any(event["event"] == "forced_none_sampling_timing" for event in backend.events)
