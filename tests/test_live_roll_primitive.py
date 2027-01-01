"""A integration with real ledger/observation code and fake local input only."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import tempfile
import unittest
from unittest.mock import patch

from pvpbot2.live_env import LiveBackend
from pvpbot2.trajectory import CombatFrame
from tests.test_trajectory_micro import history, sample


class FakeRuntime:
    def __init__(self):
        self.state = dict(enabled=True, held=[], pending={})
        self.submissions = []
        self.fault_reason = None

    def snapshot(self):
        return deepcopy(self.state)

    def submit(self, request):
        assert self.state['enabled']
        self.submissions.append(request)
        self.state['held'] = ['w'] if request.direction == 1 else []


class FakeLocal:
    def __init__(self, rows):
        self.runtime = FakeRuntime()
        self.row = rows[0]
        self.remaining = iter(rows[1:])
        self.stop_reason = None

    def tick(self, **_kwargs):
        self.row = deepcopy(next(self.remaining))
        self.row['input'] = self.runtime.snapshot()
        return self.row

    def pause(self):
        self.runtime.state.update(enabled=False, held=[], pending={})

    def stop(self, reason):
        self.stop_reason = reason
        self.pause()


class LiveRollPrimitiveTests(unittest.TestCase):
    def backend(self, *, stage='A_roll', deadline=3., **kwargs):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        backend = LiveBackend(Path(__file__).resolve().parents[1], temp.name, 'fixture',
                              stage=stage, capture=False, **kwargs)
        source = history({15: (80, 100)})
        rows = [sample(source, .011 + n * .05, None if n == 0 else .011 + (n-1)*.05,
                       number=n) for n in range(4)]
        for row in rows:
            row['input'] = dict(enabled=True, held=[], pending={})
            for i, slot in enumerate(row['slots']):
                slot.update(stamina_raw=148, max_stamina=148, position_x=float(i),
                            position_y=0., position_z=0., facing_x=1. if i == 0 else -1.,
                            facing_z=0.)
        backend.local = FakeLocal(rows)
        backend.partner = SimpleNamespace(check=lambda: None, latest=None, renewer=None,
            command=lambda *_args, **_kwargs: 1, reached=lambda *_args: True)
        backend.started = backend.active = True
        backend.episode_id = 'fixture:1'
        backend.policy_version = 3
        backend.first_at, backend.deadline = .011, deadline
        backend.ledger.begin_episode(CombatFrame.from_sample(rows[0], episode_id=backend.episode_id,
                                                             mode='combat'), policy_version=3)
        backend.current = backend._frame(rows[0])
        backend.episode_stats = dict(controllable_tactic_decisions=0, roll_requests=0,
                                    light_requests=0, damage_dealt=0., damage_taken=0.)
        backend._start_pump = lambda: None
        backend._wait = lambda condition, *_args: self.assertTrue(condition())
        return backend

    def step(self, backend, action, now, logp=0.):
        with patch('pvpbot2.live_env.time.perf_counter', return_value=now):
            mask = backend.action_masks()
            backend.record_policy_sample(action, logp, .25, mask, 3, now)
            result = backend.step(action)
        return mask, result

    def test_duplicate_mask_keeps_real_damage_and_original_none_sample(self):
        backend = self.backend()
        first_mask, first = self.step(backend, [0, 0, 1], .02, -.4)
        self.assertTrue(first_mask[13])
        held_mask, second = self.step(backend, [0, 0, 0], .07)
        self.assertFalse(held_mask[13])
        self.assertTrue(held_mask[12])
        self.assertEqual(int(held_mask.sum()), 3)
        self.assertFalse(first.terminated or second.terminated)
        self.assertAlmostEqual(second.reward, -.2)
        self.assertEqual([r.direction for r in backend.local.runtime.submissions], [1, 1])
        self.assertEqual([r.tactic for r in backend.local.runtime.submissions], [1, 0])
        final_mask, _ = self.step(backend, [0, 0, 0], .13)
        self.assertTrue(final_mask[13])
        self.assertEqual(backend.local.runtime.submissions[-1].direction, 0)
        lines = [json.loads(line) for line in (backend.output/'transitions.jsonl').read_text(encoding='utf-8').splitlines()]
        transitions = [line for line in lines if line['event'] == 'transition']
        self.assertEqual(transitions[0]['action']['sampled_action'], [0, 0, 1])
        self.assertEqual(transitions[0]['action']['log_probability'], -.4)
        self.assertEqual(transitions[1]['action']['sampled_action'], [0, 0, 0])
        self.assertEqual(transitions[1]['action']['actual_mask'], held_mask.tolist())
        self.assertAlmostEqual(transitions[1]['reward'], -.2)
        audit = [e for e in backend.events if e['event'] == 'actuator_decision']
        self.assertEqual(audit[1]['sampled_action'], (0, 0, 0))
        self.assertEqual(audit[1]['primitive']['direction'], 1)
        self.assertEqual(audit[0]['submitted_at'], .02)

    def test_pending_observation_uses_row_time_without_backfilling_future_request(self):
        backend = self.backend()
        backend.roll_primitive.resolve(0, 1, now=.02)
        with patch.object(backend.observer, 'build', wraps=backend.observer.build) as build:
            for at, expected in [(.015, False), (.061, True), (.131, False)]:
                row = deepcopy(backend.local.row)
                row['read_ended'] = at
                for slot in row['slots']:
                    slot['sample_ended'] = at - .001
                backend._frame(row)
                self.assertEqual('roll' in build.call_args.kwargs['control'].pending, expected)

    def test_runtime_pending_still_masks_roll_after_primitive_deadline(self):
        backend = self.backend()
        backend.roll_primitive.resolve(0, 1, now=.02)
        backend.local.runtime.state['pending'] = {'space': 'old_request'}
        with patch('pvpbot2.live_env.time.perf_counter', return_value=.2):
            self.assertFalse(backend.action_masks()[13])
        backend.local.runtime.state['pending'] = {}
        with patch('pvpbot2.live_env.time.perf_counter', return_value=.2):
            self.assertTrue(backend.action_masks()[13])

    def test_pause_at_real_trial_boundary_and_stop_clear_ownership(self):
        backend = self.backend(deadline=.06)
        _, result = self.step(backend, [0, 0, 1], .02, -.4)
        self.assertTrue(result.terminated and result.boundary_closed)
        self.assertIsNone(backend.roll_primitive.snapshot()['deadline'])
        self.assertEqual(backend.local.runtime.snapshot()['held'], [])
        backend.roll_primitive.resolve(0, 1, now=.2)
        backend.stop('fixture_stop')
        self.assertIsNone(backend.roll_primitive.snapshot()['deadline'])

    def test_P0_keeps_original_output_and_normalization_schema(self):
        backend = self.backend(stage='P0_attack')
        before = backend.fixed_normalization()
        _, result = self.step(backend, [0, 0, 2], .02, -.4)
        request = backend.local.runtime.submissions[0]
        self.assertEqual((request.direction, request.tactic), (0, 2))
        self.assertIsNone(backend.roll_primitive.snapshot()['deadline'])
        self.assertEqual(before, backend.fixed_normalization())
        self.assertFalse(backend.public_configuration()['actuator']['enabled'])
        self.assertFalse(result.terminated)

    def test_new_trial_clears_before_maintenance_even_when_prepare_fails(self):
        backend = self.backend()
        backend.active = False
        backend.need_reset = False
        backend.roll_primitive.resolve(0, 1, now=.02)
        def fail_prepare():
            self.assertIsNone(backend.roll_primitive.snapshot()['deadline'])
            raise RuntimeError('fixture stops before any maintenance')
        backend._prepare = fail_prepare
        with self.assertRaisesRegex(RuntimeError, 'fixture stops'):
            backend.begin_next_episode(4)

    def test_continuous_defense_uses_private_frozen_opponent_and_one_episode(self):
        backend = self.backend(trial_seconds=30, a_opponent_style='defense_random_light',
                               attack_delay_range=(.25, 2.8), attack_interval_range=(.95, 1.5))
        backend.active, backend.need_reset = False, False
        backend.ledger = type(backend.ledger)()
        prepared, commands = [], []
        backend._prepare = lambda: prepared.append('episode_boundary')
        backend.local.resume = lambda: None
        def command(mode, args, **kwargs):
            commands.append((mode, args, kwargs))
            return 1
        backend.partner.command = command
        first = backend.begin_next_episode(4)
        self.assertAlmostEqual(backend.deadline-first.sampled_at, 30.)
        self.assertEqual(prepared, ['episode_boundary'])
        mode, args, options = commands[0]
        self.assertEqual(mode, 'opponent')
        self.assertEqual(args['style'], 'defense_random_light')
        self.assertEqual(args['duration_s'], 30.)
        self.assertEqual(args['tail_s'], 2)
        self.assertEqual(args['frozen_config'], dict(start_delay_s=[.25, 2.8],
            defense_interval_s=[.95, 1.5], blank_probability=.2))
        self.assertNotIn('start_delay_range_s', args)
        self.assertTrue(options['next_round'])
        # The opportunity clock, seed and answer never add a policy feature.
        self.assertEqual(first.observation.shape, (7918,))
        self.assertFalse(backend.public_configuration()['scenario']['within_trial_reset_or_reposition'])

    def test_continuous_opponent_rejected_for_P0_and_bad_interval(self):
        with self.assertRaisesRegex(ValueError, 'requires A_roll'):
            self.backend(stage='P0_attack', a_opponent_style='defense_random_light')
        with self.assertRaisesRegex(ValueError, 'Invalid continuous'):
            self.backend(attack_interval_range=(2, 1))


if __name__ == '__main__':
    unittest.main()
