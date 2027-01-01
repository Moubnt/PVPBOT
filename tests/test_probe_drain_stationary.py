"""Stationary D diagnostic adapter: fake controllers, no frames/model/devices."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
import tempfile
from unittest.mock import patch

import numpy as np

from pvpbot2.diagnostic_stationary import StationaryDiagnosticBackend, VERSION, stationary_target_action
from pvpbot2.full_pvp_env import FullPVPBackend, STYLES
from pvpbot2.boundary_ppo import DeferredBoundaryVecEnv
from scripts.probe_drain_live import parser, diagnose_episode
from scripts.verify_drain_gae import DrainTimelineBackend
from tests.test_game_worker_death_drain import Harness


class StationaryProbeTests(unittest.TestCase):
    def fake_backend(self):
        backend = StationaryDiagnosticBackend.__new__(StationaryDiagnosticBackend)
        backend._diagnostic_begin_pending = False
        backend.started, backend.active, backend.episode, backend.need_reset = True, False, 0, True
        backend.run_id, backend.stage = 'mechanical-fixture', 'D_pvp'
        backend.opponent_styles = ('passive',)
        backend.max_round_seconds, backend.max_tail_s = 180., 20.
        backend.rng = np.random.default_rng(11)
        trace = []
        row = dict(sequence=1, read_ended=10., slots=[dict(hp=100, position_x=float(i), position_z=0.) for i in (0, 1)])
        backend.local = SimpleNamespace(row=row, resume=lambda: trace.append(('resume',)))
        backend.partner = SimpleNamespace(round=0)
        backend.observer = SimpleNamespace(reset=lambda reason: trace.append(('history_reset', reason)))
        backend.ledger = SimpleNamespace(begin_episode=lambda frame, **kw: trace.append(('ledger_begin', frame)))
        backend.roll_primitive = SimpleNamespace(clear=lambda reason: trace.append(('primitive_clear', reason)))
        backend._stop_pump = lambda: None
        backend._observe_coverage = lambda row: trace.append(('coverage', row['sequence']))
        backend._combat_frame = lambda row: deepcopy(row)
        backend._frame = lambda row: SimpleNamespace(sampled_at=row['read_ended'], sample_id=str(row['sequence']))
        backend.emit = lambda event, **kwargs: trace.append((event, kwargs))
        def reset():
            backend._prepare(position=False)
            backend.need_reset = False
            trace.append(('reset_complete',))
        backend._reset = reset
        def tick():
            backend.local.row = dict(row, sequence=2, read_ended=10.05)
            return backend.local.row
        backend._tick = tick
        def command(mode, args, **kwargs):
            trace.append(('command', mode, deepcopy(args), kwargs))
            backend.partner.round += 1
            return 5
        backend.partner.command = command
        backend.partner.reached = lambda seq, phases: seq == 5 and phases == {'opponent'}
        backend._wait = lambda condition, timeout: self.assertTrue(condition())
        return backend, trace

    def test_existing_parent_begin_preserves_round_receipt_reset_and_fresh_baseline(self):
        backend, trace = self.fake_backend()
        def prepare(instance, *, position=True):
            trace.append(('prepare', position))
        with patch.object(FullPVPBackend, '_prepare', autospec=True, side_effect=prepare):
            frame = backend.begin_next_episode(7, seed=42)
        commands = [entry for entry in trace if entry[0] == 'command']
        self.assertEqual([x for x in trace if x[0] == 'prepare'], [('prepare', False), ('prepare', True)])
        self.assertEqual(len(commands), 1)
        _, mode, args, kwargs = commands[0]
        self.assertEqual((mode, args['style'], kwargs), ('opponent', 'passive', {'next_round': True}))
        self.assertIs(args['require_terminal_receipt'], True)
        self.assertEqual(args['duration_s'], 205.)
        self.assertEqual(args['tail_s'], 1.5)
        self.assertEqual(args['trial_id'], 'mechanical-fixture:D_pvp:1')
        self.assertGreater(frame.sampled_at, 10.)
        self.assertLess(trace.index(('reset_complete',)), next(i for i, x in enumerate(trace) if x[0] == 'ledger_begin'))
        self.assertFalse(backend._diagnostic_begin_pending)
        self.assertTrue(backend.active)

    def test_existing_passive_worker_observes_target_death_and_requires_receipt(self):
        h = Harness(style='passive', duration_s=205, tail_s=1.5, require_terminal_receipt=True)
        self.assertTrue(h.started)
        for _ in range(12):
            h.tick()
        self.assertEqual(h.core._script.attempts, 0)
        self.assertFalse(any(call[0] == 'submit' for call in h.runtime.calls))
        h.tick(lambda row: row['slots'][0].update(hp=14))
        h.death(actor=0)
        self.assertEqual(h.core.terminal['dead_slots'], [0])  # The stationary peer is its own slot 0.
        self.assertEqual(h.core.terminal['self_damage'], 14)
        self.assertEqual(h.core.phase, 'death_draining')
        self.assertIsNone(h.core.final_receipt_id)
        h.tick()
        state = h.core.status([])
        self.assertTrue(state['death_complete'] and state['inputs_disabled'] and state['maintenance_disabled'])
        self.assertEqual(state['runtime']['held'], [])
        self.assertEqual(state['runtime']['pending'], {})
        self.assertTrue(h.core.handle_command(h.command(3, 'close_round', round_id=1, receipt_id='real-ledger-fixture')))
        self.assertEqual(h.core.phase, 'terminal')
        self.assertEqual(h.core.final_receipt_id, 'real-ledger-fixture')
        self.assertFalse(any(call[0] == 'submit' for call in h.runtime.calls))

    def test_stationary_opt_in_does_not_change_normal_styles_or_default_cli(self):
        self.assertEqual(STYLES, frozenset(('pressure', 'spacing_punish', 'delay_mix')))
        parsed = parser().parse_args(['--output', 'unused'])
        self.assertEqual(parsed.opponent, 'pressure')
        self.assertEqual(parser().parse_args(['--output', 'unused', '--opponent', 'stationary']).opponent, 'stationary')
        with patch.object(FullPVPBackend, '__init__', return_value=None) as initialize:
            backend = StationaryDiagnosticBackend(Path('root'), Path('out'), 'fixture', capture=False)
        self.assertEqual(initialize.call_args.kwargs['opponent_styles'], ('pressure',))
        self.assertEqual(backend.opponent_styles, ('passive',))
        self.assertFalse(backend._diagnostic_begin_pending)
        with patch.object(FullPVPBackend, 'public_configuration', return_value={'scenario': {}}):
            config = backend.public_configuration()
        self.assertFalse(config['mechanical_diagnostic']['reinforcement_learning'])
        self.assertEqual(config['mechanical_diagnostic']['version'], VERSION)
        self.assertEqual(config['scenario']['precombat_target_distance_m'], 1.)

    def test_failed_begin_does_not_leave_preparation_override_active(self):
        backend, _ = self.fake_backend()
        backend.active = True
        with self.assertRaisesRegex(RuntimeError, 'begin outside'):
            backend.begin_next_episode(7)
        self.assertFalse(backend._diagnostic_begin_pending)
        backend.need_reset = False
        with patch.object(FullPVPBackend, '_prepare') as prepare:
            backend._prepare(position=False)
        prepare.assert_called_once_with(position=False)

    def test_follow_uses_observed_distance_and_records_real_direction_then_releases(self):
        mask = np.zeros(16, dtype=bool)
        mask[:9] = True
        mask[[9, 12, 14]] = True
        slots = [dict(valid=True, local_id=1, lock_target_observed=True, locked=True,
                      lock_target_handle=2, sample_ended=9.99, hp=100, position_x=0., position_z=0.),
                 dict(valid=True, local_id=2, sample_ended=9.99, hp=100, position_x=1.4, position_z=0.)]
        action, audit = stationary_target_action([0, 0, 2], mask, slots, 10.)
        self.assertEqual(action, [1, 0, 0])
        self.assertEqual(audit['distance_m'], 1.4)
        self.assertFalse(audit['is_reinforcement_learning'])
        slots[1]['position_x'] = .99
        action, audit = stationary_target_action([0, 0, 2], mask, slots, 10.)
        self.assertEqual(action, [0, 0, 2])
        slots[0]['lock_target_handle'] = 999
        self.assertEqual(stationary_target_action([0, 0, 2], mask, slots, 10.)[0], [0, 0, 0])
        slots[0]['lock_target_handle'] = 2
        slots[0]['sample_ended'] = 9.8
        self.assertEqual(stationary_target_action([0, 0, 2], mask, slots, 10.)[0], [0, 0, 0])
        mask[:] = False
        mask[[0, 9, 12]] = True
        self.assertEqual(stationary_target_action([0, 0, 0], mask, slots, 10.)[0], [0, 0, 0])

    def test_follow_direction_and_deferred_light_are_the_actual_continuous_ledger_actions(self):
        with tempfile.TemporaryDirectory() as output:
            backend = DrainTimelineBackend(Path(output))
            class Local:
                @property
                def row(self):
                    return {'slots': [dict(valid=True, local_id=1, lock_target_observed=True, locked=True,
                        lock_target_handle=2, sample_ended=backend.now, hp=100, position_x=0., position_z=0.),
                        dict(valid=True, local_id=2, sample_ended=backend.now, hp=100,
                             position_x=1.4 if backend.index == 0 else .99, position_z=0.)]}
            backend.local = Local()
            original_masks = backend.action_masks
            def masks():
                mask = original_masks()
                if not backend.ledger.draining:
                    mask[1] = True
                return mask
            backend.action_masks = masks
            env = DeferredBoundaryVecEnv(backend, clock=lambda: backend.now, max_step_gap_s=.075)
            env.reset()
            logged = []
            result = diagnose_episode(env, backend, policy_version=7, kind='light_trade',
                initial_none_seconds=0., light_period=.9, predict_value=lambda observation: .125,
                log_action=logged.append, stop_requested=lambda: False, stationary_follow=True)
            self.assertEqual([r['sampled_action'] for r in logged[:2]], [[1, 0, 0], [0, 0, 2]])
            self.assertEqual(logged[0]['light_due_after_s'], 0.)
            self.assertTrue(all(r['sampled_action'] == [0, 0, 0] for r in logged[2:]))
            self.assertEqual([list(r.sampled_action) for r in backend.samples], [r['sampled_action'] for r in logged])
            self.assertTrue(all(r.log_probability == 0. for r in backend.samples))
            self.assertTrue(all(sum(r.actual_mask) == 3 for r in backend.samples[2:]))
            self.assertTrue(result['boundary_complete'])
            self.assertEqual(result['PPO_optimizer_samples'], 0)
            env.close()


if __name__ == '__main__':
    unittest.main()
