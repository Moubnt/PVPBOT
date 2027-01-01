"""Small real cyclic-GC checks, in this isolated test process only."""
import gc
import json
import threading
import unittest
from unittest.mock import patch

from pvpbot2.gc_boundary import GCBoundary


class GCBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.original_enabled = gc.isenabled()
        self.original_callbacks = gc.callbacks[:]

    def tearDown(self):
        gc.callbacks[:] = self.original_callbacks
        gc.enable() if self.original_enabled else gc.disable()

    def test_constructor_has_no_gc_side_effect_and_context_restores_enabled(self):
        gc.enable()
        before = gc.callbacks[:]
        guard = GCBoundary()
        self.assertTrue(gc.isenabled())
        self.assertEqual(gc.callbacks, before)
        with guard:
            self.assertFalse(gc.isenabled())
            self.assertIn(guard._callback, gc.callbacks)
        self.assertTrue(gc.isenabled())
        self.assertEqual(gc.callbacks, before)
        self.assertFalse(guard.snapshot()['active'])

    def test_original_disabled_state_is_preserved_even_after_exception(self):
        gc.disable()
        with self.assertRaisesRegex(RuntimeError, 'fixture exception'):
            with GCBoundary() as guard:
                gc.enable()  # A third-party change does not rewrite entry state.
                raise RuntimeError('fixture exception')
        self.assertFalse(gc.isenabled())
        self.assertNotIn(guard._callback, gc.callbacks)

    def test_foreign_callbacks_before_and_during_scope_are_preserved(self):
        early = lambda phase, info: None
        late = lambda phase, info: None
        gc.callbacks.append(early)
        before = gc.callbacks[:]
        with GCBoundary():
            gc.callbacks.append(late)
        self.assertEqual(gc.callbacks, [*before, late])

    def test_false_paused_attestation_never_calls_collect(self):
        with GCBoundary() as guard, patch.object(gc, 'collect') as collect:
            for value in (False, None, 1, 'yes'):
                with self.subTest(value=value), self.assertRaises(RuntimeError):
                    guard.closed_collect('not_closed', inputs_paused=value)
            collect.assert_not_called()

    def test_real_cycle_collected_only_at_explicit_boundary_with_timing(self):
        with GCBoundary() as guard:
            cycle = []
            cycle.append(cycle)
            del cycle
            result = guard.closed_collect('after_paired_stop', inputs_paused=True)
            self.assertGreaterEqual(result['collect_returned_unreachable'], 1)
            self.assertFalse(gc.isenabled())
            report = guard.snapshot()
            self.assertEqual([e['phase'] for e in report['events']], ['start', 'stop'])
            self.assertEqual(report['events'][-1]['generation'], 2)
            self.assertGreaterEqual(report['events'][-1]['collected'], 1)
            self.assertGreaterEqual(report['events'][-1]['callback_observed_duration_s'], 0)
            self.assertEqual(report['manual_collection_count'], 1)
            self.assertEqual(report['inflight_started_at_by_generation'], [None, None, None])
            json.dumps(report, allow_nan=False)

    def test_bounded_events_and_flush_preserve_cumulative_counts(self):
        with GCBoundary(max_events=2) as guard:
            for n in range(3):
                guard.closed_collect('fixture_'+str(n), inputs_paused=True)
            report = guard.flush_diagnostics()
            self.assertEqual(len(report['events']), 2)
            self.assertEqual(report['events_dropped'], 4)
            self.assertEqual(report['event_count'], 6)
            self.assertEqual(len(report['manual_collections']), 2)
            later = guard.snapshot()
            self.assertEqual(later['events'], [])
            self.assertEqual(later['manual_collections'], [])
            self.assertEqual(later['event_count'], 6)
            self.assertEqual(later['manual_collection_count'], 3)
            json.dumps(report, allow_nan=False)

    def test_observation_only_option_does_not_disable_automatic_gc(self):
        gc.enable()
        with GCBoundary(disable_automatic=False) as guard:
            self.assertTrue(gc.isenabled())
            guard.closed_collect('closed_diagnostic_control', inputs_paused=True)
        self.assertTrue(gc.isenabled())

    def test_background_thread_cannot_enter_or_collect(self):
        errors = []
        with GCBoundary() as guard:
            def run():
                for fn in (GCBoundary().__enter__, lambda: guard.closed_collect('wrong_owner', inputs_paused=True)):
                    try:
                        fn()
                    except RuntimeError as error:
                        errors.append(str(error))
            thread = threading.Thread(target=run)
            thread.start()
            thread.join(timeout=1)
            self.assertFalse(thread.is_alive())
            self.assertEqual(len(errors), 2)
            self.assertEqual(guard.snapshot()['manual_collection_count'], 0)


if __name__ == '__main__':
    unittest.main()
