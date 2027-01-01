"""Host sample #8154, phase and receipt clocks straddling a Flame Spear spawn."""
import unittest

from pvpbot2.roll_timing_gate import REMOTE_IFRAME_OVERLAP_VERSION, RemoteBulletGate


FLAME = 884040001
NOW = 1029595.4045027
STAMP = 1029595.4045019
PHASE = 0.3666660189628601
START = 11 / 30
END = 12 / 30


class Table:
    def describe(self, animation, _phase):
        assert animation == FLAME
        return dict(animation_known=True, attacks_known=True,
                    bullet_spawn_windows=[dict(kind='Bullet', start_seconds=START, end_seconds=END)])


class TestRemoteProjectileSampleBoundary(unittest.TestCase):
    def setUp(self):
        self.gate = RemoteBulletGate(dict(
            remote_bullet_timing_version=REMOTE_IFRAME_OVERLAP_VERSION,
            remote_bullet_coverages=[dict(animation_id=FLAME, post_spawn_coverage_s=.30)]))

    def observe(self, phase=PHASE, stamp=STAMP, now=NOW, enemy=FLAME, onset=.12):
        slot = dict(valid=True, animation_clock_observed=True, animation_internal_id=enemy,
                    animation_elapsed_seconds=phase, animation_duration_seconds=2.5,
                    animation_speed=1., sample_ended=stamp)
        row = dict(external_gap=False, slots=[{}, slot])
        timing = dict(source_at=now, predicted_mandatory_iframe_guarantee_bounds=[
            dict(guaranteed_start_at=now+onset, guaranteed_end_at=now+.04+13/30)])
        return self.gate.observe(Table(), row, now, timing_proof=timing)

    def test_8154_prediction_is_transient_when_interrupted(self):
        self.assertLess(PHASE, START)
        self.assertLess(STAMP + (START-PHASE), NOW)
        boundary = self.observe()
        self.assertTrue(boundary['allowed'])
        self.assertEqual(boundary['new_observed_spawn_events'], [])
        window, = boundary['target_windows']
        self.assertEqual(window['origin'], 'current_animation_future_spawn')
        self.assertEqual(window['start_at'], STAMP + (START-PHASE))
        self.assertEqual(window['end_at'], window['start_at'] + .30)
        interrupted = self.observe(.01, NOW+.033, NOW+.033, enemy=5204)
        self.assertFalse(interrupted['allowed'])
        self.assertEqual(interrupted['target_windows'], [])
        self.assertEqual(interrupted['new_observed_spawn_events'], [])

    def test_8155_observation_retained_once_without_timer_extension(self):
        self.assertEqual(self.observe()['new_observed_spawn_events'], [])
        observed = self.observe(.39999920129776, 1029595.4375888, 1029595.4375905)
        event, = observed['new_observed_spawn_events']
        self.assertEqual(event['origin'], 'observed_spawn_interval')
        self.assertEqual(len(observed['target_windows']), 1)
        repeated = self.observe(.3999999, NOW+.04, NOW+.04)
        self.assertEqual(repeated['new_observed_spawn_events'], [])
        self.assertEqual(len(repeated['target_windows']), 1)
        later = self.observe(.05, NOW+.10, NOW+.10, enemy=5204)
        self.assertTrue(later['allowed'])
        self.assertEqual(later['target_windows'][0]['end_at'], event['end_at'])
        expired = self.observe(.25, event['end_at'], event['end_at'], enemy=5204)
        self.assertEqual(expired['target_windows'], [])

    def test_normal_forecast_and_skipped_spawn_window_crossing(self):
        before = self.observe(10/30, NOW-.033, NOW-.033)
        self.assertTrue(before['allowed'])
        self.assertEqual(before['new_observed_spawn_events'], [])
        self.assertGreater(before['target_windows'][0]['start_at'], NOW-.033)
        later = self.observe(.401, NOW+.036, NOW+.036)
        event, = later['new_observed_spawn_events']
        self.assertEqual(event['origin'], 'observed_phase_crossing')
        self.assertTrue(later['allowed'])

    def test_overlap_clock_quality_and_uncrossed_past_still_required(self):
        late = self.observe(onset=.34)
        self.assertFalse(late['allowed'])
        self.assertEqual(late['new_observed_spawn_events'], [])
        self.assertFalse(self.observe(stamp=NOW-.08)['allowed'])
        self.gate.reset()
        self.assertEqual(self.observe(.5)['target_windows'], [])


if __name__ == '__main__':
    unittest.main()
