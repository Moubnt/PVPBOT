"""Pure geometry checks for Escape28. No policy, controller or training imports."""
import math
import unittest

from pvpbot2.escape28 import Escape28
from pvpbot2.space_table import IDLE, LIGHT, ROLL_L, RUN_H, RUN, Scene


def shot(d=2.637, us=IDLE, them=IDLE, our=0., their=0., *, keys=(), height=0., **extra):
    fields = dict(distance=d, us=us, enemy=them, our_f=our, enemy_f=their,
                  our_cos=1., enemy_cos=1., our_speed=0., enemy_speed=0.,
                  our_side=0., enemy_side=0.)
    fields.update(extra)
    return Scene(**fields), height, frozenset(keys)


class EscapeTest(unittest.TestCase):
    def test_c_delayed_reaction(self):
        for d, escaped in ((1.964, False), (2.637, True), (3.369, True), (3.986, True)):
            with self.subTest(d=d):
                e = Escape28.estimate(shot(d))
                self.assertLess(e.fast_margin, 0.)
                self.assertEqual(e.react150_margin < 0., escaped)
                self.assertEqual(e.advice, (0., float(escaped)))

    def test_no_neutral_warning_when_closing_or_already_inputting_movement(self):
        for state in (shot(3., enemy_speed=.03), shot(3., our_speed=.05),
                      shot(3., keys=('w', 'space')), shot(3., enemy_side=.059)):
            self.assertEqual(Escape28.features(state), (0., 0.))

    def test_recovery_cancels_are_distinct(self):
        for attack, f, wait, move in ((LIGHT, 20., 2., 5.), (ROLL_L, 15., 4., 6.),
                                       (RUN_H, 26., 7., 12.)):
            e = Escape28.estimate(shot(2.9, 5000, attack, 6., f))
            self.assertEqual((e.onset, e.earliest, e.move), (2., wait, move))
            self.assertIsNone(e.react150_margin)
            self.assertLess(e.fast_margin, e.move_margin)
            self.assertLess(e.move_margin, e.hold_margin)
            if attack == RUN_H:
                self.assertEqual(e.advice, (0., 0.))

    def test_u1_window_depends_on_phase_and_reaction(self):
        for d, us, ours, enemy, warning in ((1.804, 5002, 6., 21.5, 1.),
                                           (1.960, 5002, 6.5, 22.5, 1.),
                                           (1.497, 5000, 6.5, 21.5, 0.),
                                           (1.365, 5000, 6., 21., 0.),
                                           (1.804, 5002, 6., 20., 0.)):
            e = Escape28.estimate(shot(d, us, LIGHT, ours, enemy))
            self.assertEqual(e.advice, (0., warning))
            self.assertGreater(e.hold_margin, 0.)

    def test_actual_retreat_not_only_eligible(self):
        retreat = Escape28.estimate(shot(3., them=RUN, their=8., enemy_cos=-1., enemy_speed=-.18))
        available = Escape28.estimate(shot(3., them=RUN, their=8.))
        self.assertEqual(retreat.advice, (1., 0.))
        self.assertTrue(retreat.observed)
        self.assertFalse(available.observed)
        self.assertEqual(available.advice, (0., 0.))
        self.assertLess(retreat.fast_margin, available.fast_margin)

    def test_still_locked_target_and_missing_evidence(self):
        e = Escape28.estimate(shot(2.9, them=5000, their=1.))
        self.assertEqual((e.move, e.earliest, e.advice), (10., 10., (0., 0.)))
        for state in (None, shot(math.nan), shot(height=.081), shot(our_cos=.5),
                      shot(our_speed=math.inf), shot(committed=True), shot(us=RUN),
                      shot(us=5000, our=5.5), shot(us=5000, our=11.),
                      shot(them=LIGHT, their=16.5), shot(them=75899), shot(them=RUN, enemy_speed=.2)):
            self.assertIsNone(Escape28.estimate(state))
            self.assertEqual(Escape28.features(state), (0., 0.))

    def test_digest_and_contract(self):
        self.assertEqual(Escape28.feature_names, ('r1_escape_strong28', 'r1_escape_weak28'))
        self.assertEqual(Escape28().digest, Escape28().digest)
        self.assertEqual(len(Escape28().digest), 64)
