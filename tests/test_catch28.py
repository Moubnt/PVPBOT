"""Representative lab inputs, no model or live dependencies."""
from dataclasses import replace
from unittest import TestCase

from pvpbot2.catch28 import advise
from pvpbot2.space_table import IDLE, RUN, LIGHT, RUN_H, ROLL_L, Scene


class TestCatch28(TestCase):
    stand = Scene(3.7873, IDLE, 27110, 29.503, 2.5, enemy_cos=.98,
                  enemy_speed=.166, enemy_side=.033)
    sprint = Scene(2.8343, RUN, 27111, 13.637, .5, our_cos=.997, enemy_cos=.993,
                   our_speed=.176, enemy_speed=-.101, enemy_side=.044, our_side=.014)
    close = Scene(.85, RUN, 27111, 5., 0., our_speed=.015, enemy_speed=-.015,
                  our_side=.013, enemy_side=.001)

    @staticmethod
    def check(s, stamina=135, held=None, height=0., **changes):
        if held is None:
            held = ('w', 'space') if s.us == RUN else ()
        return advise((replace(s, **changes), height, frozenset(held)), stamina / 135.)

    def test_observed_forward_roll_standing_r1(self):
        self.assertEqual(self.check(self.stand, 24), (1., 0.))
        self.assertEqual(self.check(self.stand, enemy_f=.5, distance=4.3786), (1., 0.))
        for diff in (dict(us=RUN), dict(us=LIGHT), dict(us=RUN_H), dict(held=('space',)),
                     dict(distance=4.38), dict(enemy_f=2.99), dict(enemy_speed=-.1),
                     dict(our_speed=.1), dict(stamina=23)):
            self.assertEqual(self.check(self.stand, **diff), (0., 0.))

    def test_rear_roll_needs_running_r2(self):
        for s in (self.sprint, self.close):
            self.assertEqual(self.check(s, 35), (0., 1.))
            for diff in (dict(us=IDLE), dict(held=('w',)), dict(held=('space', 'w', 'a')),
                         dict(enemy_f=1.), dict(distance=1.75), dict(distance=3.08),
                         dict(our_speed=-.15), dict(enemy_speed=.1), dict(stamina=34)):
                self.assertEqual(self.check(s, **diff), (0., 0.))
        self.assertEqual(self.check(self.sprint, our_speed=.03), (0., 0.))

    def test_u2_first_sample_only(self):
        for d, v, expected in ((4.3901, .070, 1.), (4.4658, .070, 0.), (4.39, .064, 0.)):
            self.assertEqual(self.check(self.stand, enemy_f=.5, distance=d,
                                        enemy_speed=v), (expected, 0.))
        self.assertEqual(self.check(self.stand, enemy_speed=.070), (0., 0.))

    def test_abstain_when_unsupported(self):
        self.assertEqual(advise(None, .9), (0., 0.))
        self.assertEqual(advise((self.close, 0., {'w', 'space'}), None), (0., 0.))
        for s in (self.sprint, self.close, self.stand):
            for diff in (dict(our_cos=.9), dict(enemy_cos=.65), dict(enemy_side=.08),
                         dict(our_side=.1), dict(height=.11), dict(enemy_f=-.1),
                         dict(height=float('nan')), dict(enemy_speed=float('nan')),
                         dict(stamina=float('nan')), dict(our_f=float('inf')),
                         dict(stamina=140), dict(committed=True)):
                self.assertEqual(self.check(s, **diff), (0., 0.))
            for move in (27112, 27113, 5204, IDLE, LIGHT, ROLL_L):
                self.assertEqual(self.check(s, enemy=move, buffered_roll_f=.5), (0., 0.))

