import unittest

from pvpbot2.roll_primitive import ACTUATOR_VERSION, FixedForwardRollPrimitive


class FixedForwardRollPrimitiveTests(unittest.TestCase):
    def test_ordinary_none_and_explicit_roll_direction_do_not_create_ownership(self):
        primitive = FixedForwardRollPrimitive()
        self.assertEqual(primitive.resolve(0, 0, now=1.).direction, 0)
        explicit = primitive.resolve(3, 1, now=1.05)
        self.assertEqual((explicit.direction, explicit.tactic), (3, 1))
        self.assertFalse(explicit.active)
        self.assertEqual(primitive.resolve(0, 0, now=1.1).direction, 0)

    def test_none_arbitration_exception_expires_on_next_control_frame(self):
        primitive = FixedForwardRollPrimitive()
        first = primitive.resolve(0, 1, now=1.)
        self.assertEqual(first.deadline, 1.1)
        self.assertEqual(primitive.resolve(0, 0, now=1.05).direction, 1)
        last = primitive.resolve(0, 0, now=1.12)
        self.assertEqual((last.direction, last.tactic), (0, 0))
        self.assertTrue(last.expired)
        self.assertFalse(last.active)

    def test_repeated_request_preserves_raw_tactic_without_extending_deadline(self):
        primitive = FixedForwardRollPrimitive()
        first = primitive.resolve(0, 1, now=1.)
        duplicate = primitive.resolve(0, 1, now=1.05)
        self.assertEqual(duplicate.deadline, first.deadline)
        self.assertEqual((duplicate.raw_direction, duplicate.raw_tactic), (0, 1))
        self.assertEqual(duplicate.tactic, 1)
        self.assertTrue(duplicate.duplicate_roll_request)
        self.assertEqual(primitive.resolve(0, 0, now=1.1).direction, 0)
        new = primitive.resolve(0, 1, now=1.15)
        self.assertTrue(new.fixed_roll_started)
        self.assertEqual(new.deadline, 1.25)

    def test_explicit_guarded_neutral_roll_keeps_S_for_the_entire_bounded_hold(self):
        primitive = FixedForwardRollPrimitive(hold_s=.100)
        started = primitive.resolve(0, 1, now=1., neutral_roll_direction=3)
        held = primitive.resolve(0, 0, now=1.05, neutral_roll_direction=1)
        self.assertEqual((started.direction, started.source), (3, 'guarded_neutral_roll_direction_started'))
        self.assertEqual((held.direction, held.source), (3, 'guarded_neutral_roll_direction_hold'))
        self.assertEqual(started.direction_mapping_version, 'guarded_neutral_roll_direction_v1')
        self.assertEqual(primitive.snapshot()['owned_direction'], 3)

    def test_guarded_SA_duplicate_does_not_replace_or_extend_initial_direction(self):
        primitive = FixedForwardRollPrimitive(hold_s=.100)
        first = primitive.resolve(0, 1, now=1., neutral_roll_direction=6)
        duplicate = primitive.resolve(0, 1, now=1.05, neutral_roll_direction=3)
        self.assertEqual((first.direction, duplicate.direction), (6, 6))
        self.assertTrue(duplicate.duplicate_roll_request)
        self.assertEqual(duplicate.deadline, first.deadline)
        self.assertEqual(duplicate.source, 'guarded_neutral_roll_duplicate_direction_hold')

    def test_guarded_roll_explicit_override_and_clear_release_owned_direction(self):
        primitive = FixedForwardRollPrimitive()
        primitive.resolve(0, 1, now=1., neutral_roll_direction=3)
        override = primitive.resolve(4, 0, now=1.02)
        self.assertEqual(override.direction, 4)
        self.assertTrue(override.cancelled_by_direction)
        self.assertIsNone(primitive.snapshot()['owned_direction'])
        primitive.resolve(0, 1, now=1.04, neutral_roll_direction=6)
        primitive.clear('stop')
        self.assertIsNone(primitive.snapshot()['owned_direction'])
        self.assertEqual(primitive.resolve(0, 0, now=1.05).direction, 0)

    def test_guarded_roll_expires_and_default_call_remains_forward_compatible(self):
        primitive = FixedForwardRollPrimitive()
        self.assertEqual(primitive.resolve(0, 1, now=1.).direction, 1)
        guarded = primitive.resolve(0, 1, now=1.2, neutral_roll_direction=3)
        self.assertEqual(guarded.direction, 3)
        expired = primitive.resolve(0, 0, now=1.31)
        self.assertTrue(expired.expired)
        self.assertEqual((expired.direction, expired.neutral_roll_direction), (0, None))

    def test_guarded_neutral_direction_must_be_a_real_non_none_slot(self):
        primitive = FixedForwardRollPrimitive()
        for invalid in (0, 9, -1, True, 's'):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    primitive.resolve(0, 1, now=1., neutral_roll_direction=invalid)

    def test_explicit_D_direction_immediately_cancels_ownership(self):
        primitive = FixedForwardRollPrimitive()
        primitive.resolve(0, 1, now=1.)
        override = primitive.resolve(3, 1, now=1.02)
        self.assertEqual(override.direction, 3)
        self.assertTrue(override.cancelled_by_direction)
        self.assertFalse(override.active)
        self.assertEqual(primitive.resolve(0, 0, now=1.03).direction, 0)

    def test_other_tactics_pass_through_and_clear_does_not_carry_into_next_trial(self):
        primitive = FixedForwardRollPrimitive()
        primitive.resolve(0, 1, now=1.)
        attack = primitive.resolve(0, 2, now=1.05)
        self.assertEqual((attack.raw_direction, attack.raw_tactic), (0, 2))
        self.assertEqual((attack.direction, attack.tactic), (1, 2))
        primitive.clear('pause_and_new_trial')
        self.assertIsNone(primitive.snapshot()['deadline'])
        self.assertEqual(primitive.resolve(0, 0, now=1.06).direction, 0)

    def test_invalid_or_old_clock_rejects_without_changing_active_deadline(self):
        primitive = FixedForwardRollPrimitive()
        primitive.resolve(0, 1, now=1.)
        for direction, tactic, now in [(0, 0, .9), (0, 0, float('nan')), (9, 0, 1.05), (0, 4, 1.05)]:
            with self.subTest(direction=direction, tactic=tactic, now=now):
                with self.assertRaises(ValueError):
                    primitive.resolve(direction, tactic, now=now)
                self.assertEqual(primitive.snapshot()['deadline'], 1.1)

    def test_configuration_discloses_changed_execution_contract(self):
        config = FixedForwardRollPrimitive().configuration()
        self.assertEqual(config['actuator_version'], ACTUATOR_VERSION)
        self.assertEqual(config['hold_s'], .100)
        self.assertTrue(config['source_evidence'])
        self.assertFalse(config['old_execution_conditions_equivalent'])


if __name__ == '__main__':
    unittest.main()
