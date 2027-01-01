"""Actual table review boundaries: direct melee versus unresolved hazards."""
from pathlib import Path
import json
import tempfile
import unittest
from pvpbot2.full_pvp_env import (CLOCK_SCOPE_IDS, F02_39_LIFECYCLE_CLOCK_SCOPE_IDS,
                                F02_OPTIONAL_IFRAME_BACKSTEP_CLOCK_SCOPE_IDS, FullPVPBackend, LIGHT_IDS,
                                LEFT_THRUST_JUMP_ATTACK_IDS, LEFT_THRUST_JUMP_LIFECYCLE_INTERNAL_IDS,
                                LEFT_THRUST_JUMP_LIFECYCLE_PUBLIC_IDS, LEFT_THRUST_JUMP_FORWARD_LIFECYCLE_INTERNAL_IDS,
                                LEFT_THRUST_JUMP_FORWARD_LIFECYCLE_PUBLIC_IDS, RANDOM_MOBILE_LONG_JUMP_LIFECYCLE_INTERNAL_ENTRY_IDS,
                                RANDOM_MOBILE_LONG_JUMP_LIFECYCLE_PUBLIC_IDS, RANDOM_MOBILE_LONG_JUMP_NONATTACK_TERMINAL_IDS,
                                MIXED_HANDS_MOVEMENT_IDS, MIXED_MELEE_IDS,
                                MIXED_TRANSITION_IDS, PUBLIC_HIATUS_SCOPE_IDS, SCOPE_EVIDENCE)

ROOT = Path(__file__).resolve().parents[1]
MOBILE_MAINHAND_CALIBRATION_IDS = frozenset((
    26030010, 26030200, 26030210, 26030300, 26030310, 26030400,
))

class MixedScopeTests(unittest.TestCase):
    def test_static_certificate_covers_exact_runtime_additions(self):
        certificate = json.loads((ROOT/SCOPE_EVIDENCE).read_text(encoding='utf-8'))
        self.assertEqual(set(certificate['mixed_direct_melee_ids']), LIGHT_IDS | MIXED_MELEE_IDS)
        self.assertEqual(set(certificate['mixed_transition_ids']), MIXED_TRANSITION_IDS)
        self.assertEqual(
            certificate['mobile_mainhand_calibration_amendment']['added_direct_melee_ids'],
            sorted(MOBILE_MAINHAND_CALIBRATION_IDS))
        self.assertTrue(MOBILE_MAINHAND_CALIBRATION_IDS <= MIXED_MELEE_IDS)
        left_thrust_jump = certificate['left_thrust_jump_lifecycle_amendment']
        self.assertEqual(left_thrust_jump['added_direct_melee_ids'], sorted(LEFT_THRUST_JUMP_ATTACK_IDS))
        self.assertEqual(left_thrust_jump['added_jump_lifecycle_public_ids'], sorted(LEFT_THRUST_JUMP_LIFECYCLE_PUBLIC_IDS))
        self.assertEqual(left_thrust_jump['added_jump_lifecycle_internal_endpoint_ids'], sorted(LEFT_THRUST_JUMP_LIFECYCLE_INTERNAL_IDS))
        self.assertFalse(LEFT_THRUST_JUMP_LIFECYCLE_PUBLIC_IDS <= PUBLIC_HIATUS_SCOPE_IDS)
        forward_jump = certificate['left_thrust_jump_forward_lifecycle_amendment']
        self.assertEqual(forward_jump['added_direct_melee_ids'], [])
        self.assertEqual(forward_jump['added_jump_lifecycle_public_ids'],
                         sorted(LEFT_THRUST_JUMP_FORWARD_LIFECYCLE_PUBLIC_IDS))
        self.assertEqual(forward_jump['added_jump_lifecycle_internal_endpoint_ids'],
                         sorted(LEFT_THRUST_JUMP_FORWARD_LIFECYCLE_INTERNAL_IDS))
        self.assertEqual(forward_jump['ordinary_public_hiatus_added'], [])
        random_mobile_jump = certificate['random_mobile_long_jump_lifecycle_amendment']
        self.assertEqual(random_mobile_jump['added_direct_melee_ids'], [])
        self.assertEqual(random_mobile_jump['added_jump_lifecycle_public_ids'],
                         sorted(RANDOM_MOBILE_LONG_JUMP_LIFECYCLE_PUBLIC_IDS))
        self.assertEqual(random_mobile_jump['added_jump_lifecycle_internal_entry_ids'],
                         sorted(RANDOM_MOBILE_LONG_JUMP_LIFECYCLE_INTERNAL_ENTRY_IDS))
        self.assertEqual(random_mobile_jump['added_jump_lifecycle_internal_terminal_ids'], [])
        self.assertEqual(random_mobile_jump['added_nonattack_terminal_ids'],
                         sorted(RANDOM_MOBILE_LONG_JUMP_NONATTACK_TERMINAL_IDS))
        self.assertEqual(random_mobile_jump['preexisting_direct_attack_public_channel_ids'], [27033040])
        self.assertEqual(random_mobile_jump['ordinary_public_hiatus_added'], [])
        self.assertFalse({26030500, 26030505, 26030510, 26030515} & MIXED_MELEE_IDS)
        backstep = certificate['f02_optional_iframe_backstep_clock_scope_amendment']
        self.assertEqual(backstep['added_clock_scope_ids'], [2027010])
        self.assertEqual(F02_OPTIONAL_IFRAME_BACKSTEP_CLOCK_SCOPE_IDS, {2027010})
        self.assertTrue(F02_OPTIONAL_IFRAME_BACKSTEP_CLOCK_SCOPE_IDS <= CLOCK_SCOPE_IDS)
        self.assertFalse(F02_OPTIONAL_IFRAME_BACKSTEP_CLOCK_SCOPE_IDS & MIXED_HANDS_MOVEMENT_IDS)
        self.assertFalse(F02_OPTIONAL_IFRAME_BACKSTEP_CLOCK_SCOPE_IDS & PUBLIC_HIATUS_SCOPE_IDS)
        f02_39 = certificate['f02_39_lifecycle_family_clock_scope_amendment']
        self.assertEqual(f02_39['added_clock_scope_ids'], sorted(F02_39_LIFECYCLE_CLOCK_SCOPE_IDS))
        self.assertEqual(len(F02_39_LIFECYCLE_CLOCK_SCOPE_IDS), 20)
        self.assertTrue(F02_39_LIFECYCLE_CLOCK_SCOPE_IDS <= CLOCK_SCOPE_IDS)
        self.assertFalse(F02_39_LIFECYCLE_CLOCK_SCOPE_IDS & MIXED_HANDS_MOVEMENT_IDS)
        self.assertFalse(F02_39_LIFECYCLE_CLOCK_SCOPE_IDS & MIXED_TRANSITION_IDS)
        self.assertFalse(F02_39_LIFECYCLE_CLOCK_SCOPE_IDS & PUBLIC_HIATUS_SCOPE_IDS)
        with tempfile.TemporaryDirectory() as output:
            backend = FullPVPBackend(ROOT, output, 'offline', capture=False)
            for identity in (MIXED_MELEE_IDS | MIXED_TRANSITION_IDS
                             | F02_OPTIONAL_IFRAME_BACKSTEP_CLOCK_SCOPE_IDS | F02_39_LIFECYCLE_CLOCK_SCOPE_IDS):
                self.assertIsNone(backend._scope_reason(identity), str(identity))
            for identity in (147032500,884040000,146032500,27033041,99999999):
                self.assertIsNotNone(backend._scope_reason(identity), str(identity))

if __name__ == '__main__':
    unittest.main()
