"""No device access: decision clocks must describe the actual sampling freedom."""
from types import SimpleNamespace

import numpy as np
import pytest

from pvpbot2.defense_cadence import DefenseCadence
from pvpbot2.full_pvp_env import FullPVPBackend


@pytest.mark.parametrize('allowed,matching,enabled,control,expected', [
    (True, True, True, True, True),
    (False, True, True, True, False),
    (True, False, True, True, False),
    (True, True, False, True, False),
    (True, True, True, False, False),
])
def test_roll_window_opens_heading_without_changing_tactics_or_sprint(allowed, matching, enabled, control, expected):
    b = object.__new__(FullPVPBackend)
    b.episode_id = 'test'
    b.direction_on_roll_window = enabled
    b.cadence = DefenseCadence(.15, 1.4, sprint_mode='hold_dwell')
    b.far_forward_gate = SimpleNamespace(active=False)
    b._roll_timing_proof = dict(sample_id='test:2' if matching else 'test:1', allowed=allowed)
    b._remote_bullet_proof = None
    state = dict(enabled=True, held=['w', 'space'], pending={})
    b.cadence.observe_input(10., state, control_available=True, confirmed_at=10.001)
    b.cadence.consume((1, 0, 0), 10.)
    now = 10.033333
    b.cadence.observe_input(now, state, control_available=True, confirmed_at=now+.001)
    b._observe_direction_cadence_override(dict(sequence=2, read_ended=now), control_available=control)
    original = np.ones(27, dtype=bool)
    original[13] = False  # E.g. a pending request independently prevents Roll.
    mask = b.cadence.mask(original, now)
    assert (np.count_nonzero(mask[:9]) > 1) == expected
    assert b.cadence.features(now, control_available=control)[2] == float(expected)
    assert np.array_equal(mask[12:], original[12:])
    assert mask[9:12].tolist() == [True, False, False]
    b.cadence.consume((3 if expected else 1, 0, 0), now)
    # The next source must not inherit a previous threat's override.
    b._observe_direction_cadence_override(dict(sequence=3, read_ended=now+.033333), control_available=True)
    assert not b.cadence.available(0, now+.033333)


def test_remote_exception_and_far_direction_rule_remain_current_source_only():
    b = object.__new__(FullPVPBackend)
    b.episode_id = 'test'
    b.direction_on_roll_window = True
    b.cadence = DefenseCadence(.15, 1.4)
    b.cadence.consume((1, 0, 0), 10.)
    b.far_forward_gate = SimpleNamespace(active=False)
    b._roll_timing_proof = None
    b._remote_bullet_proof = dict(sample_id='test:2', allowed=True)
    b._observe_direction_cadence_override(dict(sequence=2, read_ended=10.03), control_available=True)
    assert b.cadence.available(0, 10.03)
    b.direction_on_roll_window = False
    b.far_forward_gate.active = True
    b._observe_direction_cadence_override(dict(sequence=3, read_ended=10.06), control_available=True)
    assert b.cadence.available(0, 10.06)
