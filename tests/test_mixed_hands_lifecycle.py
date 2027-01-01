"""Finite new-equipment opening checks; no controllers or game IO."""
from copy import deepcopy
import pytest
from pvpbot2.boundary_ppo import ExternalInterruption
from pvpbot2.full_pvp_env import FullPVPBackend, FINAL_QUIET_POSE_IDS
from tests.test_full_pvp_env import rows


def opening(enemy=2000000):
    row=deepcopy(rows(enemy_death=None)[1])
    row['input']=dict(enabled=False,held=[],pending={},fault_reason=None)
    row['slots'][1].update(animation_a=enemy,animation_b=enemy,animation_internal_id=enemy)
    return row


def test_armed_mixed_real_idle_and_existing_idle():
    env=object.__new__(FullPVPBackend)
    for enemy in (2000000,10000000):
        row=opening(enemy)
        assert env._assert_armed_row(row,now=row['read_ended']+.002)
    assert 2000000 in FINAL_QUIET_POSE_IDS


@pytest.mark.parametrize('identity',[3000000,2020110,2022100,26030000,27035000])
def test_armed_nonstanding_still_rejected(identity):
    env=object.__new__(FullPVPBackend);row=opening(identity)
    with pytest.raises(ExternalInterruption,match='known_idle'):
        env._assert_armed_row(row,now=row['read_ended']+.002)


def test_new_idle_missing_clock_is_only_pending_never_ready():
    env=object.__new__(FullPVPBackend);row=opening()
    row['slots'][1].update(animation_clock_observed=False,animation_internal_id=None)
    with pytest.raises(ExternalInterruption):env._assert_armed_row(row,now=row['read_ended']+.002)
    assert not env._assert_armed_row(row,now=row['read_ended']+.002,allow_unknown_clock=True)
