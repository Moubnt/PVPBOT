"""Offline V2230 distance-gate regressions, no control, networking or model I/O."""
from dataclasses import replace
from math import hypot, inf
from struct import pack, unpack
from types import SimpleNamespace

import pytest

from pvpbot2.reach2230 import LIMITS, STRIKES, advice, blocked, margin, scene_from_observation
from pvpbot2.space_table import IDLE, LIGHT, ROLL_L, RUN, RUN_H, RUN_L, Scene, SpaceTable


def scene(d, us=IDLE, enemy=IDLE, f=0., g=0., **kwargs):
    return Scene(d, us, enemy, f, g, **kwargs)


@pytest.mark.parametrize('move,cap', [(LIGHT, 4.40), (ROLL_L, 4.05),
                                      (RUN_L, 6.1591), (RUN_H, 6.4452)])
@pytest.mark.parametrize('enemy', [0, IDLE, 5001, 5304, RUN, 27110, LIGHT, 884040000])
def test_exact_limits_for_every_target_state(move, cap, enemy):
    assert LIMITS[move] == cap
    # Match the policy observation's float32 normalized distance.
    obs_distance = unpack('f', pack('f', cap / 20.))[0] * 20.
    s = scene(obs_distance, enemy=enemy)
    assert not blocked(s, move)
    assert not blocked(replace(s, distance=cap), move)
    assert blocked(replace(s, distance=cap+.001, enemy_speed=.19, our_speed=.19), move)


@pytest.mark.parametrize('move', [RUN_L, RUN_H])
def test_running_budget_is_one_forward_curve_plus_one_allowance(move):
    row = SpaceTable().a[move]
    assert [k for k, _ in STRIKES[move]] == list(range(*row['active']))
    for k, r in STRIKES[move]:
        assert r == pytest.approx(row['advance_forward'][k] + row['reach'][k] + .4)


def test_no_extra_reserves_on_stationary_or_approaching_target():
    # No static 3.02/3.75 cut, no invented retreat, no intercept/turn veto.
    for foe in (IDLE, RUN, 10020111, 27112, LIGHT, ROLL_L, RUN_H):
        s = scene(4.399, RUN, foe, 4., 6., enemy_side=.14, our_cos=-1.)
        assert not any(advice(s))
        assert not any(advice(replace(s, enemy_speed=.02)))
    assert not advice(scene(4.40, LIGHT, RUN_H, 12., 2.)).reset_light
    assert advice(scene(4.401, LIGHT, RUN_H, 12., 2.)).reset_light


def test_second_only_checks_now_after_confirmed_miss_within_same_chain():
    s = scene(3.45, LIGHT, RUN, 18., 6., enemy_speed=-.19)
    assert not advice(s, first_missed=True).light
    far = replace(s, distance=3.451)
    assert advice(far, first_missed=True).light
    assert not advice(far, first_missed=False).light
    assert not advice(replace(far, distance=9.)).light
    for predecessor in (ROLL_L, RUN_L, LIGHT+10, LIGHT+20, LIGHT+30, LIGHT+40):
        assert not advice(replace(far, us=predecessor, distance=12.), first_missed=True).light
    # A guard reset after that missed R1 actually requests a new first strike.
    assert not advice(replace(far, enemy_speed=0.), first_missed=True).reset_light


def test_no_distance_policy_for_skill_or_other_unlisted_moves():
    for m in (884040000, 884040001, 27033230, LIGHT+20, LIGHT+50):
        assert margin(scene(18., enemy_speed=-.21), m, first_missed=True) == inf


@pytest.mark.parametrize('move,peak_frame', [(RUN_H, 18), (RUN_L, 19)])
def test_equal_speed_pursuit_changes_when_the_weapon_animation_starts(move, peak_frame):
    # Both players move .19 m/frame during the 2 input frames. Only the
    # target keeps sprinting during the attack, whose lunge is already priced.
    edge = LIMITS[move] - .19 * peak_frame
    s = scene(edge, RUN, RUN, 10., 14., our_speed=.19, enemy_speed=-.19)
    assert margin(s, move) == pytest.approx(0., abs=1.e-8)
    assert not blocked(s, move)
    assert blocked(replace(s, distance=edge+.01), move)
    assert not blocked(replace(s, distance=edge+.01, enemy_speed=0.), move)
    assert blocked(replace(s, distance=4.256, our_speed=.202), move)
    assert not blocked(replace(s, distance=1.8), move)


def test_retreat_uses_visible_speed_and_diagonal_travel_without_heading_veto():
    s = scene(3.48, IDLE, 10020111, enemy_speed=-.05)
    # 3.48 + (2 + 16) * .05 == 4.38, do not substitute full sprint.
    assert not blocked(s, LIGHT)
    diagonal = replace(s, enemy_side=.06)
    assert margin(diagonal, LIGHT) == pytest.approx(4.4 - hypot(4.38, 1.08))
    assert blocked(diagonal, LIGHT)
    for m in (LIGHT, RUN_L, RUN_H):
        assert margin(diagonal, m) == margin(replace(diagonal, our_cos=-1., enemy_cos=-1.), m)
    # A pure sidestep or our own retreat does not trigger a time forecast.
    assert not blocked(replace(diagonal, enemy_speed=0., our_speed=-.12), LIGHT)


def test_stop_uses_actual_prefix_and_does_not_extend_sprint_through_braking():
    s = scene(3.78, RUN, RUN, 4., 9., our_speed=.19, enemy_speed=-.05)
    d = advice(s)
    assert not d.light
    assert d.stop_light
    assert margin(s, LIGHT, stop=True) == pytest.approx(4.4 - 3.78 + 2*.19 - (16+6.46)*.05)
    assert not blocked(replace(s, us=10020110, distance=3.77), LIGHT, stop=True)
    assert blocked(replace(s, us=10020110, distance=3.79), LIGHT, stop=True)


def test_guard_intent_accounts_for_cancel_time_then_rechecks_at_pulse():
    # R1 Block gate F22. Do not double count movement already completed by F17.
    s = scene(3.4, LIGHT, 10020111, 17., 10., enemy_speed=-.05)
    row = SpaceTable().a[LIGHT]
    remaining = row['advance'][24] - row['advance'][17]
    assert margin(s, LIGHT, reset=True) == pytest.approx(4.4 - 3.4 + remaining - .05*(5+2+16))
    assert advice(s).reset_light
    assert not blocked(s, LIGHT, reset=True, lag=2.)
    assert blocked(replace(s, distance=4.41), LIGHT, reset=True, lag=2.)


@pytest.mark.parametrize('roll', range(27110, 27114))
def test_both_rolling_attack_branches_share_cap_and_retreat(roll):
    s = scene(4.05, roll, RUN, 20., 12.)
    assert advice(s)[:2] == (False, False)
    assert advice(replace(s, distance=4.06))[:2] == (True, True)
    assert advice(replace(s, enemy_speed=-.11))[:2] == (True, True)


def test_transient_recoil_and_mid_roll_speed_are_not_continuous_sprinting():
    assert not blocked(scene(2.7, IDLE, 5001, enemy_speed=-.19), LIGHT)
    assert not blocked(scene(1.82, IDLE, 27112, 0., 9.5, enemy_speed=-.297,
                             enemy_side=.11), LIGHT)
    assert blocked(scene(2.7, IDLE, 27111, 0., 4., enemy_speed=-.19), LIGHT)


@pytest.mark.parametrize('gap,phase,us,foe,side', [
    (3.62, 16., .021, -.180, .118),
    (3.66, 18.5, .086, -.172, .110),
    (3.50, 18., .097, -.136, .002),
])
def test_retreat_after_backroll_is_not_a_stationary_target(gap, phase, us, foe, side):
    # Local observations at human2228_continue game 6 decisions 4115, 4661,
    # 5452. No later human key state or health delta enters the forecast.
    s = scene(gap, RUN, 27111, .9, phase, our_speed=us, enemy_speed=foe, enemy_side=side)
    assert advice(s).stop_light
    assert not advice(replace(s, enemy_speed=0.)).stop_light


def test_missing_read_cannot_fabricate_retreat_or_erase_clear_distance():
    assert not any(advice(None))
    assert not any(advice(scene(float('nan'))))
    assert not blocked(scene(4.1, enemy_speed=float('nan')), LIGHT)
    assert blocked(scene(4.6, enemy_speed=float('nan')), LIGHT)
    with pytest.raises(ValueError):
        blocked(scene(3., enemy_speed=-.1), LIGHT, lag=-1.)


def test_local_observation_clock_and_fallback_have_consistent_chase_speed():
    s = scene(3.2, RUN, RUN, 10., 8., our_speed=.19, enemy_speed=-.19)
    assert scene_from_observation(None, None, ((s, 0., None), 0., False)) is s
    obs = dict(us=3, foe=3, distance_over_20=.16, self_frame_phase_known=0.,
               enemy_frame_phase_known=0., facing_valid=1., self_toward_enemy=1.,
               enemy_toward_self=1., velocity_valid=1., motion_feedback_valid=1.,
               right_over_20=0., relative_forward_speed_over_15=0.,
               relative_right_speed_over_15=0., self_speed_over_15=.38,
               self_toward_enemy_speed_over_5=1., held_w=1., held_s=0., held_a=0., held_d=0.)
    sig = SimpleNamespace(cols={k: k for k in obs}, tokens=['us', 'foe'],
                          clock=SimpleNamespace(ids=[None, None, None, RUN]))
    decoded = scene_from_observation(sig, obs, None)
    assert (decoded.our_speed, decoded.enemy_speed) == pytest.approx((.19, -.19))
    assert advice(decoded).run_heavy
    obs.update(self_speed_over_15=.20, self_toward_enemy_speed_over_5=0.,
               relative_right_speed_over_15=-.20)
    decoded = scene_from_observation(sig, obs, (None, 0., False))
    assert decoded.enemy_side == pytest.approx(0.)
    assert decoded.our_side == pytest.approx(.1)


def test_backroll_exit_fractional_animation_clock():
    s = scene(4.6036, RUN, 27111, .4, 15.999935, our_speed=.058, our_side=.136,
              enemy_speed=-.22, enemy_side=.169)
    assert advice(s).run_heavy
