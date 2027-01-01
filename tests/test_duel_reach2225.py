"""Offline tests for the opt-in V2225 distance check. No policy or game loading."""
from dataclasses import replace
import json
from math import inf, nan
from pathlib import Path

import pytest

from pvpbot2.duel_reach2225 import judge_reach, trapped_in_reach
from pvpbot2.space_table import IDLE, LIGHT, ROLL_L, RUN, RUN_H, RUN_L, Scene, SpaceTable


def scene(distance, *, us=RUN, enemy=IDLE, **kwargs):
    return Scene(distance, us, enemy, 4., 1., **kwargs)


@pytest.mark.parametrize("move", (LIGHT, ROLL_L, RUN_H))
def test_trapped_in_reach_uses_retreat_and_the_actual_enemy(move):
    close = Scene(1.9, IDLE, move, 2., 6.)
    def forced(s, h=0.):
        return trapped_in_reach(s, height=h, charged=False)
    assert forced(close)
    assert not forced(replace(close, distance=6.))
    assert not forced(replace(close, enemy_f=SpaceTable().a[move]['active'][1]))
    assert not forced(replace(close, committed=True))
    assert not forced(replace(close, enemy_side=.2))
    assert not forced(replace(close, enemy_cos=-1.))
    assert not forced(close,.35)
    assert not forced(None)


def test_trapped_in_reach_respects_already_charged_exit():
    s = Scene(1.9, IDLE, LIGHT, 2., 6.)
    assert trapped_in_reach(s, height=0, charged=False)
    assert not trapped_in_reach(s, height=0, charged=True)
    assert not trapped_in_reach(replace(s,us=RUN), height=0, charged=False)


@pytest.mark.parametrize('move',(884040001,27033250,27033030,0,IDLE,27110))
def test_do_not_infer_mandatory_dodge_from_other_permissions(move):
    assert not trapped_in_reach(Scene(1., IDLE, move, 2., 6.), height=0, charged=False)


@pytest.mark.parametrize("move,limit", [
    (LIGHT, 4.4251), (RUN_H, 6.2852), (RUN_L, 6.4591), (ROLL_L, 4.02603)
])
def test_last_active_frame_and_calibrated_slack(move, limit):
    row = SpaceTable().a[move]
    curve = row.get("advance_forward", row["advance"])
    envelope = max(curve[k] + row["reach"][k] for k in range(*row["active"]))
    slack = {LIGHT: .28, RUN_H: .24}.get(move, row["uncertainty"])
    assert envelope + slack == pytest.approx(limit)
    snap = Scene(limit, 27110 if move == ROLL_L else RUN, IDLE, 24., 2.)
    assert not judge_reach(replace(snap, distance=limit - .001), move).block
    decision = judge_reach(replace(snap, distance=limit + .001), move)
    assert decision.block and decision.reason == "outside_static"
    assert decision.margin_m == pytest.approx(-.001)


def test_sprint_travel_is_not_counted_again_but_closing_is_preserved():
    stationary = scene(6.6, our_speed=.19)
    assert judge_reach(stationary, RUN_H).block
    incoming = judge_reach(replace(stationary, enemy_speed=.12), RUN_H)
    assert not incoming.block and incoming.static_margin_m < 0 < incoming.margin_m
    assert judge_reach(replace(stationary, enemy_side=.19), RUN_H).block
    assert judge_reach(scene(9.2, enemy_speed=.02), RUN_H).reason == 'beyond_closing'


def test_light_before_and_after_braking_has_its_own_lead():
    assert judge_reach(scene(4.95, us=IDLE), LIGHT).block
    assert not judge_reach(scene(4.95, us=RUN, our_speed=.10), LIGHT).block
    assert not judge_reach(scene(4.95, us=10020110, our_speed=.15), LIGHT).block


@pytest.mark.parametrize("d,our,foe,expected", [
    (5.44903, -.00141, -.161405, -.5842),
    (5.32469, .00159, -.117518, -.0597),
])
def test_already_retreating_targets_from_merge86_games_6_7(d, our, foe, expected):
    # Observation cache e6#10348, e7#11534. Both were punished on recovery.
    s = scene(d, enemy=RUN, our_speed=our, enemy_speed=foe, enemy_side=.011)
    result = judge_reach(s, RUN_H)
    assert result.block and result.reason == 'opening_short'
    assert result.static_margin_m > 0
    assert result.margin_m == pytest.approx(expected, abs=.001)
    # Conflicting history or an opening caused only by us is not enough.
    assert not judge_reach(s, RUN_H, opening_mpf=.01).block
    assert not judge_reach(replace(s, enemy_speed=0.), RUN_H, opening_mpf=.11).block


def test_preserve_turn_chase_and_light_during_reorientation():
    # human86_three_a2223 #8069. A fast outward run turned into a trade.
    assert not judge_reach(scene(6.05, enemy=RUN, our_speed=.08,
                                 enemy_speed=-.19, enemy_cos=-.25), RUN_H).block
    # Same series #4408. We were gaining ground and landed a running thrust.
    assert not judge_reach(scene(5.28, enemy=10020111, our_speed=.14,
                                 enemy_speed=-.10), RUN_H).block
    # merge86 e6#10276, a stop-light while rotating dealt 305 damage.
    turn = scene(2.992, enemy=RUN, our_cos=.5555, enemy_cos=-.997,
                 our_speed=-.02252, enemy_speed=-.18669, enemy_side=.01875)
    assert not judge_reach(turn, LIGHT).block


@pytest.mark.parametrize("enemy", (27110, 27111, 27112, 27113))
def test_roll_catches_do_not_use_idle_envelope(enemy):
    s = scene(6.7, enemy=enemy, enemy_speed=-.19)
    assert judge_reach(s, RUN_H).reason == 'roll_catch'
    assert not judge_reach(s, RUN_H).block
    assert not judge_reach(s, LIGHT).block


def test_rolling_attack_preserves_remaining_travel():
    start = scene(5., us=27110)
    assert not judge_reach(start, ROLL_L).block
    assert judge_reach(replace(start, our_f=21.), ROLL_L).block
    assert not judge_reach(replace(start, us=IDLE), ROLL_L).block


@pytest.mark.parametrize("move", (884040000, 884040001))
def test_flame_projectile_is_not_range_checked_as_a_thrust(move):
    decision = judge_reach(scene(9.9), move)
    assert not decision.block and decision.reason == 'flame_projectile'
    assert decision.margin_m is None


def test_nominal_projectile_travel_is_from_the_projectile_origin():
    root = Path(__file__).resolve().parents[1]
    entries = json.loads((root / 'data/frame_data/1.17/Bullet.json').read_text('utf-8'))
    docs = {int(r['Row ID']): r for r in entries}
    for key, distance in ((200002210, 17.), (200002211, 22.)):
        r = docs[key]
        assert r['maxVellocity'] == r['minVellocity'] == r['initVellocity']
        assert r['life'] * r['initVellocity'] == pytest.approx(distance)


@pytest.mark.parametrize("changes", [
    {"distance": nan}, {"distance": inf}, {"our_f": -1.}, {"enemy_f": 90.},
    {"enemy_speed": nan}, {"our_speed": inf}, {"enemy_side": inf},
    {"our_cos": nan}, {"enemy_cos": nan}, {"committed": True},
    {"us": 27032000}, {"enemy": 27032210}, {"enemy": 999999},
])
def test_inconclusive_evidence_does_not_veto(changes):
    result = judge_reach(replace(scene(8.), **changes), RUN_H)
    assert not result.block and result.margin_m is None


def test_unsupported_and_non_level_ground_are_not_reinterpreted():
    assert not judge_reach(None, LIGHT).block
    assert not judge_reach(scene(8.), LIGHT, height=.10).block
    assert not judge_reach(scene(8.), LIGHT, opening_mpf=nan).block
    for move in (0, 1, 27032010, 27032505, 27033250):
        assert not judge_reach(scene(8.), move).block
