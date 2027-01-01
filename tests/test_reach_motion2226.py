"""Frozen V2225 observations and independent controls for the V2226 motion gate."""
from dataclasses import replace

import pytest

from pvpbot2.duel_reach2225 import judge_reach
from pvpbot2.reach_motion2226 import motion_gate
from pvpbot2.space_table import Scene, SpaceTable, LIGHT, RUN, RUN_H, RUN_L, ROLL_L, IDLE


# Each fixture is one host sample at selection. No next action or HP result.
REAR = Scene(4.162185, RUN, 27111, 0., 8.500435, .99712, .999007,
             our_speed=.097152, enemy_speed=-.223737, enemy_side=.030704, our_side=.013239)
TURN = Scene(4.43945, RUN, 10022200, 1.395828, 8.499968, .548094, -.547717,
             our_speed=.1125, enemy_speed=-.02035, enemy_side=.02556, our_side=.15875)


def test_backroll_to_sprint_at_the_edge_is_risk_only():
    # Human 2 #2373: computed at the decision, not conditioned on seeing the run later.
    prior = judge_reach(REAR, RUN_H, opening_mpf=.244535)
    assert not prior.block and prior.reason == "roll_catch"
    revised = motion_gate(REAR, RUN_H, opening_mpf=.244535)
    assert revised.block and revised.reason == "backroll_exit_risk"
    table = SpaceTable().evaluate(REAR)
    plan = table["own"]["run_heavy"]
    assert not table["roll"]["run_heavy"]["now"] and table["theirs"]["move"] < 18
    assert revised.margin_m == pytest.approx(plan["escape_margin"], abs=.0001)
    assert revised.static_margin_m == pytest.approx(plan["margin"], abs=.0001)
    assert -.11 < revised.static_margin_m < 0.
    # A direction change, wall, or missing history spoils the inference.
    for scene, opening in [(REAR, None), (REAR, -.1), (replace(REAR, front_room=5.), .24),
                           (replace(REAR, enemy_speed=.1), .24),
                           (replace(REAR, enemy_side=.3), .24)]:
        assert not motion_gate(scene, RUN_H, opening_mpf=opening).block


def test_far_backroll_cannot_clear_the_forward_envelope():
    far = replace(REAR, distance=6., enemy_f=3.)
    verdict = motion_gate(far, RUN_H)
    assert verdict.reason == "backroll_outside_envelope" and verdict.block
    assert verdict.margin_m < 0
    # Early committed roll, but a valid close-range catch must stay available.
    near = replace(far, distance=1.70, enemy_f=2.)
    assert SpaceTable().evaluate(near)["roll"]["run_heavy"]["now"]
    assert not motion_gate(near, RUN_H, opening_mpf=.12).block
    edge = replace(near, distance=2.92)
    assert not motion_gate(edge, RUN_H, opening_mpf=.12).block


@pytest.mark.parametrize("anim", [27110, 27112, 27113])
def test_keep_crossing_roll_directions(anim):
    s = replace(REAR, enemy=anim)
    assert motion_gate(s, RUN_H, opening_mpf=.244535) == judge_reach(s, RUN_H)


def test_two_turns_do_not_justify_a_diagonal_thrust():
    # Human 1 #1014. Merely holding diagonal movement is insufficient.
    assert not judge_reach(TURN, RUN_H, opening_mpf=-.032).block
    d = motion_gate(TURN, RUN_H, opening_mpf=-.032)
    assert d.block and d.reason == "oblique_turn_risk"
    for change in (dict(distance=2.35), dict(enemy_cos=.4), dict(our_cos=.9),
                   dict(enemy_speed=0.), dict(our_side=.01), dict(enemy_side=0.)):
        assert not motion_gate(replace(TURN, **change), RUN_H, opening_mpf=-.032).block


def test_retreat_hidden_by_our_own_sprint():
    sprint = Scene(5.32, RUN, RUN, 6., 8., .99, -.99, .18, -.183, .03, .02)
    assert not judge_reach(sprint, RUN_H, opening_mpf=.005).block
    d = motion_gate(sprint, RUN_H, opening_mpf=.005)
    assert d.block and d.reason == "sprint_exit_risk"
    assert not motion_gate(sprint, RUN_H).block
    for change in (dict(enemy_cos=.85), dict(enemy_side=.1), dict(enemy_speed=.06),
                   dict(distance=4.), dict(front_room=6.)):
        assert not motion_gate(replace(sprint, **change), RUN_H, opening_mpf=.005).block


def test_recorded_contacts_not_vetoed():
    # Human 1 #663, #1205. A late roll exit trade and a running hit.
    cases = [(Scene(4.61561, RUN, 27111, .5, 22.5, .9994, 1., .16667, -.00497, .10155, .0945), -.0245),
             (Scene(4.51142, RUN, RUN, 1.29, .5, .81178, .99032, .15952, -.14804, .22116, .10737), -.01536)]
    for sample, opening in cases:
        assert not motion_gate(sample, RUN_H, opening_mpf=opening).block


@pytest.mark.parametrize("move", [LIGHT, RUN_L, ROLL_L, 884040000, 884040001])
def test_other_moves_keep_the_original_rule(move):
    for s in (REAR, TURN, replace(TURN, distance=8.), None):
        assert motion_gate(s, move, opening_mpf=.18) == judge_reach(s, move, opening_mpf=.18)


def test_no_override_when_information_or_control_missing():
    for s in (replace(REAR, us=IDLE), replace(REAR, committed=True),
              replace(REAR, enemy_f=float("nan")), replace(REAR, distance=13.),
              replace(REAR, enemy_cos=2.), replace(REAR, delay=float("inf"))):
        assert not motion_gate(s, RUN_H, opening_mpf=.2).block
    assert not motion_gate(REAR, RUN_H, height=.11, opening_mpf=.2).block
    assert not motion_gate(REAR, RUN_H, opening_mpf=float("nan")).block
    assert motion_gate(Scene(8., RUN, IDLE, 0., 0.), RUN_H).block
