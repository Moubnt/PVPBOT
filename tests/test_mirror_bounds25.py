"""Time and geometry contracts of the F27 advisory projection."""
from dataclasses import replace

import pytest

from pvpbot2.mirror_bounds25 import MirrorBounds25
from pvpbot2.space_table import Scene
from pvpbot2.running_heavy_guide import BACK, IDLE, RUN, RUN_H


@pytest.fixture
def model():
    return MirrorBounds25()


def moving(d, action=IDLE, phase=.5):
    return Scene(d, RUN, action, 16., phase, our_speed=.19)


def opener(model, d, reaction):
    s = moving(d)
    return model.heavy.opener(model._prefix(s), 1, reaction_ms=reaction)


def test_empirical_brackets_sensitive_and_not_guaranteed(model):
    a = opener(model, 3.95, 0)
    b = opener(model, 3.95, 150)
    assert a['out_of_range'] and not b['out_of_range']
    assert b['band'] == [4.062, 4.463]
    assert opener(model,4.36,150)['sensitive']
    assert opener(model,3.95,125)['band'] is None


def test_continuous_retreat_is_not_a_new_standing_start(model):
    s = replace(moving(4.1), enemy=RUN, enemy_speed=-.18)
    r = model.heavy.opener(model._prefix(s), 1)
    assert r['already_retreating'] and r['band'] is None


def test_predicted_body_overlap_at_wall_is_inconclusive(model):
    o = model._prefix(moving(1., BACK))
    for p in o:
        p['me'].update(x=6., z=-8.,y=-2.562)
        p['foe'].update(x=7.,z=-8.,y=-2.562)
    v = model.heavy.catch(o, 1)['plans'][0]
    assert v['sensitive'] and not v['across_lags'] and v['feasible'] is None


def test_roll_advice_only_while_sprinting_and_early(model):
    s = moving(2.2, BACK)
    assert model.features(s)[9] > 0
    for row in (replace(s, us=IDLE,our_speed=0.), replace(s, enemy_f=3.),
                replace(s, distance=4.),replace(s, enemy=27112),
                replace(s, our_speed=-.19), replace(s, our_side=.16)):
        assert not model.features(row)[9]


def test_basis_rejects_other_moves_and_unknown_actors(model):
    assert not any(model.features(moving(4.,27033250)))
    assert not any(model.features(replace(moving(4.),us=RUN_H)))
    assert not any(model.features(replace(moving(4.),enemy=None)))
    assert model.features(moving(3.7))[7] > 0
    assert not model.features(moving(4.5))[7]


def test_punish_requires_clearance_and_actual_reach(model):
    s = Scene(4.65, IDLE, 27032000, 15., 3.)
    assert model.features(s)[0] > 0
    assert not model.features(replace(s, distance=2.5))[0]
    assert not model.features(replace(s, distance=6.5))[0]
    assert not model.features(replace(s, enemy_f=17.))[0]
