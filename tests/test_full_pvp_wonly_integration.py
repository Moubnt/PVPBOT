"""Saved source proof and joint-choice admission use the same W-only rule."""
import numpy as np
import pytest

from pvpbot2.animation_categories import AnimationVocabulary
from pvpbot2.frame_data import FrameData
from tests import test_full_pvp_env as fixture


@pytest.fixture
def make_backend():
    helper = fixture.FullPVPTests()
    helper.frames = FrameData.load()

    def make(animation, held):
        source = fixture.rows(enemy_death=None)
        source[0] = fixture.own_action_row(source[0], animation, .1)
        source[0]['input']['held'] = held
        return helper.backend(source, control_profile='mobile_defense_light',
            start_protocol='armed_commit_v2', movement_decision_seconds=.15,
            sprint_decision_seconds=1.4, append_light_wait_observation=True,
            animation_vocabulary=AnimationVocabulary(tuple(sorted((10000000, 10020110, 10020210, 27032000))), {}).manifest(),
            sprint_attack_direction_gate=True)

    yield make
    helper.doCleanups()


@pytest.mark.parametrize('animation,held', [
    (10020210, ['w', 'a', 'space']),
    (10020210, ['w', 'd']),  # Space release does not erase actual running.
    (10020110, ['w', 'd', 'space']),  # Running posture has not started.
])
def test_current_diagonal_run_or_startup_closes_attack_and_preserves_none(make_backend, animation, held):
    backend = make_backend(animation, held)
    mask = backend.action_masks()
    assert not mask[14] and not mask[15]
    assert mask[12]
    assert backend.public_configuration()['sprint_attack_direction_gate']['safe_directions'] == [1]


def test_sampled_hold_and_diagonal_are_checked_before_execution(make_backend):
    backend = make_backend(10020110, ['w'])
    mask = backend.action_masks()
    assert mask[14]
    assert backend._sprint_attack_proof['observedlocomotion']
    assert not backend._sprint_attack_proof['observedsprintheld']
    with pytest.raises(RuntimeError, match='forbidden running direction attack'):
        backend.record_policy_sample(np.array((5, 1, 2)), -.7, .2, mask, 'frozen',
                                     backend.current.sampled_at + .001)


def test_ordinary_diagonal_walk_attack_remains_available_and_logged(make_backend):
    backend = make_backend(10020110, ['w'])
    mask = backend.action_masks()
    assert mask[14]
    backend.record_policy_sample(np.array((5, 0, 2)), -.7, .2, mask, 'frozen',
                                 backend.current.sampled_at + .001)
    proof = next(e for e in backend.events if e['event'] == 'sprint_attack_direction_decision')
    assert proof['conditional_tactic_mask'][2]
    assert tuple(proof['sampled_action']) == (5, 0, 2)
    assert proof['joint_log_probability'] == -.7


def test_standing_neutral_space_keeps_ordinary_light_choice(make_backend):
    backend = make_backend(10000000, ['space'])
    mask = backend.action_masks()
    assert mask[14]
    backend.record_policy_sample(np.array((0, 0, 2)), -.7, .2, mask, 'frozen',
                                 backend.current.sampled_at + .001)
    assert backend._sprint_attack_proof['observedstandingneutral']
