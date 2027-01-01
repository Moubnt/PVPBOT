import pytest
from scripts.game_worker import FrozenOpponent
from pvpbot2.human_capture import reject_automated_request
from pvpbot2.input_runtime import ActionRequest
from tests.test_game_worker import WorkerCoreTests


def test_no_synthetic_actions_through_entire_human_round():
    script = FrozenOpponent({'style': 'human335_v1', 'duration_s': 90}, 0)
    script.activate(3.)
    for i in range(3000):
        fire, state = script.step(i / 30)
        assert not fire
    assert state == 'complete'


@pytest.mark.parametrize('action', [(0,0,0), (1,1,2), (5,0,1)])
def test_physical_keys_cannot_be_released_by_policy_none(action):
    with pytest.raises(RuntimeError, match='rejects_all'):
        reject_automated_request(ActionRequest('test', *action))


def test_human_mode_requires_explicit_worker_authorization():
    fixture = WorkerCoreTests(); fixture.setUp(); fixture.prepare()
    assert not fixture.core.handle_command(fixture.command(2, 'opponent', round_id=1,
        style='human335_v1', duration_s=90))
    assert 'human recording' in fixture.core.error


def test_authorized_human_preserves_hp_and_death_stop_without_actions():
    fixture = WorkerCoreTests(); fixture.setUp(); fixture.core.human_controlled=True
    fixture.prepare()
    assert fixture.core.handle_command(fixture.command(2, 'opponent', round_id=1,
        style='human335_v1', duration_s=90))
    fixture.sample(hp0=90)
    fixture.sample(hp0=0)
    assert fixture.core.phase == 'terminal'
    assert not [c for c in fixture.runtime.calls if c[0] == 'submit']
    assert any(e.get('self_damage') == 10 for e in fixture.events)
