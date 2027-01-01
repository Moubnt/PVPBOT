import pytest

from pvpbot2.sprint_turn_probe import SprintTurnProbe
from tests.test_sprint_roll_probe import row, advance, edge


def to_turn(*, blocked=False):
    probe = SprintTurnProbe(row(0), now=.005)
    request = advance(probe, row(1))
    assert request[1:] == (3, 1, 0)
    edge(probe, request[0], "press", .051)
    for n in range(2, 31):
        source = row(n, probe.RUN, held=("s", "space"))
        source["slots"][0].update(position_x=0. if blocked else n*.10, position_z=0.)
        request = advance(probe, source)
    return probe, request


def test_turn_requires_true_running_then_records_stumble_without_roll_or_attack():
    probe, request = to_turn()
    assert request[1:] == (4, 0, 0)
    for n in range(31, 47):
        source = row(n, probe.STUMBLE if n==32 else probe.RUN, held=("d", "space"))
        source["slots"][0].update(position_x=n*.10, position_z=.1)
        request = advance(probe, source)
    assert request[1:] == (0, 2, 0)
    advance(probe, row(47))
    trial = probe.summary()["trials"][0]
    assert trial["complete"] and trial["stumble_first_at"] > trial["turn_at"]
    assert trial["actual_space_hold_s"] >= 1.4
    assert all(r["action"][2] == 0 for r in probe.requests)


def test_wall_running_animation_without_displacement_is_not_safe_turn_evidence():
    with pytest.raises(RuntimeError, match="possible_arena_edge"):
        to_turn(blocked=True)
