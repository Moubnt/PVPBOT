from pvpbot2.sprint_neutral_roll_probe import SprintNeutralRollProbe
from pvpbot2.roll_primitive import FixedForwardRollPrimitive
from pvpbot2.sprint_turn_guard import SprintTurnGuard
from tests.test_sprint_roll_probe import row, advance, edge


def test_neutral_roll_probe_preserves_raw_request_and_observes_backwards_roll():
    probe = SprintNeutralRollProbe(row(0), now=.005)
    hold = advance(probe, row(1))
    assert hold[1:] == (3,1,0)
    edge(probe,hold[0],"press",.051)
    for seq in range(2,31):
        source = row(seq,probe.RUN,held=("s","space"))
        request = advance(probe,source)
    assert request[1:] == (0,0,1)
    guard = SprintTurnGuard(enabled=True)
    guard.observe(str(source['sequence']),source['read_ended'],source['input'],control_available=True)
    primitive = FixedForwardRollPrimitive()
    mapped = primitive.resolve(request[1],request[3],now=1.51,
                               neutral_roll_direction=guard.neutral_roll_direction())
    assert mapped.direction==3 and mapped.raw_direction==0
    advance(probe,row(31,10020110,.03,held=("s",)))
    advance(probe,row(32,27112,.03,held=("s",)))
    advance(probe,row(33))
    result = probe.summary()
    assert result['trials'][0]['complete']
    assert result['trials'][0]['first_reliable_roll']['animation_id']==27112
    assert advance(probe,row(34))[1:]==(6,1,0)
