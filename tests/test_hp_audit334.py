from copy import deepcopy
import pytest
from pvpbot2.hp_audit import record_damage_edge


def test_raw_and_terminal_remainder_sharing_sequence_are_both_counted():
    raw = dict(actor='enemy', source='hp_micro', event_sequence=62499,
               interval_start=10.0, interval_end=10.005, amount=136,
               max_hp=2887, identity=12, kind='damage', scope='combat', proof=None)
    terminal = dict(raw, source='terminal_settlement', interval_start=10.005,
                    amount=1, proof={'settlement_id': 'episode:62499:enemy:pending'})
    edges = {}
    for event in (raw, terminal, deepcopy(raw), deepcopy(terminal)):
        record_damage_edge(edges, 'episode', event)
    assert len(edges) == 2
    assert sum(e['amount'] for e in edges.values()) == 137
    assert sum(e['amount']/e['max_hp'] for e in edges.values()) == pytest.approx(137/2887)
    with pytest.raises(ValueError, match='conflicting'):
        record_damage_edge(edges, 'episode', dict(raw, amount=135))
