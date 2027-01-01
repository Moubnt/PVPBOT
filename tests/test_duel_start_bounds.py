"""Host-only, opt-in start consistency check. No game or network required."""
import pytest

from pvpbot2.boundary_ppo import ExternalInterruption
from pvpbot2.full_pvp_env import FullPVPBackend, _duel_start_bounds, _duel_peer_bounds
from tests.test_mixed_hands_lifecycle import opening

KEY = 'PVPBOT2_DUEL_START_BOUNDS'


def test_default_and_invalid(monkeypatch):
    monkeypatch.delenv(KEY, raising=False)
    assert _duel_start_bounds() is None
    for bad in ('null', '[0,0,0,-1,1]', '[0,0,0,7,NaN]', '[0,0,0,1]'):
        monkeypatch.setenv(KEY, bad)
        with pytest.raises(ValueError):
            _duel_start_bounds()


@pytest.mark.parametrize('side', [0, 1])
def test_checks_both_characters_every_round(monkeypatch, side):
    monkeypatch.setenv(KEY, '[0,-8,-2.56197,9.66,0.46]')
    backend = object.__new__(FullPVPBackend)
    backend.duel_start_bounds = _duel_start_bounds()
    events = []
    backend.emit = lambda name, **data: events.append((name, data))
    row = opening()
    now = row['read_ended'] + .002
    for actor in row['slots']:
        actor.update(position_x=-6.7, position_z=-8.48, position_y=-2.562)
    assert backend._assert_armed_row(row, now=now)
    assert backend._assert_armed_row(row, now=now)
    assert len(events) == 1
    for x, y, z in [(-12.81, -3.24, -5.34), (-.39, -2.82, 5.09),
                    (0, -3.24, -8), (0, None, -8)]:
        row['slots'][side].update(position_x=x, position_y=y, position_z=z)
        with pytest.raises(ExternalInterruption, match='outside_configured_arena'):
            backend._assert_armed_row(row, now=now)


def test_rejoin_changes_only_peer_origin(monkeypatch):
    from copy import deepcopy
    key = 'PVPBOT2_DUEL_PEER_OFFSET_XZ'
    host = (0., -8., -2.56197, 9.66, .46)
    monkeypatch.delenv(key, raising=False)
    assert _duel_peer_bounds(host) == host
    for bad in ('null', '[0]', '[8,0,0]', '["0",8]', '[0,NaN]'):
        monkeypatch.setenv(key, bad)
        with pytest.raises(ValueError):
            _duel_peer_bounds(host)
    monkeypatch.setenv(key, '[0,8]')
    b = object.__new__(FullPVPBackend)
    b.duel_start_bounds = host
    b.duel_peer_bounds = _duel_peer_bounds(host)
    b.emit = lambda *args, **kwargs: None
    assert b.duel_peer_bounds == (0., 0., *host[2:])
    peer = opening()
    now = peer['read_ended'] + .002
    for i,(x,z) in enumerate([(8.837,.823),(6.767,3.750)]):
        peer['slots'][i].update(position_x=x, position_z=z, position_y=-2.562)
    before = deepcopy(peer)
    with pytest.raises(ExternalInterruption, match='outside_configured_arena'):
        b._assert_armed_row(peer, now=now)
    assert b._assert_armed_row(peer, now=now, peer_frame=True)
    assert peer == before
    for i in (0,1):
        for axis,value in [('x',9.75),('z',-10.),('y',-3.23)]:
            row = deepcopy(peer)
            row['slots'][i]['position_'+axis] = value
            with pytest.raises(ExternalInterruption, match='outside_configured_arena'):
                b._assert_armed_row(row, now=now, peer_frame=True)
