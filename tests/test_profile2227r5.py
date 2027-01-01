from dataclasses import replace
import pytest

from pvpbot2.profile2227r5 import stopped_short
from pvpbot2.space_table import LIGHT, Scene


def test_neutral_does_not_get_forward_stride():
    # Both are committed to a thrust. Check the same stopping branch.
    miss = Scene(5.78597,10020110,LIGHT,2.5,1.5,our_speed=.13045)
    hit = Scene(4.85221,10020110,LIGHT+10,.394,.500,our_speed=.03479)
    assert stopped_short(miss)
    assert not stopped_short(hit)
    assert not stopped_short(replace(miss, distance=5.62))
    assert stopped_short(replace(hit, distance=6.2))


@pytest.mark.parametrize('change', [
    {'enemy':27111}, {'enemy':27110}, {'enemy':10000000}, {'committed':True},
    {'us':27111}, {'enemy_f':float('nan')}, {'distance':0}, {'distance':float('nan')},
])
def test_neutral_keeps_other_branches(change):
    base=Scene(6.3,10020110,LIGHT,4.,2.,our_speed=.13)
    assert not stopped_short(replace(base,**change))


def test_wait_only_path_reuses_known_distribution_only(monkeypatch):
    from pvpbot2.boundary_ppo import _release_distribution_type
    from pvpbot2 import release2227 as release
    from pvpbot2.profile2227r3 import CatchDistribution, CatchSignals
    from pvpbot2.profile2227r5 import NeutralSignals

    class AnotherReader(NeutralSignals):
        pass

    policy = object.__new__(release.ReleasePolicy)
    monkeypatch.setattr(release, "is_release_policy", lambda p: p is policy)
    policy.__dict__['action_dist'] = object.__new__(CatchDistribution)
    for cls in (CatchSignals, NeutralSignals, AnotherReader):
        policy.__dict__['release_read'] = object.__new__(cls)
        expected = release.ReleaseDistribution if cls is AnotherReader else CatchDistribution
        assert _release_distribution_type(policy) is expected
