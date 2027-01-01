import pytest
from pvpbot2.stop_trajectory26 import StopTrace


def example(origin=0j, axis=1+0j):
    # Synthetic values only check the coordinate transform and information boundary.
    fitted=dict(curve=[dict(n=2,along=-.02*t,side=.04*t) for t in range(17)])
    return StopTrace.create(origin,axis,(-2,2,-2,2),fitted)


def test_unsigned_paths_and_causality():
    trace=example(axis=2j)
    initial=trace.review(15)
    assert initial['positions']==pytest.approx((.6-.3j,-.6-.3j))
    assert initial['after_turn'] is None and not initial['validated']
    with pytest.raises(ValueError):
        trace.review(15,elapsed=3,facing_at_four=-1)
    for facing,side in [(-1,1),(1,0)]:
        out=trace.review(15,elapsed=4,facing_at_four=facing)
        assert out['after_turn']==initial['positions'][side]
    assert trace.review(15,elapsed=4,facing_at_four=1j)['after_turn'] is None
    assert trace.review(15)==initial


def test_unknown_motion_does_not_force_a_side():
    trace=example(origin=1.94j)
    result=trace.review(15,elapsed=4,facing_at_four=-1j)
    assert result['clipped'] and result['after_turn'] is None
    with pytest.raises(ValueError):
        example(axis=0j)
    for k,e in [(17,0),(-1,0),(3,4)]:
        with pytest.raises(ValueError):
            trace.review(k,elapsed=e)
