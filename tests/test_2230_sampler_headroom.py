"""Regression for a slow policy handoff followed by a slower paired read."""
from threading import Event

import pytest

from pvpbot2.live_io import LiveSampler


@pytest.mark.parametrize("reserve,unclaimed", [
    (.002, False), (.002, True), (.012, False), (.018, False)
])
def test_tracked_handoff_leaves_time_to_finish_the_next_read(reserve, unclaimed):
    sampler = LiveSampler.__new__(LiveSampler)
    sampler.stop_event = Event()
    sampler.rows = 7
    sampler.max_gap_s = .050
    sampler.execution_read_budget_s = reserve
    sampler.human_handoff = sampler.track_human_dispatch = True
    sampler.policy_pending = None if unclaimed else 6
    sampler.policy_claimed = 5 if unclaimed else 6
    sampler.latest = {"mode": "combat", "read_ended": .002}
    due = 1 / 30
    started = due + .00384
    now = [started]

    def pause(dt):
        now[0] += dt

    waited = sampler._handoff(0., due, clock=lambda: now[0], sleep=pause)
    assert 0 <= waited <= .007 - .00384 + 1e-9
    assert now[0] + .00663 - sampler.latest["read_ended"] < .050
    if reserve == .002:
        assert waited > .003
    if reserve == .018:
        assert waited == 0
    assert sampler.rows == 7
    assert sampler.max_gap_s == .050
    assert sampler.policy_claimed == (5 if unclaimed else 6)
    assert sampler.policy_pending == (None if unclaimed else 6)
