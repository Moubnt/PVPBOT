"""Deterministic wait/cancel tests, without real timers or game devices."""
import threading

import pytest

from pvpbot2.live_io import _sleep_until_deadline


class Clock:
    def __init__(self, start=1.):
        self.now = start
        self.sleeps = []

    def read(self):
        return self.now

    def sleep(self, duration):
        self.sleeps.append(duration)
        self.now += duration


def test_wait_reaches_original_deadline_without_full_period_or_drift():
    clock = Clock()
    assert not _sleep_until_deadline(threading.Event(), 1.023, clock=clock.read, sleeper=clock.sleep)
    assert clock.now == 1.023
    assert all(0 < value <= .005 for value in clock.sleeps)
    assert sum(clock.sleeps) == pytest.approx(.023)
    assert clock.sleeps[-1] == pytest.approx(.003)


def test_already_stopped_or_overdue_never_sleeps():
    clock, stop = Clock(), threading.Event()
    stop.set()
    assert _sleep_until_deadline(stop, 2., clock=clock.read, sleeper=clock.sleep)
    stop.clear()
    assert not _sleep_until_deadline(stop, .99, clock=clock.read, sleeper=clock.sleep)
    assert not clock.sleeps


def test_stop_during_slice_is_observed_without_another_sleep():
    clock, stop = Clock(), threading.Event()

    def cancel_during_sleep(duration):
        clock.sleep(duration)
        stop.set()

    assert _sleep_until_deadline(stop, 2., clock=clock.read, sleeper=cancel_during_sleep)
    assert clock.sleeps == [.005]
    assert clock.now == pytest.approx(1.005)


def test_os_oversleep_does_not_add_another_delay_or_hide_elapsed_time():
    clock = Clock()

    def oversleep(duration):
        clock.sleeps.append(duration)
        clock.now += .076

    assert not _sleep_until_deadline(threading.Event(), 1.05, clock=clock.read, sleeper=oversleep)
    assert clock.sleeps == [.005]
    assert clock.now == pytest.approx(1.076)
