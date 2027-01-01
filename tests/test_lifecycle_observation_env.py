"""Regression suffixes must not leak a prior life or change old observations."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from pvpbot2.boundary_ppo import BoundaryFrame
from pvpbot2.lifecycle_observation_env import LifecycleObservationBackend
from pvpbot2.live_env import LiveBackend


class LifecycleObservationTests(TestCase):
    def test_previous_episode_death_cannot_enter_fresh_baseline(self):
        backend = object.__new__(LifecycleObservationBackend)
        backend.active = False
        backend.ledger = SimpleNamespace(dead_latched=(True, True))
        previous = np.asarray([.1, -.7, .3], dtype=np.float32)
        original = BoundaryFrame(previous, "new:1", "new", 41.)
        with patch.object(LiveBackend, "_frame", return_value=original):
            actual = backend._frame({})
        np.testing.assert_array_equal(actual.observation[:3], previous)
        np.testing.assert_array_equal(actual.observation[3:], [0, 0, 0, 0])
        self.assertEqual((actual.sample_id, actual.episode_id, actual.sampled_at), ("new:1", "new", 41.))
        self.assertEqual(backend.ledger.dead_latched, (True, True))

    def test_current_terminal_keeps_real_latch_without_fictitious_draining(self):
        backend = object.__new__(LifecycleObservationBackend)
        backend.active = True
        backend.ledger = SimpleNamespace(dead_latched=(True, False))
        original = BoundaryFrame(np.zeros(3, dtype=np.float32), "old:90", "old", 44.)
        with patch.object(LiveBackend, "_frame", return_value=original):
            actual = backend._frame({})
        np.testing.assert_array_equal(actual.observation[3:], [1, 0, 0, 0])
        self.assertEqual(actual.observation.dtype, np.float32)
