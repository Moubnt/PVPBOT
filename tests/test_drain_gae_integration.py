"""Numerical integration of the D ledger, native collector and native GAE.

No game, policy weights, optimizer, CUDA or learning call is used.
"""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.verify_drain_gae import REWARDS, VALUES, run_replay


class DrainGAEIntegrationTests(unittest.TestCase):
    def test_target_at_first_death_keeps_original_lives_until_final_proof(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "replay"
            result = run_replay(output)
            saved = json.loads((output / "verification.json").read_text(encoding="utf8"))
            self.assertEqual(saved["collector_audit"]["tail_steps"], 4)
            self.assertEqual(saved["sample_target"], 2)
            self.assertEqual(saved["actual_fixture_steps"], 6)
            self.assertEqual([row["done"] for row in saved["timeline"]], [False] * 5 + [True])
            self.assertEqual(saved["timeline"][1]["dead_latched"], [False, True])
            self.assertEqual(saved["timeline"][3]["dead_latched"], [True, True])
            self.assertEqual(saved["timeline"][4]["reward"], 0)
            self.assertEqual(saved["timeline"][-1]["outcome"], "simultaneous_death")
            self.assertEqual(saved["hp_damage_totals"]["combat"], {"self": 100, "enemy": 60})
            self.assertEqual(saved["hp_damage_totals"]["post_terminal"], {"self": 10, "enemy": 115})
            self.assertEqual(saved["optimizer_steps"], 0)
            self.assertEqual(saved["native_gae_calls"][0]["last_values"], [0])
            self.assertEqual(saved["native_gae_calls"][0]["dones"], [True])
            self.assertLess(result["first_death_advantage"], 0)
            self.assertGreater(result["counterfactual_wrong_first_death_done_advantage"], 0)
            with np.load(output / "native_buffer.npz", allow_pickle=False) as buffer:
                np.testing.assert_allclose(buffer["reward"][:, 0], REWARDS)
                np.testing.assert_allclose(buffer["value"][:, 0], VALUES)
                np.testing.assert_array_equal(buffer["episode_start"][:, 0], [1, 0, 0, 0, 0, 0])
                np.testing.assert_array_equal(buffer["action"][:2, 0], [[0, 0, 2], [0, 0, 2]])
                np.testing.assert_array_equal(buffer["action"][2:, 0], np.zeros((4, 3)))
                np.testing.assert_allclose(buffer["log_probability"][2:, 0], 0)
                self.assertTrue(np.all(buffer["log_probability"][:2, 0] < 0))
                unique_none = np.zeros(16, dtype=bool)
                unique_none[[0, 9, 12]] = True
                np.testing.assert_array_equal(buffer["mask"][2:, 0], np.tile(unique_none, (4, 1)))
                # The final terminal reward is the sole simultaneous bonus.
                self.assertAlmostEqual(float(buffer["returns"][-1, 0]), -.5)
                self.assertAlmostEqual(float(buffer["advantage"][-1, 0]), -.9, places=6)

    def test_native_lambda_one_equals_discounted_complete_episode_returns(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "monte_carlo"
            result = run_replay(output, gamma=.93, gae_lambda=1.)
            # Independent return definition: discount every later reward to
            # the current step, including the final bonus; no value bootstrap.
            monte_carlo = np.asarray([
                sum(float(reward) * .93 ** offset for offset, reward in enumerate(REWARDS[index:]))
                for index in range(len(REWARDS))
            ])
            # Native buffer is float32; the reference sum uses float64.
            np.testing.assert_allclose(result["native_returns"], monte_carlo, rtol=1e-6, atol=1e-7)
            np.testing.assert_allclose(result["native_advantages"], monte_carlo - VALUES, rtol=1e-6, atol=1e-7)
            self.assertEqual(result["effective_PPO_optimizer_samples"], 0)


if __name__ == "__main__":
    unittest.main()
