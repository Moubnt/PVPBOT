from dataclasses import replace
import unittest

from pvpbot2.lifecycle import BaselineProof, LifecycleError, Phase, RoundLifecycle, TerminalReceipt


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


class LifecycleBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.life = RoundLifecycle(run_id="test", nodes=("learner", "peer"),
                                   config_id="pool-config", policy_version="p0", clock=self.clock)

    def identity(self, node, round_id=None):
        return dict(run_id="test", round_id=self.life.round_id if round_id is None else round_id,
                    node_id=node)

    def prepare(self):
        for node in self.life.nodes:
            self.life.acknowledge_release(inputs_disabled=True, held_keys=(), **self.identity(node))
        for node in self.life.nodes:
            self.life.acknowledge_prepared(death_complete=True, correct_lock=True,
                                            valid_pair=True, **self.identity(node))

    def prove_e3(self, node):
        return self.life.acknowledge_e3(proof_id=f"{self.life.round_id}:{node}:e3",
                                       completed_slots=(1, 2, 3), animation_id=50180,
                                       cycle_complete=True, **self.identity(node))

    def baseline(self, node):
        # IDs deliberately differ between clients; these are process-local addresses.
        return BaselineProof(f"obs:{self.life.round_id}:{node}:{self.clock()}", "pool-config",
                             f"{node}:self", f"{node}:enemy", 100, 100, 100, 100,
                             True, True, True, True, 0.01)

    def prove_baselines(self):
        for node in self.life.nodes:
            self.life.acknowledge_baseline(self.baseline(node), **self.identity(node))

    def start_initial(self):
        self.prepare()
        self.prove_baselines()
        self.life.start_round()
        self.life.drain_commands()

    def terminal(self):
        receipt = TerminalReceipt("transition:terminal", "obs:zero-hp", "death", -23.0,
                                  ("learner", "peer"))
        self.life.close_round(receipt, run_id="test", round_id=self.life.round_id)
        return receipt

    def test_final_damage_precedes_release_and_simultaneous_death_is_one_reset(self):
        self.start_initial()
        receipt = self.terminal()
        self.assertFalse(self.life.close_round(receipt, run_id="test", round_id=1))
        terminal = [event for event in self.life.events if event["event"] == "terminal_recorded"]
        self.assertEqual(len(terminal), 1)
        self.assertEqual(terminal[0]["receipt"]["reward"], -23.0)
        self.assertLess(self.life.events.index(terminal[0]), len(self.life.events) - 1)
        self.assertEqual([item["command"] for item in self.life.drain_commands()],
                         ["stop_and_release", "stop_and_release"])
        self.prepare()
        self.prove_e3("learner")
        with self.assertRaises(LifecycleError):
            self.life.start_round()
        self.prove_e3("peer")
        self.prove_baselines()
        self.assertEqual(self.life.start_round(), 2)
        self.assertEqual(self.clock(), 0.0)  # evidence completion has no added timer gate

    def test_missed_visual_peer_e3_never_reissues_consumables(self):
        self.start_initial()
        self.terminal()
        self.prepare()
        commands = self.life.drain_commands()
        self.assertEqual(sum(c["command"] == "use_reset_items" for c in commands), 2)
        self.prove_e3("learner")
        self.assertFalse(self.prove_e3("learner"))
        self.prove_e3("peer")
        self.assertFalse(self.prove_e3("learner"))
        self.assertNotIn("use_reset_items", [c["command"] for c in self.life.drain_commands()])

    def test_optimizer_barrier_requires_new_post_update_observations(self):
        self.start_initial()
        receipt = TerminalReceipt("last", "dead", "death", -4, ("peer",))
        self.life.close_round(receipt, run_id="test", round_id=1, update_due=True)
        self.prepare()
        for node in self.life.nodes:
            self.prove_e3(node)
        self.prove_baselines()
        self.assertEqual(self.life.baselines, {})
        with self.assertRaises(LifecycleError):
            self.life.start_round()
        self.life.complete_update("p1")
        with self.assertRaises(LifecycleError):
            self.life.start_round()
        self.prove_baselines()
        self.life.start_round()
        self.assertEqual(self.life.policy_version, "p1")

    def test_stale_proof_cannot_release_next_round(self):
        self.start_initial()
        self.terminal()
        self.prepare()
        for node in self.life.nodes:
            self.prove_e3(node)
        self.prove_baselines()
        self.life.start_round()
        receipt = TerminalReceipt("last:2", "dead:2", "death", -7, ("learner",))
        self.life.close_round(receipt, run_id="test", round_id=2)
        self.assertFalse(self.life.acknowledge_release(inputs_disabled=True, held_keys=(),
                                                       **self.identity("learner", round_id=1)))
        self.assertEqual(self.life.released, set())

    def test_one_missing_node_times_out_and_discards_queued_start_or_reset(self):
        self.life.acknowledge_release(inputs_disabled=True, held_keys=(), **self.identity("learner"))
        self.clock.now = 45.0
        with self.assertRaisesRegex(LifecycleError, "stopping_timeout"):
            self.life.check_timeout()
        self.assertEqual(self.life.phase, Phase.STOPPED)
        self.assertEqual([c["command"] for c in self.life.drain_commands()],
                         ["stop_and_release", "stop_and_release"])

    def test_old_or_invalid_baselines_cannot_start(self):
        self.prepare()
        self.prove_baselines()
        self.clock.now = 0.6
        with self.assertRaisesRegex(LifecycleError, "baselines_expired"):
            self.life.start_round()
        self.assertEqual(self.life.phase, Phase.BASELINE)
        bad = replace(self.baseline("learner"), self_hp=99)
        with self.assertRaisesRegex(LifecycleError, "invalid_baseline"):
            self.life.acknowledge_baseline(bad, **self.identity("learner"))
        self.assertEqual(self.life.phase, Phase.STOPPED)

    def test_external_interruption_preserves_last_trustworthy_receipt_and_stops(self):
        self.start_initial()
        receipt = TerminalReceipt("trusted-last", "trusted-obs", "external_interrupt", -5)
        self.life.close_round(receipt, run_id="test", round_id=1)
        self.assertEqual(self.life.phase, Phase.STOPPED)
        state = self.life.checkpoint_state()
        self.assertTrue(state["restart_requires_new_run_and_history"])
        self.assertEqual(state["terminal"]["kind"], "external_interrupt")

    def test_foreign_node_or_future_round_stops_pair(self):
        for identity in ({"run_id": "test", "round_id": 1, "node_id": "learner"},
                         {"run_id": "foreign", "round_id": 0, "node_id": "peer"}):
            self.setUp()
            with self.assertRaises(LifecycleError):
                self.life.acknowledge_release(inputs_disabled=True, held_keys=(), **identity)
            self.assertEqual(self.life.phase, Phase.STOPPED)


if __name__ == "__main__":
    unittest.main()
