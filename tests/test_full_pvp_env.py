"""D backend using only fixture HP streams, fake controllers and fake RPC."""
from concurrent.futures import Future
from copy import deepcopy
from pathlib import Path
import json
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np

from pvpbot2.boundary_ppo import ExternalInterruption
from pvpbot2.frame_data import FrameData
from pvpbot2.full_pvp_env import FullPVPBackend, IDLE, DEATH
from pvpbot2.hp_micro import HPHistory
from tests.test_trajectory_micro import sample


def rows(changes=None, *, enemy_death=1, self_death=None, count=15):
    history = HPHistory()
    hp = [100, 14]
    for n in range(count * 10 + 5):
        hp = list((changes or {}).get(n, hp))
        at = n * .005
        history.append(dict(sequence=n, at=at, slots=[dict(hp=hp[i], max_hp=100,
            identity=11 + i, valid=True, read_at=at - .0001) for i in (0, 1)]))
    result = []
    for n in range(count):
        at = .011 + n * .05
        row = sample(history, at, None if n == 0 else at - .05, number=n)
        row["input"] = dict(enabled=True, held=[], pending={})
        for i, slot in enumerate(row["slots"]):
            first = self_death if i == 0 else enemy_death
            dying = first is not None and first <= n < first + 4
            phase = min(.195, .05 * (n - first + 1)) if dying else .03
            identifier = DEATH if dying else IDLE
            slot.update(animation_internal_id=identifier, animation_a=identifier, animation_b=identifier,
                animation_clock_observed=True, animation_elapsed_seconds=phase,
                animation_duration_seconds=.2 if dying else 10., animation_speed=1.,
                stamina_raw=100, max_stamina=100, position_x=float(i), position_y=0., position_z=0.,
                facing_x=1. if i == 0 else -1., facing_z=0.)
            slot.update(lock_target_observed=True, locked=True, lock_target_handle=12-i)
        result.append(row)
    return result


def own_action_row(row, animation_id, phase, *, duration=3.):
    """A reliable self-clock fixture at this row's exact source timestamp."""
    result = deepcopy(row)
    slot = result["slots"][0]
    slot.update(animation_internal_id=animation_id, animation_a=animation_id, animation_b=animation_id,
                animation_clock_observed=True, animation_clock_status="observed",
                animation_elapsed_seconds=float(phase), animation_duration_seconds=float(duration),
                animation_speed=1., sample_ended=result["read_ended"], read_errors={})
    return result


class FakeRuntime:
    def __init__(self):
        self.state = dict(enabled=True, held=[], pending={})
        self.submissions = []
        self.fault_reason = None

    def snapshot(self):
        return deepcopy(self.state)

    def submit(self, request):
        if not self.state["enabled"]:
            raise AssertionError("disabled runtime must never receive submit")
        self.submissions.append(request)


class FakeLocal:
    def __init__(self, source):
        self.runtime = FakeRuntime()
        self.row, self.remaining = source[0], iter(source[1:])
        self.death_seen = set()
        self.strict_reads = []
        self.quiesces = []
        self.stop_reason = None

    def tick(self, *, strict=False):
        self.strict_reads.append(strict)
        self.row = deepcopy(next(self.remaining))
        self.row["input"] = self.runtime.snapshot()
        return self.row

    def quiesce_inputs(self, reason):
        self.runtime.state.update(enabled=False, held=[], pending={})
        result = dict(at=self.row["read_ended"] + .001, proof_id="local_release:" + str(self.row["sequence"]),
            inputs_quiet=True, runtime=self.runtime.snapshot(), os_keys=[],
            maintenance_inputs_permitted=False, maintenance_held={})
        self.quiesces.append(result)
        return result

    def pause(self):
        self.runtime.state["enabled"] = False

    def resume(self):
        self.runtime.state["enabled"] = True

    def stop(self, reason):
        self.stop_reason = reason
        self.pause()


class FakePartner:
    def __init__(self, local):
        self.local = local
        self.round = 1
        self.seq = 3
        self.latest = None
        self.last_received_at = None
        self.condition = threading.Condition()
        self.renewer = None
        self.commands = []
        self.future = Future()
        self.published = False

    def check(self):
        pass

    def command_async(self, mode, args=None):
        self.commands.append((mode, args))
        self.seq += 1
        return self.future

    def written(self):
        self.future.set_result(self.seq)

    def publish(self, at, dead=(1,), **overrides):
        self.latest = dict(run_id="fixture", round_id=1, node_id="partner", last_processed_seq=self.seq,
            phase="death_draining", require_terminal_receipt=True, inputs_disabled=True,
            maintenance_disabled=True, death_complete=True, runtime=dict(enabled=False, held=[], pending={}),
            os_keys=[], drain_proof_id="peer_release", terminal=dict(kind="death", dead_slots=[1 - i for i in dead]),
            drain=dict(run_id="fixture", round_id=1, node_id="partner", proof_id="peer_release",
                       observation_sequence=100, queue_cancellation="runtime.pause_policy_completed"),
            latest_observation_sequence=200, latest_observation=dict(sequence=200, read_ended=888.01,
                slots=[dict(valid=True, sample_ended=888.009, animation_clock_observed=True,
                    animation_internal_id=IDLE, animation_elapsed_seconds=.3, animation_duration_seconds=1.,
                    animation_a=IDLE, animation_b=IDLE) for _ in range(2)]),
            updated_monotonic=888.02)
        self.latest.update(overrides)
        self.last_received_at = at

    def command(self, mode, args=None, **kwargs):
        self.commands.append((mode, args))
        self.seq += 1
        if mode != "close_round":
            raise AssertionError(mode)
        self.latest.update(phase="terminal", last_processed_seq=self.seq, final_receipt_id=args["receipt_id"])
        return self.seq

    def reached(self, seq, phases):
        return self.latest["last_processed_seq"] >= seq and self.latest["phase"] in phases


class FullPVPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames = FrameData.load()

    def backend(self, source=None, **kwargs):
        # Historical lifecycle fixtures exercise their original unrestricted
        # action set; the new user A/B rule has separate integration coverage.
        kwargs.setdefault("roll_attack_animation_gate", False)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        with patch("pvpbot2.live_env.FrameData.load", return_value=self.frames):
            backend = FullPVPBackend(Path(__file__).resolve().parents[1], temp.name, "fixture", capture=False, **kwargs)
        source = source or rows({5: (100, 0), 6: (100, 100)})
        backend.local = FakeLocal(source)
        backend.partner = FakePartner(backend.local)
        backend.episode_id = "fixture:D_pvp:1"
        backend.policy_version = "frozen"
        backend.episode = 1
        backend.active = backend.started = True
        backend.first_at, backend.deadline = source[0]["read_ended"], 180.
        backend.ledger.begin_episode(backend._combat_frame(source[0]), policy_version="frozen")
        backend.current = backend._frame(source[0])
        backend._start_pump = lambda: backend.emit("fake_pump_started")
        backend.episode_stats = dict(roll_requests=0, light_requests=0, controllable_steps=0, drain_steps=0,
            controllable_tactic_decisions=0, cancelled_sampled_actions=0, damage_taken=0., damage_dealt=0.)
        return backend

    def step(self, backend, chosen=(0, 0, 0), *, mask=None, logp=None):
        mask = backend.action_masks() if mask is None else mask
        logp = (0. if mask.sum() == 3 else -.7) if logp is None else logp
        backend.record_policy_sample(np.array(chosen), logp, .2, mask, "frozen", backend.current.sampled_at + .001)
        return backend.step(np.array(chosen))

    def test_stop_diagnostic_failure_still_releases_and_revokes(self):
        from types import SimpleNamespace
        backend = self.backend()
        stopped = threading.Event()
        backend.partner.renewer = SimpleNamespace(stop_event=stopped)
        with patch.object(backend, "_stop_diagnostics", side_effect=OSError("journal failed")):
            with self.assertRaisesRegex(OSError, "journal failed"):
                backend.stop("fixture_io_fault")
        self.assertFalse(backend.local.runtime.state["enabled"])
        self.assertEqual(backend.local.stop_reason, "fixture_io_fault")
        self.assertTrue(stopped.is_set())

    def test_timing_focus_same_scope_and_actor_with_private_bag_metadata(self):
        from pvpbot2 import full_pvp_env as env
        from pvpbot2.frozen_opponents import FrozenOpponent
        from pvpbot2.reactive_assets import CODE_PATHS

        source = rows(enemy_death=None)
        options = dict(control_profile="roll_defense", movement_decision_seconds=.25,
                       sprint_decision_seconds=1.2, roll_attack_animation_gate=True, start_protocol="armed_commit_v2")
        original = self.backend(deepcopy(source), opponent_styles=("close_mixed_attacks",), **options)
        timing = self.backend(deepcopy(source), opponent_styles=("close_mixed_timing_focus_v1",), **options)
        self.assertEqual(timing.current.observation.shape, (7926,))
        np.testing.assert_array_equal(original.current.observation, timing.current.observation)
        np.testing.assert_array_equal(original.action_masks(), timing.action_masks())

        paper = FrozenOpponent("close_mixed_timing_focus_v1", self.frames)
        paper.reset(91017, 0.)
        paper._close_take_family()
        decorated = deepcopy(source[1])
        decorated["frozen_metadata"] = paper.private_metadata()
        decorated["slots"][1]["future_plan"] = {"bag": paper._close_bag, "seed": 91017}
        np.testing.assert_array_equal(original._frame(source[1]).observation, timing._frame(decorated).observation)
        np.testing.assert_array_equal(original.action_masks(), timing.action_masks())

        certificate = json.loads((timing.root / env.SCOPE_EVIDENCE).read_text(encoding="utf-8"))
        timing.game_semantics = dict(verified=True, profile_sha256=certificate["game_profile_sha256"])
        timing._verify_scope_configuration()
        self.assertIsNone(timing._scope_reason(27032400))
        self.assertIsNone(timing._scope_reason(10320011))  # v20 per-ID mechanical certificate
        self.assertIsNotNone(timing._scope_reason(10320099))
        timing.game_semantics["profile_sha256"] = "wrong-profile"
        with self.assertRaisesRegex(ExternalInterruption, "D_finite_scope_configuration_mismatch"):
            timing._verify_scope_configuration()
        self.assertIn("pvpbot2/frozen_opponents.py", CODE_PATHS)

    def test_f12_current_mod_scope_matches_certificate_and_preserves_unknowns(self):
        from pvpbot2 import full_pvp_env as env
        from scripts import game_worker
        backend = self.backend(opponent_styles=("twohand_greatsword_mobile_v1",),
                               control_profile="joint_defense", start_protocol="armed_commit_v2",
                               movement_decision_seconds=.15, sprint_decision_seconds=1.4)
        certificate = json.loads((backend.root / env.SCOPE_EVIDENCE).read_text(encoding="utf-8"))
        backend.game_semantics = dict(verified=True, profile_sha256=certificate["game_profile_sha256"])
        backend._verify_scope_configuration()
        for identity in (12000000, 12020210, 26032000, 136032500, 136032505, 12390300, 12027010, 26033900, 12390000, 12390001, 12390303, 12390500):
            self.assertIsNone(backend._scope_reason(identity), identity)
        self.assertNotIn(12027010, env.PUBLIC_HIATUS_SCOPE_IDS)
        self.assertNotIn(12027010, env.MOVEMENT_IDS)
        self.assertNotIn(26033900, env.PUBLIC_HIATUS_SCOPE_IDS)
        self.assertNotIn(12390000, env.PUBLIC_HIATUS_SCOPE_IDS)
        self.assertNotIn(12390001, env.FINAL_QUIET_POSE_IDS)
        for identity in (12202000, 12027000, 12000001):
            self.assertIsNotNone(backend._scope_reason(identity), identity)
        self.assertEqual(env.STANDING_IDLE_IDS, game_worker.STANDING_IDLE_IDS)
        self.assertEqual(env.FINAL_QUIET_POSE_IDS, game_worker.FINAL_QUIET_POSE_IDS)
        self.assertEqual(env.FINAL_QUIET_POSE_VERSION, game_worker.FINAL_QUIET_POSE_VERSION)
        self.assertEqual(backend.current.observation.shape, (7926,))

    def test_backstep_only_keeps_observation_mask_and_finite_scope(self):
        from pvpbot2.frozen_opponents import FrozenOpponent
        from pvpbot2 import full_pvp_env as env
        source = rows(enemy_death=None)
        options = dict(control_profile="roll_defense", movement_decision_seconds=.25,
                       sprint_decision_seconds=1.2, roll_attack_animation_gate=True, start_protocol="armed_commit_v2")
        original = self.backend(deepcopy(source), opponent_styles=("close_mixed_attacks",), **options)
        only = self.backend(deepcopy(source), opponent_styles=("close_backstep_r1_only_v1",), **options)
        self.assertEqual(only.current.observation.shape, (7926,))
        np.testing.assert_array_equal(original.current.observation, only.current.observation)
        np.testing.assert_array_equal(original.action_masks(), only.action_masks())
        paper = FrozenOpponent("close_backstep_r1_only_v1", self.frames)
        paper.reset(91017, 0.)
        decorated = deepcopy(source[1])
        decorated["frozen_metadata"] = paper.private_metadata()
        decorated["slots"][1]["future_plan"] = {"bag": ["backstep_r1"] * 4 + ["blank"], "seed": 91017}
        np.testing.assert_array_equal(original._frame(source[1]).observation, only._frame(decorated).observation)
        certificate = json.loads((only.root / env.SCOPE_EVIDENCE).read_text(encoding="utf-8"))
        only.game_semantics = dict(verified=True, profile_sha256=certificate["game_profile_sha256"])
        only._verify_scope_configuration()
        self.assertIsNone(only._scope_reason(27032400))
        self.assertIsNone(only._scope_reason(10320011))  # human name unknown, graph verified
        self.assertIsNotNone(only._scope_reason(10320099))
        only.game_semantics["profile_sha256"] = "wrong-profile"
        with self.assertRaisesRegex(ExternalInterruption, "D_finite_scope_configuration_mismatch"):
            only._verify_scope_configuration()

    def test_mixed_hands_v2_keeps_7926_observation_and_9_3_4_action_layout(self):
        source = rows(enemy_death=None)
        options = dict(control_profile="roll_defense", movement_decision_seconds=.25,
                       sprint_decision_seconds=1.2, roll_attack_animation_gate=True, start_protocol="armed_commit_v2")
        v1 = self.backend(deepcopy(source), opponent_styles=("close_mixed_hands_v1",), **options)
        v2 = self.backend(deepcopy(source), opponent_styles=("close_mixed_hands_v2",), **options)
        self.assertEqual(v2.current.observation.shape, (7926,))
        np.testing.assert_array_equal(v1.current.observation, v2.current.observation)
        np.testing.assert_array_equal(v1.action_masks(), v2.action_masks())
        self.assertEqual(v2.action_space.nvec.tolist(), [9, 3, 4])

    def test_stop_light_commitment_mask_is_saved_with_sample_and_tactic_reopens_after_press(self):
        backend = self.backend(rows(enemy_death=None), control_profile="joint_defense",
                               start_protocol="armed_commit_v2")
        ordinary_tactics = backend.action_masks()[12:].copy()
        backend.local.runtime.state['stop_light_commitment'] = dict(request_id='selected-light', stage='waiting')
        waiting = backend.action_masks()
        self.assertEqual(np.flatnonzero(waiting[:9]).tolist(), [0])
        self.assertEqual(np.flatnonzero(waiting[9:12]).tolist(), [0])
        self.assertEqual(np.flatnonzero(waiting[12:]).tolist(), [0])
        backend.record_policy_sample(np.array((0, 0, 0)), 0., .2, waiting,
                                     "frozen", backend.current.sampled_at + .001)
        np.testing.assert_array_equal(backend.sample.actual_mask, waiting)
        backend.local.runtime.state['stop_light_commitment']['stage'] = 'fired'
        fired = backend.action_masks()
        self.assertEqual(np.flatnonzero(fired[:9]).tolist(), [0])
        self.assertEqual(np.flatnonzero(fired[9:12]).tolist(), [0])
        np.testing.assert_array_equal(fired[12:], ordinary_tactics)

    def test_append_schema_and_only_mechanical_masks_without_candidate_restriction(self):
        backend = self.backend(rows(enemy_death=None))
        self.assertEqual(backend.current.observation.shape, (7922,))
        np.testing.assert_array_equal(backend.current.observation[-4:], [0, 0, 0, 0])
        self.assertEqual(backend.fixed_normalization()["schema"]["prefix_dimension"], 7918)
        self.assertEqual(backend.fixed_normalization()["roll_semantics"],
                         "A: fixed forward pulse; independent direction masked None")
        mask = backend.action_masks()
        self.assertEqual(np.flatnonzero(mask).tolist(), list(range(10)) + [12, 13, 14])
        backend.local.runtime.state["pending"] = {"space": {}, "light": {}}
        self.assertEqual(np.flatnonzero(backend.action_masks()).tolist(), list(range(10)) + [12])

    def test_roll_none_keeps_A_mapping_but_explicit_direction_is_preserved(self):
        backend = self.backend(rows(enemy_death=None))
        with patch("pvpbot2.full_pvp_env.time.perf_counter", return_value=.012):
            self.step(backend, (0, 0, 1))
        with patch("pvpbot2.full_pvp_env.time.perf_counter", return_value=.12):
            self.step(backend, (4, 0, 1))
        self.assertEqual([r.direction for r in backend.local.runtime.submissions], [1, 4])
        self.assertEqual([t.action.sampled_action for t in backend.ledger.transitions], [(0, 0, 1), (4, 0, 1)])

    def test_short_roll_primitive_keeps_none_reward_and_direction_override(self):
        backend = self.backend(rows(enemy_death=None))
        with patch("pvpbot2.full_pvp_env.time.perf_counter", return_value=.012):
            self.step(backend, (0, 0, 1))
        with patch("pvpbot2.full_pvp_env.time.perf_counter", return_value=.062):
            self.assertFalse(backend.action_masks()[13])
            self.assertTrue(backend.action_masks()[12])
            self.assertTrue(backend.action_masks()[14])
            self.step(backend, (0, 0, 0))
        self.assertEqual([r.direction for r in backend.local.runtime.submissions], [1, 1])
        self.assertEqual(backend.ledger.transitions[-1].action.sampled_action, (0, 0, 0))
        self.assertFalse(backend.ledger.transitions[-1].action.actual_mask[13])
        with patch("pvpbot2.full_pvp_env.time.perf_counter", return_value=.09):
            self.step(backend, (4, 0, 0))
            self.assertTrue(backend.action_masks()[13])
        self.assertEqual(backend.local.runtime.submissions[-1].direction, 4)
        self.assertIsNone(backend.roll_primitive.snapshot()["deadline"])

    def test_death_drain_clears_short_roll_direction_ownership(self):
        backend = self.backend()
        with patch("pvpbot2.full_pvp_env.time.perf_counter", return_value=.012):
            self.step(backend, (0, 0, 1))
        self.assertTrue(backend._tail_active)
        self.assertIsNone(backend.roll_primitive.snapshot()["deadline"])
        self.assertEqual(backend.action_masks().sum(), 3)

    def test_default_finite_defense_tail_still_forces_unique_none(self):
        backend = self.backend(rows(enemy_death=None), control_profile="roll_defense",
                               start_protocol="armed_commit_v2", defense_seconds=3.)
        backend.first_at = -3.
        captured = []
        original_build = backend.observer.build

        def build(*args, **kwargs):
            captured.append(kwargs["control"].control_available)
            return original_build(*args, **kwargs)

        backend.observer.build = build
        self.step(backend)
        self.assertTrue(backend._tail_active)
        self.assertFalse(backend._alive_settlement_privilege)
        self.assertEqual(len(backend.local.quiesces), 1)
        self.assertEqual(np.flatnonzero(backend.action_masks()).tolist(), [0, 9, 12])
        self.assertFalse(captured[-1])
        self.assertEqual(float(backend.current.observation[-2]), 1.)

    def test_alive_finite_defense_tail_allows_only_none_or_roll(self):
        backend = self.backend(rows(enemy_death=None), control_profile="roll_defense",
                               start_protocol="armed_commit_v2", defense_seconds=3.,
                               defense_live_settlement=True)
        backend.first_at = -3.
        captured = []
        original_build = backend.observer.build

        def build(*args, **kwargs):
            captured.append(kwargs["control"].control_available)
            return original_build(*args, **kwargs)

        backend.observer.build = build
        self.step(backend)
        self.assertTrue(backend._can_control_in_tail())
        self.assertEqual(backend.local.quiesces, [])
        self.assertEqual(np.flatnonzero(backend.action_masks()).tolist(), [0, 9, 12, 13])
        self.assertTrue(captured[-1])
        self.assertEqual(float(backend.current.observation[-2]), 0.)
        self.step(backend, (0, 0, 1))
        self.assertEqual(backend.local.runtime.submissions[-1].tactic, 1)
        self.assertEqual(backend.episode_stats["post_horizon_defense_steps"], 1)
        self.assertEqual(backend.episode_stats["drain_steps"], 0)

    def test_mobile_alive_tail_keeps_movement_but_never_opens_light(self):
        backend = self.backend(rows(enemy_death=None), control_profile="joint_defense",
                               start_protocol="armed_commit_v2", defense_seconds=3.,
                               defense_live_settlement=True)
        backend.first_at = -3.
        self.step(backend)
        self.assertTrue(backend._can_control_in_tail())
        mask = backend.action_masks()
        self.assertTrue(mask[:14].all())
        self.assertFalse(mask[14:].any())
        self.step(backend, (4, 1, 0))
        self.assertEqual(backend.local.runtime.submissions[-1].direction, 4)
        backend._begin_drain("partner_notice")
        self.assertFalse(backend._can_control_in_tail())
        self.assertEqual(np.flatnonzero(backend.action_masks()).tolist(), [0, 9, 12])

    def test_mobile_tail_releases_after_enemy_clear_then_requires_full_receipt(self):
        source = rows(enemy_death=None)
        source[2]["slots"][0].update(animation_a=10020010, animation_b=10020010,
                                    animation_internal_id=10020010)
        backend = self.backend(source, control_profile="joint_defense",
                               start_protocol="armed_commit_v2", defense_seconds=3.,
                               defense_live_settlement=True)
        backend.first_at = -3.
        self.step(backend)
        backend.partner.written()
        backend.partner.publish(backend.local.row["read_ended"] - .001, dead=(), boundary_complete=False,
                                terminal=dict(kind="time_limit", dead_slots=[]))
        remote_self = backend.partner.latest["latest_observation"]["slots"][1]
        remote_self.update(animation_a=10020010, animation_b=10020010, animation_internal_id=10020010)
        result = self.step(backend, (4, 1, 0))
        self.assertFalse(result.boundary_closed)
        self.assertFalse(backend._can_control_in_tail())
        self.assertEqual(len(backend.local.quiesces), 1)
        # An idle local row alone still cannot manufacture a final receipt.
        self.assertFalse(self.step(backend).boundary_closed)
        backend.partner.publish(backend.local.row["read_ended"] - .001, dead=(), boundary_complete=True,
                                terminal=dict(kind="time_limit", dead_slots=[]))
        self.assertTrue(self.step(backend).boundary_closed)

    def test_timing_mask_uses_exact_source_and_records_original_sample(self):
        source = rows(enemy_death=None)
        source[0]["slots"][0].update(animation_elapsed_seconds=.2)
        source[0]["slots"][1].update(animation_a=136030505, animation_b=136030505,
            animation_internal_id=136030505, animation_elapsed_seconds=.32, animation_duration_seconds=2.)
        backend = self.backend(source, control_profile="joint_defense",
            start_protocol="armed_commit_v2", roll_timing_gate=True)
        self.assertTrue(backend.action_masks()[13])
        # A newer sampler row is not the policy source.
        backend.local.row = source[1]
        self.assertTrue(backend.action_masks()[13])
        mask = backend.action_masks()
        backend.record_policy_sample(np.array((4, 0, 1)), -.7, .2, mask, "frozen", backend.current.sampled_at+.001)
        self.assertEqual(backend.sample.sampled_action, (4, 0, 1))
        self.assertTrue(backend.sample.actual_mask[13])
        backend.current = backend._frame(source[1])
        self.assertFalse(backend.action_masks()[13])

    def test_sprint_turn_guard_masks_exact_source_preserves_roll_and_three_neutral_frames(self):
        source = rows(enemy_death=None)
        source[0]["input"]["held"] = ["s", "space"]
        backend = self.backend(source, control_profile="joint_defense",
            start_protocol="armed_commit_v2", movement_decision_seconds=.05,
            sprint_decision_seconds=1.4, sprint_cadence_mode="hold_dwell", sprint_turn_guard=True)
        mask = backend.action_masks()
        self.assertEqual(np.flatnonzero(mask[:9]).tolist(), [0, 3, 6, 7])
        self.assertTrue(mask[13])
        self.assertFalse(mask[14:].any())
        backend.local.row = deepcopy(source[1])
        backend.local.row["input"]["held"] = ["w", "space"]
        np.testing.assert_array_equal(mask, backend.action_masks())
        backend.record_policy_sample(np.array((6, 0, 1)), -.7, .2, mask,
                                     "frozen", backend.current.sampled_at + .001)
        self.assertEqual(backend.sample.sampled_action, (6, 0, 1))
        for n in range(1, 4):
            row = deepcopy(source[n])
            row["input"]["held"] = ["space"]
            backend.current = backend._frame(row)
            backend.local.row = row
            neutral_mask = backend.action_masks()
            self.assertEqual(bool(neutral_mask[1]), n == 3)
            self.assertTrue(neutral_mask[13])
        backend._clear_round_state()
        self.assertIsNone(backend.sprint_turn_guard.proof()["reference_direction"])

    def test_guarded_slower_direction_cadence_keeps_tactics_open_and_none_releases(self):
        source = rows(enemy_death=None)
        source[0]["input"]["held"] = ["s", "space"]
        backend = self.backend(source, control_profile="joint_defense",
            start_protocol="armed_commit_v2", movement_decision_seconds=.15,
            sprint_decision_seconds=1.4, sprint_cadence_mode="hold_dwell",
            sprint_turn_guard=True, sprint_guarded_neutral_roll=True)
        self.assertFalse(backend.cadence.direction_each_step)
        t0 = backend.current.sampled_at
        backend.cadence.consume((3, 0, 0), t0)
        for n in (1, 2):
            row = deepcopy(source[n])
            row["input"]["held"] = ["s", "space"]
            backend.current = backend._frame(row)
            backend.local.row = row
            mask = backend.action_masks()
            self.assertEqual(np.flatnonzero(mask[:9]).tolist(), [3])
            self.assertTrue(mask[13])
            backend.cadence.consume((3, 0, 0), backend.current.sampled_at)
        row = deepcopy(source[3])
        row["input"]["held"] = ["s", "space"]
        backend.current = backend._frame(row)
        backend.local.row = row
        self.assertEqual(np.flatnonzero(backend.action_masks()[:9]).tolist(), [0, 3, 6, 7])
        backend.cadence.consume((0, 0, 0), backend.current.sampled_at)
        row = deepcopy(source[4])
        row["input"]["held"] = ["space"]
        backend.current = backend._frame(row)
        backend.local.row = row
        self.assertEqual(np.flatnonzero(backend.action_masks()[:9]).tolist(), [0])
        self.assertTrue(backend.action_masks()[13])
        self.assertEqual(backend.roll_primitive.resolve(0, 0, now=t0 + .2).direction, 0)

    def test_guarded_neutral_roll_submits_source_heading_without_relabeling_policy_sample(self):
        for direction, held in ((3,["s","space"]),(6,["s","a","space"])):
            source = rows(enemy_death=None)
            source[0]["input"]["held"] = held
            backend = self.backend(source, control_profile="joint_defense",
                start_protocol="armed_commit_v2", sprint_turn_guard=True, sprint_guarded_neutral_roll=True)
            backend.local.runtime.state["held"] = held
            self.step(backend, (0,0,1))
            self.assertEqual(backend.local.runtime.submissions[-1].direction,direction)
            self.assertEqual(backend.ledger.transitions[-1].action.sampled_action,(0,0,1))
            self.assertEqual(backend.ledger.transitions[-1].action.log_probability,-.7)

    def test_explicit_remote_bullet_receipt_survives_animation_end_but_not_mechanical_pending(self):
        # Explicit fixture override; this ID is NOT asserted to be ranged in the game.
        source = rows(enemy_death=None, count=28)
        source[0]["slots"][1].update(animation_a=254030210, animation_b=254030210,
            animation_internal_id=254030210, animation_elapsed_seconds=.65, animation_duration_seconds=2.)
        backend = self.backend(source, control_profile="joint_defense",
            start_protocol="armed_commit_v2", roll_attack_animation_gate=True, roll_timing_gate=True,
            roll_timing_config={"remote_bullet_coverages": [{"animation_id":254030210,"post_spawn_coverage_s":1.}]})
        self.assertTrue(backend._remote_bullet_proof["allowed"])
        backend.current = backend._frame(source[1])
        backend.local.row = source[1]
        self.assertFalse(backend._roll_attack_animation_allowed())
        self.assertTrue(backend.action_masks()[13])
        backend.local.runtime.state["pending"] = {"space":"existing"}
        self.assertFalse(backend.action_masks()[13])
        backend.local.runtime.state["pending"] = {}
        for row in source[2:23]:
            backend.current = backend._frame(row)
        self.assertFalse(backend.action_masks()[13])
        backend._clear_round_state()
        self.assertIsNone(backend._remote_bullet_proof)

    def test_alive_finite_defense_scope_gap_stops_after_record_without_live_tail(self):
        backend = self.backend(rows(enemy_death=None), control_profile="roll_defense",
                               start_protocol="armed_commit_v2", defense_seconds=3.,
                               defense_live_settlement=True)
        backend.first_at = -3.
        backend._coverage_gaps["fixture:unknown_attack"] = dict(
            key="fixture:unknown_attack", reason="unreviewed_attack_scope")

        with self.assertRaisesRegex(ExternalInterruption, "D_alive_settlement_coverage_incomplete"):
            self.step(backend)

        # The horizon interval remains a real, continuous policy transition;
        # only its impossible terminal proof is interrupted.
        self.assertEqual(len(backend.ledger.transitions), 1)
        self.assertEqual(backend.ledger.transitions[0].action.sampled_action, (0, 0, 0))
        self.assertFalse(backend._tail_active)
        self.assertEqual(backend.partner.commands, [])
        self.assertEqual(backend.local.stop_reason, "D_step_interrupted")
        self.assertFalse(backend.local.runtime.snapshot()["enabled"])
        self.assertTrue(any(event["event"] == "alive_defense_settlement_scope_incomplete"
                            for event in backend.events))

    def test_alive_finite_defense_horizon_pending_clock_hole_resolves_then_closes(self):
        source = rows(enemy_death=None, count=6)
        # The time-limit row has no internal clock but retains reviewed public
        # A/B and complete HP. The next reliable row must get the existing
        # strict single-hole resolution opportunity.
        source[1]["slots"][1].update(animation_clock_observed=False, animation_internal_id=None,
                                      animation_elapsed_seconds=None, animation_duration_seconds=None,
                                      animation_a=27035000, animation_b=27035000)
        backend = self.backend(source, control_profile="roll_defense",
                               start_protocol="armed_commit_v2", defense_seconds=3.,
                               defense_live_settlement=True)
        backend._observe_coverage(source[0])
        backend.first_at = -3.

        first = self.step(backend)
        self.assertFalse(first.boundary_closed)
        self.assertTrue(backend._can_control_in_tail())
        self.assertTrue(backend._coverage_gaps)
        self.assertEqual(next(iter(backend._coverage_gaps.values()))["reason"], "clock_scope_pending")

        backend.partner.written()
        backend.partner.publish(backend.local.row["read_ended"] - .001, dead=(), boundary_complete=True,
                                terminal=dict(kind="time_limit", dead_slots=[]))
        second = self.step(backend)
        self.assertFalse(second.boundary_closed)
        self.assertFalse(backend._coverage_gaps)
        self.assertFalse(backend._can_control_in_tail())
        self.assertEqual(len(backend.local.quiesces), 1)

        third = self.step(backend)
        self.assertTrue(third.boundary_closed)
        self.assertEqual(third.info["boundary_kind"], "time_limit")

    def test_alive_finite_defense_death_escalates_once_to_quiet_tail(self):
        backend = self.backend(rows({20: (0, 14)}, enemy_death=None, self_death=2), control_profile="roll_defense",
                               start_protocol="armed_commit_v2", defense_seconds=3.,
                               defense_live_settlement=True)
        backend.first_at = -3.
        self.step(backend)
        self.assertTrue(backend._can_control_in_tail())
        self.step(backend, (0, 0, 1))
        self.assertFalse(backend._can_control_in_tail())
        self.assertFalse(backend._alive_settlement_privilege)
        self.assertFalse(backend.local.runtime.state["enabled"])
        self.assertEqual(len(backend.local.quiesces), 1)
        self.assertIn(("self", "damage", 100, "combat"),
                      [(event.actor, event.kind, event.amount, event.scope)
                       for event in backend.ledger.transitions[-1].hp_events])
        backend._begin_drain("local_original_death")
        self.assertEqual(len(backend.local.quiesces), 1)
        self.assertEqual(np.flatnonzero(backend.action_masks()).tolist(), [0, 9, 12])

    def test_alive_finite_defense_peer_notice_cancels_racing_roll_once(self):
        backend = self.backend(rows(enemy_death=None), control_profile="roll_defense",
                               start_protocol="armed_commit_v2", defense_live_settlement=True)
        backend._begin_drain("time_limit")
        mask = backend.action_masks()
        backend.record_policy_sample(np.array([0, 0, 1]), -.7, .2, mask, "frozen", .012)
        backend.partner.publish(.013)
        backend.step(np.array([0, 0, 1]))
        self.assertFalse(backend._alive_settlement_privilege)
        self.assertEqual(len(backend.local.quiesces), 1)
        self.assertEqual(backend.local.runtime.submissions, [])
        self.assertEqual(backend.ledger.transitions[-1].action.log_probability, -.7)
        backend._begin_drain("partner_notice")
        self.assertEqual(len(backend.local.quiesces), 1)

    def test_alive_finite_defense_final_release_needs_a_new_quiet_os_proof(self):
        backend = self.backend(rows(enemy_death=None), control_profile="roll_defense",
                               start_protocol="armed_commit_v2", defense_live_settlement=True)
        backend._begin_drain("time_limit")
        backend.partner.written()
        backend.partner.publish(backend.local.row["read_ended"] - .001, dead=(), boundary_complete=True,
                                terminal=dict(kind="time_limit", dead_slots=[]))
        self.assertIsNone(backend._terminal_proof(backend.local.row,
                                                  backend._combat_frame(backend.local.row), (False, False)))
        self.assertFalse(backend._alive_settlement_privilege)
        self.assertEqual(len(backend.local.quiesces), 1)
        row = backend.local.tick(strict=True)
        backend.partner.publish(row["read_ended"] - .001, dead=(), boundary_complete=True,
                                terminal=dict(kind="time_limit", dead_slots=[]))
        backend._local_quiet["os_keys"] = ["w"]
        self.assertIsNone(backend._terminal_proof(row, backend._combat_frame(row), (False, False)))
        backend._local_quiet["os_keys"] = []
        self.assertIsNotNone(backend._terminal_proof(row, backend._combat_frame(row), (False, False)))

    def test_full_tactic_emission_drain_keeps_terminal_open_until_effect_clear(self):
        from types import SimpleNamespace
        backend = self.backend(rows(enemy_death=None), control_profile="roll_defense",
                               start_protocol="armed_commit_v2", defense_live_settlement=True)
        state = {'clear': False, 'remaining_game_s': .2}
        backend.full_tactic_manager = SimpleNamespace(config={'fixture_effect': True},
            emitted_effect_proof=lambda: dict(state))
        backend._begin_drain("time_limit")
        backend.partner.written()
        backend.partner.publish(backend.local.row['read_ended']-.001, dead=(), boundary_complete=True,
                                terminal=dict(kind='time_limit', dead_slots=[]))
        self.assertIsNone(backend._terminal_proof(backend.local.row,
            backend._combat_frame(backend.local.row), (False,False)))
        self.assertTrue(backend._alive_settlement_privilege)
        state.update(clear=True, remaining_game_s=0.)
        self.assertIsNone(backend._terminal_proof(backend.local.row,
            backend._combat_frame(backend.local.row), (False,False)))
        self.assertFalse(backend._alive_settlement_privilege)
        row=backend.local.tick(strict=True)
        backend.partner.publish(row['read_ended']-.001, dead=(), boundary_complete=True,
                                terminal=dict(kind='time_limit',dead_slots=[]))
        self.assertIsNotNone(backend._terminal_proof(row,backend._combat_frame(row),(False,False)))
        self.assertIn(':full_tactics:',backend.threat_coverage_id)

    def test_first_death_tail_damage_refilled_life_exclusion_then_receipt(self):
        source = rows({5: (100, 0), 6: (100, 100), 15: (60, 80)})
        backend = self.backend(source)
        first = self.step(backend, (0, 0, 2))
        self.assertFalse(first.terminated)
        self.assertAlmostEqual(first.reward, .14)
        self.assertEqual(backend.ledger.transitions[0].action.log_probability, -.7)
        self.assertEqual(backend.ledger.transitions[0].action.sampled_action, (0, 0, 2))
        backend.partner.written()
        second = self.step(backend)
        self.assertAlmostEqual(second.reward, -.4)
        self.assertEqual(backend.ledger.transitions[-1].hp_events[-1].scope, "post_terminal")
        for _ in range(3):
            self.assertFalse(self.step(backend).terminated)
        # File write completed long ago; without execution status no proof.
        self.assertFalse(backend.ledger.closed)
        backend.partner.publish(backend.current.sampled_at - .001)
        result = self.step(backend)
        if not result.terminated:
            result = self.step(backend)
        self.assertTrue(result.terminated)
        self.assertEqual(result.info["outcome"], "win")
        self.assertAlmostEqual(result.reward, .5)
        self.assertEqual(len(backend.local.runtime.submissions), 1)
        self.assertTrue(all(backend.local.strict_reads))
        self.assertEqual(backend.partner.commands[-1][0], "close_round")
        self.assertIsNotNone(backend._final_receipt_id)
        # After the peer acknowledgement the pump resumes before the paired
        # rollout is received and episode_closed is written to the journal.
        self.assertEqual([e["event"] for e in backend.events[-2:]],
                         ["fake_pump_started", "episode_closed"])
        self.assertEqual(backend.events[-1]["final_receipt_id"], backend._final_receipt_id)
        self.assertEqual(backend.episodes[0]["damage_taken"], 40.)
        self.assertEqual(backend.episodes[0]["damage_dealt"], 14.)
        self.assertEqual(sum(t.terminated for t in backend.ledger.transitions), 1)

    def test_hp_and_stumble_settles_HP_without_win_bonus(self):
        backend = self.backend(rows({5: (100, 0), 6: (100, 100), 15: (60, 80)}),
                               reward_objective="hp_and_stumble", turn_stumble_onset_cost=.1,
                               turn_stumble_animation_ids=(10026250,))
        self.assertAlmostEqual(self.step(backend, (0, 0, 2)).reward, .14)
        backend.partner.written()
        self.assertAlmostEqual(self.step(backend).reward, -.4)
        for _ in range(3):
            self.step(backend)
        backend.partner.publish(backend.current.sampled_at - .001)
        result = self.step(backend)
        if not result.terminated:
            result = self.step(backend)
        self.assertTrue(result.terminated)
        self.assertEqual(result.info["outcome"], "win")
        self.assertEqual(result.reward, 0.)
        cfg = backend.ledger.reward_config
        self.assertEqual((cfg.win_bonus, cfg.loss_bonus, cfg.simultaneous_death_bonus, cfg.roll_request_cost), (0., 0., 0., 0.))
        self.assertEqual(cfg.turn_stumble_onset_cost, .1)
        self.assertEqual(backend.episodes[0]["damage_dealt"], 14.)
        self.assertEqual(backend.episodes[0]["damage_taken"], 40.)

    def test_hp_objective_counts_attack_damage_in_finite_mobile_light_profile(self):
        backend = self.backend(control_profile="mobile_defense_light", start_protocol="armed_commit_v2",
                               reward_objective="hp_and_stumble")
        self.assertEqual(backend.ledger.reward_config.damage_dealt_weight, 1.)
        self.assertEqual(backend.public_configuration()["combat_reward"]["loss_bonus"], 0.)
        with self.assertRaisesRegex(ValueError, "excludes roll"):
            self.backend(reward_objective="hp_and_stumble", roll_request_cost=.005)

    def test_hp_stumble_roll_preserves_close_combat_HP_and_charges_only_original_Roll(self):
        source = rows({5:(80,4),15:(80,1)},enemy_death=None,count=5)
        backend = self.backend(source,control_profile="mobile_defense_light",start_protocol="armed_commit_v2",
            reward_objective="hp_and_stumble_roll",turn_stumble_onset_cost=.1,
            turn_stumble_animation_ids=(10026250,),roll_request_cost=.003)
        self.assertEqual(source[0]['slots'][1]['position_x']-source[0]['slots'][0]['position_x'],1.)
        self.assertAlmostEqual(self.step(backend,(0,0,1)).reward,.10-.20-.003)
        self.assertAlmostEqual(self.step(backend).reward,.03)  # real enemy HP loss remains positive during None
        self.assertEqual(self.step(backend).reward,0.)
        transitions=backend.ledger.transitions
        self.assertEqual([t.roll_request_cost_applied for t in transitions],[.003,0.,0.])
        self.assertEqual(backend.episode_stats['roll_request_cost_total'],.003)
        self.assertEqual(backend.episode_stats['damage_taken'],20.)
        self.assertEqual(backend.episode_stats['damage_dealt'],13.)
        cfg=backend.ledger.reward_config
        self.assertEqual((cfg.damage_dealt_weight,cfg.damage_taken_weight),(1.,1.))
        self.assertEqual((cfg.win_bonus,cfg.loss_bonus,cfg.simultaneous_death_bonus),(0.,0.,0.))
        self.assertEqual(cfg.turn_stumble_onset_cost,.1)
        public=backend.public_configuration()
        self.assertEqual(public['reward_objective'],'hp_and_stumble_roll')
        self.assertEqual(public['roll_request_preference']['coefficient'],.003)
        self.assertFalse(public['roll_request_preference']['distance_dependent'])

    def test_hp_stumble_roll_terminal_has_no_bonus_and_no_None_cost(self):
        backend = self.backend(rows({5:(100,0),6:(100,100),15:(60,80)}),
            reward_objective="hp_and_stumble_roll",roll_request_cost=.003,
            turn_stumble_onset_cost=.1,turn_stumble_animation_ids=(10026250,))
        self.assertAlmostEqual(self.step(backend,(0,0,1)).reward,.14-.003)
        backend.partner.written()
        self.assertAlmostEqual(self.step(backend).reward,-.4)
        for _ in range(3):self.step(backend)
        backend.partner.publish(backend.current.sampled_at-.001)
        result=self.step(backend)
        if not result.terminated:result=self.step(backend)
        self.assertTrue(result.terminated)
        self.assertEqual(result.info['outcome'],'win')
        self.assertEqual(result.reward,0.)
        self.assertEqual(backend.episodes[0]['roll_request_cost_total'],.003)
        self.assertEqual(backend.episodes[0]['damage_dealt'],14.)
        self.assertEqual(backend.episodes[0]['damage_taken'],40.)

    def test_hp_stumble_roll_keeps_stumble_and_Roll_costs_separate_and_once(self):
        source=rows(enemy_death=None,count=5)
        source[1]=own_action_row(source[1],10026250,.01,duration=1.)
        source[2]=own_action_row(source[2],10026250,.06,duration=1.)
        backend=self.backend(source,reward_objective="hp_and_stumble_roll",roll_request_cost=.003,
            turn_stumble_onset_cost=.1,turn_stumble_animation_ids=(10026250,))
        self.assertAlmostEqual(self.step(backend,(0,0,1)).reward,-.103)
        self.assertEqual(self.step(backend).reward,0.)
        first,second=backend.ledger.transitions
        self.assertEqual((first.turn_stumble_onset_cost_applied,first.roll_request_cost_applied),(.1,.003))
        self.assertEqual((second.turn_stumble_onset_cost_applied,second.roll_request_cost_applied),(0.,0.))
        self.assertEqual(backend.episode_stats['turn_stumble_cost_total'],.1)
        self.assertEqual(backend.episode_stats['roll_request_cost_total'],.003)

    def test_new_second_death_cannot_use_first_death_completion_set(self):
        source = rows({5: (100, 0), 6: (100, 100), 55: (0, 100), 56: (100, 100)}, self_death=6)
        backend = self.backend(source)
        self.step(backend, (0, 0, 2))
        backend.partner.written()
        for _ in range(4):
            self.step(backend)
        backend.partner.publish(backend.current.sampled_at - .001)
        backend._local_quiet = backend.local.quiesce_inputs("fixture_fresh_OS_check")
        second_death = self.step(backend)
        self.assertFalse(second_death.terminated)
        self.assertAlmostEqual(second_death.reward, -1.)
        self.assertEqual(backend.ledger.dead_latched, (True, True))
        for _ in range(4):
            backend.partner.publish(backend.current.sampled_at - .001, dead=(0, 1))
            self.assertFalse(self.step(backend).terminated)
        backend.partner.publish(backend.current.sampled_at - .001, dead=(0, 1))
        result = self.step(backend)
        self.assertTrue(result.terminated)
        self.assertEqual(result.info["outcome"], "simultaneous_death")
        self.assertEqual(set(backend.ledger.transitions[-1].drain_proof.death_complete_proofs), {"self", "enemy"})

    def test_public_idle_during_internal_death_does_not_close(self):
        backend = self.backend()
        self.step(backend)
        row = deepcopy(backend.local.row)
        row["slots"][1].update(animation_a=IDLE, animation_b=IDLE)
        completed = backend._observe_deaths(row, (False, True))
        self.assertEqual(completed, {})

    def test_future_wrong_round_held_or_unacknowledged_status_cannot_prove_boundary(self):
        variants = [dict(round_id=99), dict(os_keys=["light"]), dict(maintenance_disabled=False),
                    dict(last_processed_seq=0), dict(death_complete=False),
                    dict(runtime=dict(enabled=False, held=[], pending={"light": {}})),
                    dict(terminal=dict(kind="death", dead_slots=[0, 1])),
                    dict(latest_observation_sequence=199), dict(updated_monotonic=889.)]
        for change in variants:
            with self.subTest(change=change):
                backend = self.backend()
                self.step(backend)
                backend.partner.written()
                for _ in range(4):
                    self.step(backend)
                backend.partner.publish(backend.current.sampled_at - .001, **change)
                self.assertFalse(self.step(backend).terminated)
        backend = self.backend()
        self.step(backend)
        backend.partner.written()
        for _ in range(4):
            self.step(backend)
        backend.partner.publish(backend.current.sampled_at + .2)
        self.assertFalse(self.step(backend).terminated)

    def test_notice_racing_sample_preserves_probability_and_never_uses_remote_HP(self):
        backend = self.backend(rows(enemy_death=None), remote_confirmation_s=.08)
        mask = backend.action_masks()
        backend.record_policy_sample(np.array([0, 0, 2]), -.7, .2, mask, "frozen", .012)
        backend.partner.publish(.013)
        result = backend.step(np.array([0, 0, 2]))
        self.assertEqual(result.reward, 0.)
        self.assertFalse(backend.ledger.draining)
        self.assertEqual(backend.ledger.transitions[0].action.log_probability, -.7)
        self.assertEqual(backend.local.runtime.submissions, [])
        backend.partner.written()
        with self.assertRaisesRegex(ExternalInterruption, "not_confirmed_locally"):
            self.step(backend)
        self.assertFalse(backend.ledger.closed)
        self.assertIsNotNone(backend.local.stop_reason)

    def test_horizon_is_interruption_and_tail_gap_never_a_win(self):
        backend = self.backend(rows(enemy_death=None))
        backend.deadline = .05
        with self.assertRaisesRegex(ExternalInterruption, "external_fault_bound"):
            self.step(backend)
        self.assertFalse(backend.ledger.closed)
        source = rows({5: (100, 0), 6: (100, 100)})
        source[2]["external_gap"] = True
        backend = self.backend(source)
        self.step(backend)
        with self.assertRaises(ExternalInterruption):
            self.step(backend)
        self.assertIsNone(backend.ledger.transitions[-1].outcome)

    def test_unverified_attack_or_missing_animation_blocks_effect_proof_without_masking_action(self):
        backend = self.backend(rows(enemy_death=None))
        row = deepcopy(backend.local.row)
        row["slots"][0]["animation_internal_id"] = 999999999
        backend._observe_coverage(row)
        self.assertTrue(backend._coverage_gaps)
        self.assertTrue(backend.action_masks()[14])

    def test_short_clock_gap_scope_uses_past_evidence_and_preserves_original_unknown(self):
        source = rows(enemy_death=None)
        source[0]["slots"][0]["animation_elapsed_seconds"] = .3
        source[2]["slots"][0]["animation_elapsed_seconds"] = .4
        source[1]["slots"][0].update(animation_clock_observed=False, animation_internal_id=None,
            animation_elapsed_seconds=None, animation_duration_seconds=None)
        original = deepcopy(source)
        backend = self.backend(source)
        backend._observe_coverage(source[0])
        backend._observe_coverage(source[1])
        self.assertTrue(backend._coverage_gaps)  # cannot look ahead before real next row
        backend._observe_coverage(source[2])
        self.assertFalse(backend._coverage_gaps)
        self.assertEqual(backend._coverage_clock_holes[0]["method"], "strict_same_instance_clock_scope")
        self.assertEqual(source, original)
        self.assertIsNone(source[1]["slots"][0]["animation_elapsed_seconds"])

    def test_public_id_bridge_knows_scope_but_not_phase_or_instance(self):
        source = rows(enemy_death=None)
        source[0]["slots"][0].update(animation_internal_id=27032000, animation_a=27032000,
            animation_b=27032000, animation_elapsed_seconds=.9)
        source[1]["slots"][0].update(animation_clock_observed=False, animation_internal_id=None,
            animation_elapsed_seconds=None, animation_duration_seconds=None, animation_a=27032000,
            animation_b=27032000)
        source[2]["slots"][0].update(animation_internal_id=27032010, animation_a=27032000,
            animation_b=27032010, animation_elapsed_seconds=.05)
        backend = self.backend(source)
        for row in source[:3]:
            backend._observe_coverage(row)
        self.assertFalse(backend._coverage_gaps)
        result = backend._coverage_clock_holes[0]
        self.assertEqual(result["method"], "public_identity_scope_phase_unknown")
        self.assertFalse(result["original_phase_replaced"])

    def test_public_id_bridge_rejects_unknown_AB_stale_and_identity_change(self):
        def base():
            source = rows(enemy_death=None)
            source[1]["slots"][0].update(animation_clock_observed=False, animation_internal_id=None)
            return source
        variations = {}
        source = base(); source[1]["slots"][0]["animation_b"] = 999999999
        variations["unknown_public"] = source
        source = base(); source[2]["slots"][0]["local_id"] = 999
        variations["changed_identity"] = source
        source = base(); source[1]["slots"][0]["sample_ended"] -= 1
        variations["stale_missing_row"] = source
        for name, source in variations.items():
            with self.subTest(name=name):
                backend = self.backend(source)
                for row in source[:4]:
                    backend._observe_coverage(row)
                self.assertTrue(backend._coverage_gaps)
                self.assertFalse(backend._coverage_clock_holes[0]["resolved"])

    def test_bounded_nonattacking_public_hiatus_does_not_reconstruct_phase_or_death(self):
        source = rows(enemy_death=None)
        for row in source[:7]:
            row["slots"][0].update(animation_internal_id=10020111, animation_a=10020111,
                                   animation_b=10020111, animation_elapsed_seconds=.3)
        for row in source[1:6]:
            row["slots"][0].update(animation_clock_observed=False, animation_internal_id=None,
                                   animation_elapsed_seconds=None, animation_duration_seconds=None)
        saved = deepcopy(source)
        backend = self.backend(source)
        for row in source[:7]:
            backend._observe_coverage(row)
        self.assertFalse(backend._coverage_gaps)
        hole = backend._coverage_clock_holes[0]
        self.assertEqual(hole["method"], "public_hiatus_scope_phase_unknown")
        self.assertFalse(hole["original_phase_replaced"])
        self.assertIsNone(source[1]["slots"][0]["animation_internal_id"])
        self.assertEqual(source, saved)

        # Death remains an independently observed terminal fact.  A scoped
        # unavailable-clock hiatus leaves the death-instance state untouched,
        # and an actual later idle row is still required by the terminal gate.
        source = rows(enemy_death=None)
        backend = self.backend(source)  # baseline must remain living.
        for row in source[:7]:
            row["slots"][0].update(animation_internal_id=DEATH, animation_a=DEATH,
                                   animation_b=DEATH, animation_elapsed_seconds=.1,
                                   animation_duration_seconds=.2)
        for row in source[1:6]:
            row["slots"][0].update(animation_clock_observed=False, animation_internal_id=None,
                                   animation_elapsed_seconds=None, animation_duration_seconds=None)
        source[7]["slots"][0].update(animation_internal_id=IDLE, animation_a=IDLE,
                                      animation_b=IDLE, animation_elapsed_seconds=.1,
                                      animation_duration_seconds=10.)
        for row in source[:8]:
            backend._observe_coverage(row)
        self.assertFalse(backend._coverage_gaps)
        self.assertEqual(backend._death_instances, {})

    def test_crouch_sprint_turn_public_hiatus_is_narrow_and_needs_complete_hp(self):
        def trace():
            source = rows(enemy_death=None, count=7)
            for row in source:
                row["hp_micro"] = dict(row["hp_micro"], complete=True)
                row["external_gap"] = False
            source[0]["slots"][0].update(animation_internal_id=10390300,
                animation_a=10390300, animation_b=10390300,
                animation_elapsed_seconds=.1, animation_duration_seconds=2.)
            for row in source[1:5]:
                row["slots"][0].update(animation_clock_observed=False,
                    animation_internal_id=None, animation_elapsed_seconds=None,
                    animation_duration_seconds=None, animation_a=10390300,
                    animation_b=10320110)
            source[5]["slots"][0].update(animation_internal_id=10322100,
                animation_a=10320110, animation_b=10322100,
                animation_elapsed_seconds=.3, animation_duration_seconds=2.)
            return source

        source = trace()
        saved = deepcopy(source)
        backend = self.backend(source)
        for row in source[:6]:
            backend._observe_coverage(row)
        self.assertFalse(backend._coverage_gaps)
        hole = backend._coverage_clock_holes[0]
        self.assertEqual(hole["method"], "public_hiatus_scope_phase_unknown")
        self.assertFalse(hole["original_phase_replaced"])
        self.assertEqual(source, saved)

        for variant in ("unreviewed_public", "incomplete_hp", "external_gap"):
            with self.subTest(variant=variant):
                source = trace()
                if variant == "unreviewed_public":
                    source[3]["slots"][0]["animation_b"] = 27033040
                elif variant == "incomplete_hp":
                    source[3]["hp_micro"]["complete"] = False
                else:
                    source[3]["external_gap"] = True
                backend = self.backend(source)
                for row in source[:6]:
                    backend._observe_coverage(row)
                self.assertTrue(backend._coverage_gaps)
                self.assertFalse(backend._coverage_clock_holes[0]["resolved"])

    def test_nonattacking_hiatus_can_follow_stale_reviewed_attack_A_but_requires_complete_hp(self):
        for variant in ('valid', 'incomplete_hp', 'unknown_predecessor', 'attack_during_gap'):
            with self.subTest(variant=variant):
                source = rows(enemy_death=None)
                for row in source[:5]:
                    row['hp_micro'] = dict(row['hp_micro'], complete=True)
                    row['external_gap'] = False
                    row['slots'][0].update(animation_internal_id=10020110,
                        animation_a=IDLE, animation_b=10020110, animation_elapsed_seconds=.1,
                        animation_duration_seconds=.8)
                source[0]['slots'][0]['animation_a'] = 27032000
                for row in source[1:4]:
                    row['slots'][0].update(animation_clock_observed=False,
                        animation_internal_id=None, animation_elapsed_seconds=None,
                        animation_duration_seconds=None)
                if variant=='incomplete_hp':source[2]['hp_micro']['complete']=False
                if variant=='unknown_predecessor':source[0]['slots'][0]['animation_a']=987654321
                if variant=='attack_during_gap':source[2]['slots'][0]['animation_a']=27032000
                saved = deepcopy(source)
                backend = self.backend(source)
                for row in source[:5]:backend._observe_coverage(row)
                self.assertEqual(not backend._coverage_gaps, variant=='valid')
                self.assertEqual(source, saved)

    def test_two_row_direct_melee_public_hiatus_needs_complete_hp_and_keeps_phase_unknown(self):
        source = rows(enemy_death=None)
        backend = self.backend(source)  # Keep the initial fixture HP baseline intact.
        for row in source[:4]:
            row["hp_micro"] = dict(complete=True)
            row["external_gap"] = False
            row["slots"][0].update(animation_internal_id=27032000, animation_a=27032000,
                                   animation_b=27032000, animation_elapsed_seconds=.3,
                                   animation_duration_seconds=1.7666666507720947)
        for row in source[1:3]:
            row["slots"][0].update(animation_clock_observed=False, animation_internal_id=None,
                                   animation_elapsed_seconds=None, animation_duration_seconds=None)
        source[3]["slots"][0].update(animation_internal_id=27032010, animation_a=27032000,
                                     animation_b=27032010, animation_elapsed_seconds=.1,
                                     animation_duration_seconds=1.7666666507720947)
        saved = deepcopy(source)
        for row in source[:4]:
            backend._observe_coverage(row)
        self.assertFalse(backend._coverage_gaps)
        hole = backend._coverage_clock_holes[0]
        self.assertEqual(hole["method"], "public_direct_melee_scope_phase_unknown")
        self.assertFalse(hole["original_phase_replaced"])
        self.assertIsNone(source[1]["slots"][0]["animation_internal_id"])
        self.assertEqual(source, saved)

    def test_two_row_melee_movement_handover_needs_continuous_hp_and_known_scope(self):
        for variant in ('valid', 'incomplete_hp', 'unknown_public', 'external_gap'):
            with self.subTest(variant=variant):
                source = rows(enemy_death=None)
                for row in source[:4]:
                    row['hp_micro'] = dict(row['hp_micro'], complete=True)
                    row['external_gap'] = False
                    row['slots'][0].update(animation_internal_id=27032400,
                        animation_a=10027010, animation_b=27032400,
                        animation_elapsed_seconds=.3, animation_duration_seconds=2.)
                for row in source[1:3]:
                    row['slots'][0].update(animation_clock_observed=False,
                        animation_internal_id=None, animation_elapsed_seconds=None,
                        animation_duration_seconds=None)
                source[3]['slots'][0].update(animation_internal_id=10026030,
                    animation_a=27032400, animation_b=10020111, animation_elapsed_seconds=.1)
                if variant=='incomplete_hp':source[2]['hp_micro']['complete']=False
                if variant=='unknown_public':source[2]['slots'][0]['animation_a']=27033041
                if variant=='external_gap':source[2]['external_gap']=True
                original = deepcopy(source)
                backend = self.backend(source)
                for row in source[:4]:backend._observe_coverage(row)
                self.assertEqual(not backend._coverage_gaps, variant=='valid')
                self.assertEqual(source, original)

    def test_exact_same_instance_attack_hiatus_uses_strict_clock_proof(self):
        source = rows(enemy_death=None)
        backend = self.backend(source)
        for row in source[:4]:
            row["hp_micro"] = dict(complete=True)
            row["external_gap"] = False
            row["slots"][0].update(animation_internal_id=27032010, animation_a=27032010,
                                   animation_b=27032010, animation_elapsed_seconds=.1,
                                   animation_duration_seconds=1.6666666269302368,
                                   animation_speed=1.)
        for row in source[1:3]:
            row["slots"][0].update(animation_clock_observed=False, animation_internal_id=None,
                                   animation_elapsed_seconds=None, animation_duration_seconds=None)
        # Fixture timestamps are .15s apart at rows 0 and 3, so this is exact
        # endpoint evidence rather than a phase reconstruction.
        source[3]["slots"][0]["animation_elapsed_seconds"] = .25
        for row in source[:4]:
            backend._observe_coverage(row)
        self.assertFalse(backend._coverage_gaps)
        self.assertEqual(backend._coverage_clock_holes[0]["method"], "strict_same_instance_clock_scope")

    def test_twelve_row_public_jump_lifecycle_keeps_clock_unknown_and_rejects_unreviewed_variants(self):
        def jump_trace():
            source = rows(enemy_death=None, count=15)
            for row in source[:14]:
                row["hp_micro"] = dict(row["hp_micro"], complete=True)
                row["external_gap"] = False
            entry = source[0]["slots"][0]
            entry.update(animation_internal_id=10202000, animation_a=10022100,
                         animation_b=10202000, animation_elapsed_seconds=.2,
                         animation_duration_seconds=.8333333)
            for index, row in enumerate(source[1:13], start=1):
                slot = row["slots"][0]
                slot.update(animation_clock_observed=False, animation_internal_id=None,
                            animation_elapsed_seconds=None, animation_duration_seconds=None,
                            animation_a=10202000,
                            animation_b=10202000 if index == 1 else 27033230)
            source[13]["slots"][0].update(animation_internal_id=27033270,
                animation_a=27033230, animation_b=27033230, animation_elapsed_seconds=.58,
                animation_duration_seconds=2.4)
            return source

        source = jump_trace()
        saved = deepcopy(source)
        backend = self.backend(source)
        for row in source[:14]:
            backend._observe_coverage(row)
        self.assertFalse(backend._coverage_gaps)
        hole = backend._coverage_clock_holes[0]
        self.assertEqual(hole["method"], "public_jump_lifecycle_hiatus_phase_unknown")
        self.assertFalse(hole["original_phase_replaced"])
        self.assertIsNone(source[6]["slots"][0]["animation_internal_id"])
        self.assertEqual(source, saved)
        self.assertEqual(backend._death_instances, {})

        variations = {}
        source = jump_trace(); source[5]["slots"][0]["animation_b"] = 27033041
        variations["unreviewed_jump_transition"] = source
        source = jump_trace(); source[5]["hp_micro"] = dict(source[5]["hp_micro"], complete=False)
        variations["incomplete_hp"] = source
        source = jump_trace(); source[5]["external_gap"] = True
        variations["external_gap"] = source
        source = jump_trace(); source[13]["slots"][0]["animation_internal_id"] = 27033041
        variations["unreviewed_endpoint"] = source
        source = jump_trace()
        for row in source[2:14]:
            row["read_ended"] += .01 * (row["sequence"] - 1)
            for slot in row["slots"]:
                slot["sample_ended"] += .01 * (row["sequence"] - 1)
        variations["excess_jump_window"] = source
        for name, source in variations.items():
            with self.subTest(name=name):
                backend = self.backend(source)
                for row in source[:14]:
                    backend._observe_coverage(row)
                self.assertTrue(backend._coverage_gaps)
                self.assertFalse(backend._coverage_clock_holes[0]["resolved"])

    def test_left_thrust_jump_chain_accepts_only_its_exact_public_and_internal_ids(self):
        source = rows(enemy_death=None, count=14)
        for row in source[:13]:
            row["hp_micro"] = dict(row["hp_micro"], complete=True)
            row["external_gap"] = False
        source[0]["slots"][0].update(animation_internal_id=10202022, animation_a=10202022,
            animation_b=10202022, animation_elapsed_seconds=.35, animation_duration_seconds=.8)
        for row in source[1:11]:
            row["slots"][0].update(animation_clock_observed=False, animation_internal_id=None,
                animation_elapsed_seconds=None, animation_duration_seconds=None,
                animation_a=10202022, animation_b=27033040)
        source[11]["slots"][0].update(animation_internal_id=27033071, animation_a=10202022,
            animation_b=27033040, animation_elapsed_seconds=0., animation_duration_seconds=1.5)
        backend = self.backend(source)
        for row in source[:12]:
            backend._observe_coverage(row)
        self.assertFalse(backend._coverage_gaps)
        self.assertEqual(backend._coverage_clock_holes[0]["method"],
                         "public_jump_lifecycle_hiatus_phase_unknown")

        rejected = deepcopy(source)
        rejected[5]["slots"][0]["animation_b"] = 27033041
        backend = self.backend(rejected)
        for row in rejected[:12]:
            backend._observe_coverage(row)
        self.assertTrue(backend._coverage_gaps)
        self.assertFalse(backend._coverage_clock_holes[0]["resolved"])

    def test_left_thrust_forward_jump_chain_accepts_only_its_exact_public_and_internal_ids(self):
        source = rows(enemy_death=None, count=16)
        for row in source[:15]:
            row["hp_micro"] = dict(row["hp_micro"], complete=True)
            row["external_gap"] = False
        source[0]["slots"][0].update(animation_internal_id=10202020, animation_a=10202020,
            animation_b=10202020, animation_elapsed_seconds=.233333, animation_duration_seconds=.8)
        for row in source[1:14]:
            row["slots"][0].update(animation_clock_observed=False, animation_internal_id=None,
                animation_elapsed_seconds=None, animation_duration_seconds=None,
                animation_a=10202020, animation_b=10202020)
        source[14]["slots"][0].update(animation_internal_id=27033071, animation_a=10202020,
            animation_b=10202020, animation_elapsed_seconds=.016667, animation_duration_seconds=1.5)
        backend = self.backend(source)
        for row in source[:15]:
            backend._observe_coverage(row)
        self.assertFalse(backend._coverage_gaps)
        self.assertEqual(backend._coverage_clock_holes[0]["method"],
                         "public_jump_lifecycle_hiatus_phase_unknown")

        rejected = deepcopy(source)
        rejected[6]["slots"][0].update(animation_a=10202030, animation_b=10202030)
        backend = self.backend(rejected)
        for row in rejected[:15]:
            backend._observe_coverage(row)
        self.assertTrue(backend._coverage_gaps)
        self.assertFalse(backend._coverage_clock_holes[0]["resolved"])

    def test_random_mobile_long_jump_family_can_reach_only_existing_idle_terminal(self):
        for identity in (10202020, 10202021, 10202022, 10202023):
            with self.subTest(identity=identity):
                source = rows(enemy_death=None, count=15)
                for row in source[:14]:
                    row["hp_micro"] = dict(row["hp_micro"], complete=True)
                    row["external_gap"] = False
                source[0]["slots"][0].update(animation_internal_id=identity, animation_a=identity,
                    animation_b=identity, animation_elapsed_seconds=.266667, animation_duration_seconds=.8)
                for row in source[1:12]:
                    row["slots"][0].update(animation_clock_observed=False, animation_internal_id=None,
                        animation_elapsed_seconds=None, animation_duration_seconds=None,
                        animation_a=identity, animation_b=identity)
                source[12]["slots"][0].update(animation_internal_id=10000000, animation_a=identity,
                    animation_b=identity, animation_elapsed_seconds=0., animation_duration_seconds=3.)
                backend = self.backend(source)
                for row in source[:13]:
                    backend._observe_coverage(row)
                self.assertFalse(backend._coverage_gaps)
                self.assertEqual(backend._coverage_clock_holes[0]["method"],
                                 "public_random_mobile_long_jump_terminal_hiatus_phase_unknown")

                rejected = deepcopy(source)
                rejected[6]["slots"][0].update(animation_a=10202010, animation_b=10202010)
                backend = self.backend(rejected)
                for row in rejected[:13]:
                    backend._observe_coverage(row)
                self.assertTrue(backend._coverage_gaps)
                self.assertFalse(backend._coverage_clock_holes[0]["resolved"])

    def test_random_mobile_long_jump_uses_only_reviewed_nonattack_terminals(self):
        for terminal, public_b in ((5001, 27033071), (10202116, 10202116),
                                   (10020210, 10020210), (27033071, 27033071)):
            with self.subTest(terminal=terminal):
                source = rows(enemy_death=None, count=15)
                for row in source[:14]:
                    row["hp_micro"] = dict(row["hp_micro"], complete=True)
                    row["external_gap"] = False
                source[0]["slots"][0].update(animation_internal_id=10202021, animation_a=10202021,
                    animation_b=10202021, animation_elapsed_seconds=.216667, animation_duration_seconds=.8)
                for row in source[1:12]:
                    row["slots"][0].update(animation_clock_observed=False, animation_internal_id=None,
                        animation_elapsed_seconds=None, animation_duration_seconds=None,
                        animation_a=10202021, animation_b=10202021)
                source[12]["slots"][0].update(animation_internal_id=terminal, animation_a=10202021,
                    animation_b=public_b, animation_elapsed_seconds=0., animation_duration_seconds=1.5)
                backend = self.backend(source)
                for row in source[:13]:
                    backend._observe_coverage(row)
                self.assertFalse(backend._coverage_gaps)
                expected = ("public_jump_lifecycle_hiatus_phase_unknown"
                            if terminal == 27033071
                            else "public_random_mobile_long_jump_terminal_hiatus_phase_unknown")
                self.assertEqual(backend._coverage_clock_holes[0]["method"], expected)

        source = rows(enemy_death=None, count=15)
        for row in source[:14]:
            row["hp_micro"] = dict(row["hp_micro"], complete=True)
            row["external_gap"] = False
        source[0]["slots"][0].update(animation_internal_id=10202021, animation_a=10202021,
            animation_b=10202021, animation_elapsed_seconds=.216667, animation_duration_seconds=.8)
        for row in source[1:12]:
            row["slots"][0].update(animation_clock_observed=False, animation_internal_id=None,
                animation_elapsed_seconds=None, animation_duration_seconds=None,
                animation_a=10202021, animation_b=10202021)
        source[12]["slots"][0].update(animation_internal_id=5001, animation_a=10202021,
            animation_b=27033040, animation_elapsed_seconds=0., animation_duration_seconds=.5)
        backend = self.backend(source)
        for row in source[:13]:
            backend._observe_coverage(row)
        self.assertFalse(backend._coverage_gaps)
        self.assertEqual(backend._coverage_clock_holes[0]["method"],
                         "public_random_mobile_long_jump_terminal_hiatus_phase_unknown")

        rejected = deepcopy(source)
        rejected[12]["slots"][0].update(animation_internal_id=27110, animation_a=10202021,
                                          animation_b=27110, animation_duration_seconds=.7)
        backend = self.backend(rejected)
        for row in rejected[:13]:
            backend._observe_coverage(row)
        self.assertTrue(backend._coverage_gaps)
        self.assertFalse(backend._coverage_clock_holes[0]["resolved"])

    def test_random_mobile_long_jump_all_directions_reuse_existing_jump_landing_path(self):
        for identity in (10202021, 10202023):
            with self.subTest(identity=identity):
                source = rows(enemy_death=None, count=15)
                for row in source[:14]:
                    row["hp_micro"] = dict(row["hp_micro"], complete=True)
                    row["external_gap"] = False
                source[0]["slots"][0].update(animation_internal_id=identity, animation_a=identity,
                    animation_b=identity, animation_elapsed_seconds=.216667, animation_duration_seconds=.8)
                for row in source[1:12]:
                    row["slots"][0].update(animation_clock_observed=False, animation_internal_id=None,
                        animation_elapsed_seconds=None, animation_duration_seconds=None,
                        animation_a=identity, animation_b=identity)
                source[12]["slots"][0].update(animation_internal_id=27033071, animation_a=identity,
                    animation_b=27033071, animation_elapsed_seconds=.1, animation_duration_seconds=1.5)
                backend = self.backend(source)
                for row in source[:13]:
                    backend._observe_coverage(row)
                self.assertFalse(backend._coverage_gaps)
                self.assertEqual(backend._coverage_clock_holes[0]["method"],
                                 "public_jump_lifecycle_hiatus_phase_unknown")

    def test_jump_lifecycle_uses_time_bound_without_inventing_public_attack(self):
        source = rows(enemy_death=None, count=16)
        for row in source[:15]:
            row['hp_micro'] = dict(row['hp_micro'], complete=True)
            row['external_gap'] = False
            row['slots'][0].update(animation_a=10202000, animation_b=10202000)
        source[0]['slots'][0].update(animation_internal_id=10202000,
            animation_elapsed_seconds=.183333, animation_duration_seconds=.833333,
            animation_a=27032200)
        for row in source[1:14]:
            row['slots'][0].update(animation_clock_observed=False, animation_internal_id=None,
                animation_elapsed_seconds=None, animation_duration_seconds=None)
        source[14]['slots'][0].update(animation_internal_id=27033270,
            animation_elapsed_seconds=.58, animation_duration_seconds=2.4)
        original = deepcopy(source)
        backend = self.backend(source)
        for row in source[:15]:
            backend._observe_coverage(row)
        self.assertFalse(backend._coverage_gaps)
        self.assertEqual(backend._coverage_clock_holes[0]['method'], 'public_jump_lifecycle_hiatus_phase_unknown')
        self.assertEqual(source, original)
        self.assertEqual(backend._death_instances, {})

    def test_jump_lifecycle_accepts_readable_body_splitting_gap_but_not_other_attacks(self):
        for first, last, accepted in ((10202000, 27033030, True),
                                      (27033030, 27033071, True),
                                      (10202010, 27033271, True),
                                      (27032000, 27033071, False),
                                      (10202000, 27032000, False)):
            with self.subTest(first=first, last=last):
                source = rows(enemy_death=None, count=10)
                for row in source[:9]:
                    row['hp_micro'] = dict(row['hp_micro'], complete=True)
                    row['external_gap'] = False
                    row['slots'][0].update(animation_a=10202010, animation_b=27033030)
                for row in source[1:8]:
                    row['slots'][0].update(animation_clock_observed=False,
                        animation_internal_id=None, animation_elapsed_seconds=None,
                        animation_duration_seconds=None)
                source[0]['slots'][0].update(animation_internal_id=first,
                    animation_elapsed_seconds=.1, animation_duration_seconds=2.)
                source[8]['slots'][0].update(animation_internal_id=last,
                    animation_elapsed_seconds=.6, animation_duration_seconds=2.)
                original = deepcopy(source)
                backend = self.backend(source)
                for row in source[:9]:
                    backend._observe_coverage(row)
                self.assertEqual(not backend._coverage_gaps, accepted)
                self.assertEqual(source, original)
                self.assertEqual(backend._death_instances, {})

    def test_multirow_public_hiatus_rejects_incomplete_attack_hp_or_excess_duration(self):
        def make(identity, missing):
            source = rows(enemy_death=None)
            for row in source[:8]:
                row["slots"][0].update(animation_internal_id=identity, animation_a=identity,
                                       animation_b=identity, animation_elapsed_seconds=.3)
            for row in source[missing]:
                row["slots"][0].update(animation_clock_observed=False, animation_internal_id=None,
                                       animation_elapsed_seconds=None, animation_duration_seconds=None)
            return source
        for name, source in (("attack_with_incomplete_HP", make(27032000, slice(1, 3))),
                             ("too_many_rows", make(10020111, slice(1, 7)))):
            with self.subTest(name=name):
                backend = self.backend(source)
                for row in source[:8]:
                    backend._observe_coverage(row)
                self.assertTrue(backend._coverage_gaps)
                self.assertFalse(backend._coverage_clock_holes[0]["resolved"])

    def test_only_exact_evidenced_unidentified_movement_is_admitted(self):
        backend = self.backend(rows(enemy_death=None))
        for identity in (10020010, 10020110):
            self.assertIsNone(backend._scope_reason(identity))
        self.assertIsNone(backend._scope_reason(20110))  # v20 SpEffect successor closure
        self.assertEqual(backend._scope_reason(18002), "unidentified_animation_semantics")  # empty raw events

    def test_real_probe_all_13_clock_holes_have_limited_scope_evidence(self):
        root = Path(__file__).resolve().parents[1]
        import json
        source = [json.loads(line) for line in (root / "runs/live/d_probe_noop_001/learner/samples.jsonl").read_text(encoding="utf-8").splitlines()]
        source = [r for r in source if 281 <= r["sequence"] <= 1013]
        backend = self.backend()
        for row in source:
            backend._observe_coverage(row)
        self.assertFalse(backend._coverage_gaps)
        methods = [r["method"] for r in backend._coverage_clock_holes]
        self.assertEqual(methods.count("strict_same_instance_clock_scope"), 9)
        self.assertEqual(methods.count("public_identity_scope_phase_unknown"), 4)

    def test_begin_sends_only_reactive_arguments_and_keeps_fresh_zero_suffix(self):
        backend = self.backend(rows(enemy_death=None), opponent_styles=("delay_mix",))
        backend.active, backend.episode = False, 0
        backend._new_ledger()
        called = []
        backend._reset = lambda: called.append("reset")
        backend._prepare = lambda **kwargs: called.append(kwargs)
        def command(mode, args, **kwargs):
            called.append((mode, args, kwargs))
            backend.partner.latest = dict(last_processed_seq=5, phase="opponent")
            return 5
        backend.partner.command = command
        first = backend.begin_next_episode("next_policy", seed=42)
        args = called[-1][1]
        self.assertEqual(called[:2], ["reset", {"position": False}])
        self.assertEqual(args["style"], "delay_mix")
        self.assertTrue(args["require_terminal_receipt"])
        self.assertNotIn("start_delay_range_s", args)
        self.assertNotIn("blank_probability", args)
        self.assertEqual(called[-1][2], {"next_round": True})
        self.assertGreater(first.sampled_at, .011)
        np.testing.assert_array_equal(first.observation[-4:], [0, 0, 0, 0])

    def test_frozen_model_bundle_is_required_and_bound_to_each_round(self):
        root = Path(__file__).resolve().parents[1]
        bundle = json.loads((root / "runs/implementation/frozen_model_live_001/bundle.json").read_bytes())
        with self.assertRaises(ValueError):
            self.backend(opponent_styles=("frozen_model",))
        with self.assertRaises(ValueError):
            self.backend(frozen_model_bundle=bundle)
        backend = self.backend(rows(enemy_death=None), opponent_styles=("frozen_model",),
                               frozen_model_bundle=bundle)
        backend.active, backend.episode = False, 0
        backend._new_ledger()
        backend._reset = lambda: None
        backend._prepare = lambda **kwargs: None
        calls = []
        def command(mode, args, **kwargs):
            calls.append((mode, args, kwargs))
            backend.partner.latest = dict(last_processed_seq=5, phase="opponent")
            return 5
        backend.partner.command = command
        first = backend.begin_next_episode("learner-v24", seed=42)
        args = calls[0][1]
        self.assertEqual(args["style"], "frozen_model")
        self.assertEqual(args["model_manifest_sha256"], bundle["manifest_sha256"])
        self.assertEqual(args["equipment_sha256"], bundle["equipment_sha256"])
        self.assertEqual(args["configuration_id"], bundle["configuration_id"])
        self.assertIs(args["deterministic"], False)
        self.assertIs(args["require_terminal_receipt"], True)
        self.assertEqual(calls[0][2], {"next_round": True})
        self.assertEqual(first.observation.shape, (7922,))
        np.testing.assert_array_equal(first.observation[-4:], [0, 0, 0, 0])

    def test_frozen_model_mutated_descriptor_fails_before_local_creation(self):
        root = Path(__file__).resolve().parents[1]
        bundle = json.loads((root / "runs/implementation/frozen_model_live_001/bundle.json").read_bytes())
        bundle["manifest_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            FullPVPBackend(root, root / "runs/not_created_fixture", "invalid", capture=False,
                           opponent_styles=("frozen_model",), frozen_model_bundle=bundle)
        self.assertFalse((root / "runs/not_created_fixture").exists())

    def test_missing_final_close_ack_does_not_allow_pump_or_reset(self):
        backend = self.backend()
        self.step(backend)
        backend.partner.written()
        for _ in range(4):
            self.step(backend)
        backend.partner.publish(backend.current.sampled_at - .001)
        backend._local_quiet = backend.local.quiesce_inputs("fixture_fresh_check")
        backend._wait = lambda *args: (_ for _ in ()).throw(ExternalInterruption("fixture_receipt_timeout"))
        with self.assertRaisesRegex(ExternalInterruption, "receipt_timeout"):
            self.step(backend)
        self.assertTrue(backend.ledger.closed)
        self.assertIsNone(backend._final_receipt_id)
        self.assertNotIn("fake_pump_started", [e["event"] for e in backend.events])
        with self.assertRaisesRegex(ExternalInterruption, "missing_final_receipt"):
            backend.begin_next_episode("next")

    def test_light_wait_choice_is_opt_in_and_overlays_only_light_after_sampled_none(self):
        source = rows(enemy_death=None)
        kwargs = dict(control_profile="mobile_defense_light", start_protocol="armed_commit_v2",
                      movement_decision_seconds=.25, sprint_decision_seconds=.6,
                      light_wait_seconds=1.0, light_wait_mode="explicit")
        backend = self.backend(source, **kwargs)
        self.assertEqual(backend.current.observation.shape, (7930,))
        self.assertEqual(backend.schema["schema"], "pvpbot2_observation_v5_light_wait_choice")
        self.assertTrue(backend.candidate_diagnostics["candidates"]["light"]["mapping_valid"])
        self.assertTrue(backend._light_wait_mapping_verified())
        mask = backend.action_masks()
        self.assertTrue(mask[14])
        self.assertTrue(mask[13])
        self.assertTrue(mask[15])
        backend.record_policy_sample(np.array((0, 0, 3)), -.7, .2, mask, "frozen",
                                     backend.current.sampled_at + .001)
        self.assertTrue(backend.light_wait.active)
        masked = backend.action_masks()
        self.assertFalse(masked[14])
        self.assertFalse(masked[15])
        self.assertTrue(masked[13])
        self.assertEqual(backend.episode_stats["light_wait_starts"], 1)
        backend._frame(dict(source[1], input=dict(enabled=False, held=[], pending={})))
        self.assertFalse(backend.light_wait.active)
        self.assertEqual(backend.episode_stats["light_wait_clears"], 1)
        cleared = next(event for event in reversed(backend.events)
                       if event["event"] == "light_wait_cleared")["light_wait"]
        self.assertEqual(cleared["at"], source[1]["read_ended"])
        self.assertEqual(cleared["source_sample_id"],
                         f'{backend.episode_id}:{source[1]["sequence"]}')

    def test_nonzero_none_mode_retains_v146_shape_and_implicit_none_wait(self):
        backend = self.backend(rows(enemy_death=None), control_profile="mobile_defense_light",
                               start_protocol="armed_commit_v2", movement_decision_seconds=.25,
                               sprint_decision_seconds=.6, light_wait_seconds=1.0)
        self.assertEqual(backend.current.observation.shape, (7930,))
        mask = backend.action_masks()
        self.assertTrue(mask[14])
        self.assertFalse(mask[15])
        backend.record_policy_sample(np.array((0, 0, 0)), -.7, .2, mask, "frozen",
                                     backend.current.sampled_at + .001)
        self.assertTrue(backend.light_wait.active)
        self.assertFalse(backend.action_masks()[14])
        self.assertFalse(backend.action_masks()[15])

    def test_roll_request_retains_selected_direction_until_animation_confirmation(self):
        source = rows(enemy_death=None)
        source[0] = own_action_row(source[0], 10020210, .1)
        source[1] = own_action_row(source[1], 10020210, .15)
        source[2] = own_action_row(source[2], 27111, .03)
        backend = self.backend(source, control_profile="mobile_defense_light",
            start_protocol="armed_commit_v2", animation_action_contract=True)
        self.step(backend, chosen=(6, 0, 1))
        pending = backend.action_masks()
        self.assertEqual(list(np.flatnonzero(pending[:9])), [6])
        self.assertEqual(list(np.flatnonzero(pending[9:12])), [0])
        self.assertTrue(pending[12])  # Ordinary tactical None stays available.
        self.assertFalse(pending[13] or pending[14])
        self.step(backend, chosen=(6, 0, 0))
        self.assertIsNone(backend._roll_input_commitment)
        self.assertIsNone(backend.tactic_confirmation.pending_tactic)
        self.assertTrue(backend.action_masks()[0])

    def test_confirmed_roll_still_preserves_direction_until_physical_pulse_finishes(self):
        source = rows(enemy_death=None)
        source[0] = own_action_row(source[0], IDLE, .1)
        source[1] = own_action_row(source[1], 27111, .03)
        source[2] = own_action_row(source[2], 27111, .08)
        backend = self.backend(source, control_profile="mobile_defense_light",
            start_protocol="armed_commit_v2", animation_action_contract=True)
        runtime = backend.local.runtime
        original_submit = runtime.submit
        def pending_submit(request):
            original_submit(request)
            runtime.state['pending'] = {'space': request.request_id}
        runtime.submit = pending_submit
        self.step(backend, chosen=(6, 0, 1))
        self.assertIsNone(backend.tactic_confirmation.pending_tactic)
        self.assertEqual(list(np.flatnonzero(backend.action_masks()[:9])), [6])
        runtime.state['pending'] = {}
        backend.current = backend._frame(source[2])
        self.assertIsNone(backend._roll_input_commitment)
        self.assertTrue(backend.action_masks()[0])
        self.assertFalse(backend.action_masks()[13])  # Early Dodge cancel still closed.
        backend.stop('fixture_roll_commitment_stop')
        self.assertIsNone(backend._roll_input_commitment)

    def test_neutral_roll_keeps_logical_cadence_and_physical_heading_until_confirmation(self):
        source = rows(enemy_death=None)
        for n in range(5):
            source[n] = own_action_row(source[n], 10020210, .1 + n * .05)
        source[5] = own_action_row(source[5], 27111, .03)
        source[0]['input']['held'] = ['s', 'space']
        backend = self.backend(source, control_profile="mobile_defense_light",
            start_protocol="armed_commit_v2", animation_action_contract=True,
            movement_decision_seconds=.15, sprint_decision_seconds=1.4,
            sprint_cadence_mode="hold_dwell", sprint_turn_guard=True,
            sprint_guarded_neutral_roll=True)
        backend.local.runtime.state['held'] = ['s', 'space']
        with patch('pvpbot2.full_pvp_env.time.perf_counter', side_effect=lambda: backend.local.row['read_ended'] + .001):
            self.step(backend, chosen=(0, 0, 1))
        self.assertEqual(backend.local.runtime.submissions[-1].direction, 3)
        self.assertEqual(backend.cadence.direction, 0)
        for n in range(1, 5):
            self.assertEqual(list(np.flatnonzero(backend.action_masks()[:9])), [0])
            with patch('pvpbot2.full_pvp_env.time.perf_counter', side_effect=lambda: backend.local.row['read_ended'] + .001):
                self.step(backend, chosen=(0, 0, 0))
            self.assertEqual(backend.local.runtime.submissions[-1].direction, 3)
            self.assertEqual(backend.cadence.direction, 0)
            self.assertEqual(backend.ledger.transitions[-1].action.sampled_action, (0, 0, 0))
        self.assertIsNone(backend._roll_input_commitment)
        self.assertIsNone(backend.tactic_confirmation.pending_tactic)
        # Once execution is confirmed, ordinary direction None releases normally.
        with patch('pvpbot2.full_pvp_env.time.perf_counter', side_effect=lambda: backend.local.row['read_ended'] + .001):
            self.step(backend, chosen=(0, 0, 0))
        self.assertEqual(backend.local.runtime.submissions[-1].direction, 0)

    def test_observed_light_candidates_fill_early_combo_without_changing_masks_or_shape(self):
        source = rows(enemy_death=None)
        source[0] = own_action_row(source[0], 27032000, .58)
        options = dict(control_profile="mobile_defense_light", start_protocol="armed_commit_v2",
                       movement_decision_seconds=.15, sprint_decision_seconds=1.4,
                       animation_action_contract=True, append_light_wait_observation=True)
        old = self.backend(deepcopy(source), **options)
        new = self.backend(deepcopy(source), observed_light_candidates=True, **options)
        self.assertFalse(old._action_candidate_bindings['light'].verified)
        self.assertEqual(new._action_candidate_bindings['light'].animation_id, 27032010)
        self.assertTrue(new._action_candidate_bindings['light'].verified)
        np.testing.assert_array_equal(old.action_masks(), new.action_masks())
        self.assertEqual(old.current.observation.shape, new.current.observation.shape)
        self.assertEqual(new.current.observation.shape, (7930,))
        self.assertFalse(np.array_equal(old.current.observation, new.current.observation))
        self.assertTrue(new.public_configuration()['observed_light_candidates']['observation_only'])
        self.assertFalse(new.light_wait.enabled)

    def test_action_contract_blocks_only_reliably_exhausted_light(self):
        for stamina, blocked in ((-11, True), (0, True), (1, False), (9, False), (None, False),
                                 (float('nan'), False), (-99999, False)):
            with self.subTest(stamina=stamina):
                source = rows(enemy_death=None)
                source[0] = own_action_row(source[0], IDLE, .1)
                source[0]['slots'][0]['stamina_raw'] = stamina
                backend = self.backend(source, control_profile='mobile_defense_light',
                    start_protocol='armed_commit_v2', animation_action_contract=True)
                mask = backend.action_masks()
                self.assertEqual(bool(mask[14]), not blocked)
                self.assertTrue(mask[12])
                self.assertEqual(backend._light_exhaustion_proof['blocked'], blocked)
                self.assertEqual(backend._light_exhaustion_proof['sample_id'], backend.current.sample_id)

    def test_light_exhaustion_uses_policy_source_not_newer_sampler_row(self):
        source = rows(enemy_death=None)
        source[0] = own_action_row(source[0], IDLE, .1)
        source[0]['slots'][0]['stamina_raw'] = 0
        backend = self.backend(source, control_profile='mobile_defense_light',
            start_protocol='armed_commit_v2', animation_action_contract=True)
        backend.local.row = source[1]  # A newer positive value is not the sampled source.
        self.assertFalse(backend.action_masks()[14])

    def test_light_stamina_read_error_is_unknown_not_proven_exhaustion(self):
        source = rows(enemy_death=None)
        source[0] = own_action_row(source[0], IDLE, .1)
        source[0]['slots'][0].update(stamina_raw=0, read_errors={'stamina_raw': 'fixture'})
        backend = self.backend(source, control_profile='mobile_defense_light',
            start_protocol='armed_commit_v2', animation_action_contract=True)
        self.assertTrue(backend.action_masks()[14])
        self.assertFalse(backend._light_exhaustion_proof['reliable'])

    def test_observed_light_candidates_retain_unknown_for_ambiguous_running_context(self):
        source = rows(enemy_death=None)
        source[0] = own_action_row(source[0], 10020210, .15)
        source[0]['input']['held'] = ['d', 'space', 'w']
        new = self.backend(source, observed_light_candidates=True,
            control_profile="mobile_defense_light", start_protocol="armed_commit_v2")
        self.assertFalse(new._action_candidate_bindings['light'].verified)
        self.assertTrue(new.action_masks()[14])

    def test_zero_wait_observation_padding_preserves_v146_shape_without_wait_semantics(self):
        backend = self.backend(rows(enemy_death=None), control_profile="mobile_defense_light",
                               start_protocol="armed_commit_v2", movement_decision_seconds=.25,
                               sprint_decision_seconds=.6, light_wait_seconds=0.,
                               append_light_wait_observation=True)
        self.assertEqual(backend.current.observation.shape, (7930,))
        self.assertEqual(backend.schema["schema"], "pvpbot2_observation_v5_light_wait_choice")
        np.testing.assert_array_equal(backend.current.observation[-4:], [0., 0., 0., 0.])
        config = backend.public_configuration()["light_wait_choice"]
        self.assertTrue(config["observation_padding_only"])
        self.assertEqual(config["ordinary_None"], "no_new_request_this_50ms")
        self.assertEqual(config["start"], "disabled")
        mask = backend.action_masks()
        self.assertTrue(mask[14])
        self.assertFalse(mask[15])
        backend.record_policy_sample(np.array((0, 0, 0)), -.7, .2, mask, "frozen",
                                     backend.current.sampled_at + .001)
        self.assertFalse(backend.light_wait.active)
        self.assertTrue(backend.action_masks()[14])
        backend.step(np.array((0, 0, 0)))
        self.assertTrue(backend.action_masks()[14])
        self.assertFalse(any(event["event"].startswith("light_wait_") for event in backend.events))

    def test_zero_wait_observation_padding_rejects_nonzero_or_nonmobile_prefixes(self):
        with self.assertRaisesRegex(ValueError, "requires zero wait"):
            self.backend(control_profile="mobile_defense_light", start_protocol="armed_commit_v2",
                         movement_decision_seconds=.25, sprint_decision_seconds=.6,
                         light_wait_seconds=1., append_light_wait_observation=True)
        with self.assertRaisesRegex(ValueError, "requires mobile_defense_light"):
            self.backend(control_profile="roll_defense", start_protocol="armed_commit_v2",
                         movement_decision_seconds=.25, sprint_decision_seconds=.6,
                         append_light_wait_observation=True)
        with self.assertRaisesRegex(ValueError, "requires mobile_defense_light"):
            self.backend(control_profile="mobile_defense_light", start_protocol="armed_commit_v2",
                         append_light_wait_observation=True)

    def test_animation_action_contract_default_preserves_masks_and_enabled_contract_uses_cancel_windows(self):
        source = rows(enemy_death=None)
        source[0] = own_action_row(source[0], 27032000, .5)
        options = dict(control_profile="mobile_defense_light", start_protocol="armed_commit_v2",
                       movement_decision_seconds=.25, sprint_decision_seconds=.6)
        disabled = self.backend(deepcopy(source), **options)
        enabled = self.backend(deepcopy(source), animation_action_contract=True, **options)
        self.assertTrue(disabled.action_masks()[13])
        self.assertTrue(disabled.action_masks()[14])
        early = enabled.action_masks()
        self.assertFalse(early[13])
        self.assertFalse(early[14])
        self.assertTrue(early[0] and early[9] and early[12])

        enabled.current = enabled._frame(own_action_row(source[1], 27032000, .58))
        near = enabled.action_masks()
        self.assertTrue(near[14])
        self.assertFalse(near[13])
        enabled.current = enabled._frame(own_action_row(source[2], 27032000, .75))
        active = enabled.action_masks()
        self.assertTrue(active[13])
        self.assertTrue(active[14])

    def test_action_contract_submission_confirms_new_body_then_uses_its_own_windows(self):
        source = rows(enemy_death=None)
        source[0] = own_action_row(source[0], IDLE, .05)
        source[1] = own_action_row(source[1], IDLE, .1)
        source[2] = own_action_row(source[2], 27032000, .1)
        source[3] = own_action_row(source[3], 27032000, .75)
        backend = self.backend(source, control_profile="mobile_defense_light", start_protocol="armed_commit_v2",
                               movement_decision_seconds=.25, sprint_decision_seconds=.6,
                               animation_action_contract=True)
        mask = backend.action_masks()
        self.assertTrue(mask[13] and mask[14])
        backend.record_policy_sample(np.array((0, 0, 2)), -.7, .2, mask, "frozen",
                                     backend.current.sampled_at + .001)
        self.assertIsNone(backend.tactic_confirmation.pending_tactic)
        backend.step(np.array((0, 0, 2)))
        self.assertEqual(backend.tactic_confirmation.pending_tactic, 2)
        pending_mask = backend.action_masks()
        self.assertFalse(pending_mask[13])
        self.assertFalse(pending_mask[14])
        self.assertTrue(pending_mask[0] and pending_mask[9] and pending_mask[12])

        backend.record_policy_sample(np.array((0, 0, 0)), -.7, .2, pending_mask, "frozen",
                                     backend.current.sampled_at + .001)
        backend.step(np.array((0, 0, 0)))
        self.assertIsNone(backend.tactic_confirmation.pending_tactic)
        early_new_body = backend.action_masks()
        self.assertFalse(early_new_body[13])
        self.assertFalse(early_new_body[14])
        self.assertIn("tactic_confirmed", [event["record"]["event"] for event in backend.events
                                            if event["event"] == "tactic_confirmation"])

        backend.current = backend._frame(source[3])
        reopened = backend.action_masks()
        self.assertTrue(reopened[13] and reopened[14])

    def test_light_uses_preceding_control_tick_without_widening_roll_cancel_gate(self):
        source = rows(enemy_death=None)
        source[0] = own_action_row(source[0], 27110, 20/30 - .04)
        backend = self.backend(source, control_profile='mobile_defense_light', start_protocol='armed_commit_v2',
                               movement_decision_seconds=.15, sprint_decision_seconds=1.4,
                               animation_action_contract=True, action_window_lead_s=1/30)
        self.assertTrue(backend.action_masks()[14])
        self.assertFalse(backend.action_masks()[13])
        proof = backend._action_window_proof
        self.assertAlmostEqual(proof['light']['remaining_s'], .04)
        self.assertEqual(proof['request_lead_s_by_tactic'], {'light': .05, 'roll': 1/30})
        self.assertEqual(backend.public_configuration()['animation_action_contract']['light_request_lead_s'], .05)

    def test_action_contract_hurt_interrupt_uses_hurt_window_and_stop_clears_without_extra_reward(self):
        hurt_source = rows(enemy_death=None)
        hurt_source[0] = own_action_row(hurt_source[0], IDLE, .05)
        hurt_source[1] = own_action_row(hurt_source[1], 5002, .15, duration=1.)
        hurt = self.backend(hurt_source, control_profile="mobile_defense_light", start_protocol="armed_commit_v2",
                            movement_decision_seconds=.25, sprint_decision_seconds=.6,
                            animation_action_contract=True)
        self.step(hurt, chosen=(0, 0, 2))
        self.assertIsNone(hurt.tactic_confirmation.pending_tactic)
        hurt_mask = hurt.action_masks()
        self.assertTrue(hurt_mask[13])
        self.assertFalse(hurt_mask[14])
        self.assertIn("tactic_interrupted_before_confirmation",
                      [event["record"]["event"] for event in hurt.events if event["event"] == "tactic_confirmation"])

        source = rows(enemy_death=None)
        source[0] = own_action_row(source[0], IDLE, .05)
        source[1] = own_action_row(source[1], IDLE, .1)
        source[2] = own_action_row(source[2], IDLE, .15)
        backend = self.backend(source, control_profile="mobile_defense_light", start_protocol="armed_commit_v2",
                               movement_decision_seconds=.25, sprint_decision_seconds=.6,
                               animation_action_contract=True)
        ordinary = backend.action_masks()
        backend.record_policy_sample(np.array((0, 0, 0)), -.7, .2, ordinary, "frozen",
                                     backend.current.sampled_at + .001)
        self.assertIsNone(backend.tactic_confirmation.pending_tactic)
        self.assertTrue(backend.action_masks()[14])  # None did not start a timer or confirmation.
        backend.step(np.array((0, 0, 0)))
        self.step(backend, chosen=(0, 0, 2))
        self.assertEqual(backend.tactic_confirmation.pending_tactic, 2)
        transitions_before = len(backend.ledger.transitions)
        reward_before = backend.ledger.transitions[-1].reward
        backend.stop("fixture_confirmation_stop")
        self.assertIsNone(backend.tactic_confirmation.pending_tactic)
        self.assertEqual(len(backend.ledger.transitions), transitions_before)
        self.assertEqual(backend.ledger.transitions[-1].reward, reward_before)
        self.assertIn("tactic_confirmation_cleared",
                      [event["record"]["event"] for event in backend.events if event["event"] == "tactic_confirmation"])

    def test_explicit_light_wait_uses_tactic_slot_3_but_submits_physical_none(self):
        backend = self.backend(rows(enemy_death=None), control_profile="mobile_defense_light",
                               start_protocol="armed_commit_v2", movement_decision_seconds=.25,
                               sprint_decision_seconds=.6, light_wait_seconds=1.0,
                               light_wait_mode="explicit")
        self.step(backend, chosen=(0, 0, 3))
        self.assertEqual(backend.local.runtime.submissions[-1].tactic, 0)
        decision = next(event for event in reversed(backend.events)
                        if event["event"] == "actuator_decision")
        self.assertEqual(decision["sampled_action"], (0, 0, 3))
        self.assertEqual(decision["physical_action"], (0, 0, 0))
        self.assertEqual(backend.episode_stats["light_wait_requests"], 1)
        self.assertEqual(backend.episode_stats["light_requests"], 0)

    def test_explicit_light_wait_stays_closed_when_current_light_mapping_is_unknown(self):
        source = rows(enemy_death=None)
        for key in ("animation_internal_id", "animation_a", "animation_b"):
            source[0]["slots"][0][key] = 70000
        backend = self.backend(source, control_profile="mobile_defense_light", start_protocol="armed_commit_v2",
                               movement_decision_seconds=.25, sprint_decision_seconds=.6,
                               light_wait_seconds=1.0, light_wait_mode="explicit")
        mask = backend.action_masks()
        self.assertTrue(mask[14])
        self.assertFalse(mask[15])

    def test_light_wait_disabled_preserves_cadence_schema_and_scope_rejects_invalid_profile(self):
        backend = self.backend(control_profile="mobile_defense_light", start_protocol="armed_commit_v2",
                               movement_decision_seconds=.25, sprint_decision_seconds=.6)
        self.assertEqual(backend.current.observation.shape, (7926,))
        self.assertFalse(backend.light_wait.enabled)
        with self.assertRaisesRegex(ValueError, "requires mobile_defense_light"):
            self.backend(control_profile="roll_defense", start_protocol="armed_commit_v2",
                         movement_decision_seconds=.25, sprint_decision_seconds=.6,
                         light_wait_seconds=1.0, light_wait_mode="explicit")

if __name__ == "__main__":
    unittest.main()

class ForcedNoneSamplingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames = FrameData.load()

    def backend(self, source=None, **kwargs):
        return FullPVPTests.backend(self, source, **kwargs)

    def _maintenance_frame(self):
        backend = self.backend(rows(enemy_death=None))
        backend._learner_recovery = dict(started_at=backend.current.sampled_at,
            sequence=backend.local.row["sequence"], identities=[11, 12], round_id=backend.partner.round,
            reason="own_lock_lost", worker_started=False, completed_at=None, waiting=None)
        backend.local.tick()
        backend.ledger.current = backend._combat_frame(backend.local.row)
        backend.current = backend._frame(backend.local.row)
        return backend

    def test_saved_maintenance_none_commit_uses_existing_no_submit_step(self):
        backend = self._maintenance_frame()
        self.assertEqual(backend._saved_sampling_control["mode"], "maintenance_live")
        self.assertFalse(backend._saved_sampling_control["control_available"])
        mask = backend.action_masks()
        self.assertEqual(np.flatnonzero(mask).tolist(), [0, 9, 12])
        token = backend.prepare_forced_none_sampling(mask, decision_committed_at=backend.current.sampled_at + .001)
        self.assertIsNotNone(token)
        backend.verify_forced_none_sampling(token, action=np.array((0, 0, 0)),
            log_probability=0., mask=mask, inference_completed_at=backend.current.sampled_at + .035)
        backend.record_policy_sample(np.array((0, 0, 0)), 0., .2, mask, "frozen",
            token["decision_committed_at"])
        backend.emit_forced_none_sampling(token, inference_completed_at=backend.current.sampled_at + .035)
        backend.step(np.array((0, 0, 0)))
        self.assertEqual(backend.local.runtime.submissions, [])
        event = [event for event in backend.events if event["event"] == "maintenance_None_transition"][-1]
        self.assertFalse(event["actual_request_submitted"])
        timing = [event for event in backend.events if event["event"] == "forced_none_sampling_timing"][-1]
        self.assertLess(timing["decision_committed_at"], timing["inference_completed_at"])

    def test_recovery_change_after_commit_fails_closed_without_sample(self):
        backend = self._maintenance_frame()
        mask = backend.action_masks()
        token = backend.prepare_forced_none_sampling(mask, decision_committed_at=backend.current.sampled_at + .001)
        backend._learner_recovery = None
        with self.assertRaisesRegex(ExternalInterruption, "D_forced_None_sampling_proof_lost"):
            backend.verify_forced_none_sampling(token, action=np.array((0, 0, 0)),
                log_probability=0., mask=mask, inference_completed_at=backend.current.sampled_at + .035)
        self.assertIsNone(backend.sample)
        self.assertEqual(backend.local.runtime.submissions, [])

    def test_tail_notice_after_source_frame_does_not_create_earlier_commit(self):
        backend = self.backend(rows(enemy_death=None))
        backend._begin_drain("fixture")
        mask = backend.action_masks()
        self.assertEqual(np.flatnonzero(mask).tolist(), [0, 9, 12])
        self.assertIsNone(backend.prepare_forced_none_sampling(
            mask, decision_committed_at=backend.current.sampled_at + .001))

    def _disabled_tail_frame(self):
        backend = self.backend(rows({15: (93, 14)}, enemy_death=None))
        backend._begin_drain("fixture")
        backend.local.tick()
        backend.ledger.current = backend._combat_frame(backend.local.row)
        backend.current = backend._frame(backend.local.row)
        self.assertEqual(backend._saved_sampling_control["mode"], "disabled_tail")
        return backend

    def test_observed_released_tail_commits_none_and_keeps_final_damage(self):
        backend = self._disabled_tail_frame()
        mask = backend.action_masks()
        token = backend.prepare_forced_none_sampling(mask, decision_committed_at=backend.current.sampled_at + .001)
        self.assertEqual(token["scope"], "disabled_tail")
        backend.verify_forced_none_sampling(token, action=np.array((0, 0, 0)),
            log_probability=0., mask=mask, inference_completed_at=backend.current.sampled_at + .055)
        backend.record_policy_sample(np.array((0, 0, 0)), 0., .2, mask, "frozen",
                                    token["decision_committed_at"])
        result = backend.step(np.array((0, 0, 0)))
        self.assertLess(result.reward, 0.)
        self.assertFalse(result.terminated)
        self.assertEqual(backend.local.runtime.submissions, [])

    def test_tail_control_reenabled_or_non_none_result_loses_proof(self):
        for change in ("runtime", "pending", "action", "logp", "source", "live_tail"):
            with self.subTest(change=change):
                backend = self._disabled_tail_frame()
                mask = backend.action_masks()
                token = backend.prepare_forced_none_sampling(mask, decision_committed_at=backend.current.sampled_at + .001)
                action, logp = np.array((0, 0, 0)), 0.
                if change == "runtime": backend.local.runtime.state["enabled"] = True
                if change == "pending": backend.local.runtime.state["pending"] = {"space": True}
                if change == "action": action[2] = 1
                if change == "logp": logp = -.2
                if change == "source": token["source_at"] -= .05
                if change == "live_tail":
                    backend._time_limit_requested = backend._alive_settlement_privilege = True
                with self.assertRaisesRegex(ExternalInterruption, "D_forced_None_sampling_proof_lost"):
                    backend.verify_forced_none_sampling(token, action=action, log_probability=logp,
                        mask=mask, inference_completed_at=backend.current.sampled_at + .055)
                self.assertIsNone(backend.sample)
                self.assertEqual(backend.local.runtime.submissions, [])

    def test_combat_unique_none_does_not_use_tail_commit(self):
        backend = self.backend(rows(enemy_death=None))
        mask = np.zeros(sum(backend.action_space.nvec), dtype=bool)
        mask[[0, 9, 12]] = True
        self.assertIsNone(backend.prepare_forced_none_sampling(
            mask, decision_committed_at=backend.current.sampled_at + .001))
