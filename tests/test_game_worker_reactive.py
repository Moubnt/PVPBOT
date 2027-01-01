"""Worker integration with fake observations/runtime only; no game IO imports."""
from copy import deepcopy
import json

import pytest

from pvpbot2.input_runtime import DIRECTIONS
from scripts.game_worker import COMMAND_SCHEMA, REACTIVE_STYLES, WorkerCore


class FakeFrames:
    version = "fixture-two-hit"

    def describe(self, animation_id, phase):
        assert animation_id == 27032000 and phase == 0.
        return {"animation_known": True, "attacks_known": True,
                "attack_windows": [{"end_seconds": .4}, {"end_seconds": .7}],
                "bullet_spawn_windows": [], "bullet_spawn_history": []}


class FakeRuntime:
    def __init__(self):
        self.fault_reason = None
        self.enabled = False
        self.held, self.pending, self.actions, self.script_actions, self.calls = set(), {}, [], [], []

    def pause_policy(self, reason):
        self.calls.append(("pause", reason))
        self.enabled = False
        self.held.clear()
        self.pending.clear()

    def request_stop(self, reason):
        self.calls.append(("stop", reason))
        self.enabled = False
        self.held.clear()
        self.pending.clear()

    def resume_policy(self):
        self.calls.append(("resume",))
        self.enabled = True

    def heartbeat(self):
        self.calls.append(("heartbeat",))

    def snapshot(self):
        return dict(enabled=self.enabled, held=sorted(self.held), pending=dict(self.pending),
                    fault_reason=self.fault_reason)

    def submit(self, action):
        action.validate()
        assert self.enabled
        self.actions.append(action)
        self.held.difference_update({"w", "a", "s", "d"})
        self.held.update(DIRECTIONS[action.direction])
        if action.sprint == 2:
            self.held.discard("space")

    def submit_script_key(self, request):
        self.script_actions.append(request)


class Harness:
    def __init__(self, frames=True):
        self.now, self.seq = 1., 0
        self.runtime, self.events, self.private, self.launched = FakeRuntime(), [], [], []
        self.core = WorkerCore(run_id="fixture", node_id="peer", runtime=self.runtime,
            launch_maintenance=lambda *args: self.launched.append(args), cancel_maintenance=lambda: None,
            log=self.events.append, private_log=self.private.append, clock=lambda: self.now,
            reactive_frames=FakeFrames() if frames else None)
        self.core.on_sample(self.row())

    def row(self, distance=1.2, enemy_phase=.75):
        base = dict(valid=True, sample_ended=self.now, hp=100., max_hp=100.,
                    position_y=0., position_z=0., facing_z=0.,
                    animation_a=27032000, animation_b=0, animation_internal_id=27032000,
                    animation_clock_observed=True, animation_elapsed_seconds=enemy_phase,
                    animation_duration_seconds=1.5)
        return {"sequence": self.seq, "read_ended": self.now, "interval_s": .05, "external_gap": False,
                "slots": [{**base, "local_id": 1, "position_x": 0., "facing_x": 1.,
                           "locked": True, "lock_target_observed": True, "lock_target_handle": 2},
                          {**base, "local_id": 2, "position_x": distance, "facing_x": -1.}]}

    def command(self, seq, mode, round_id=0, **args):
        return dict(schema=COMMAND_SCHEMA, run_id="fixture", command_seq=seq,
                    round_id=round_id, mode=mode, args=args)

    def start(self, style, **options):
        assert self.core.handle_command(self.command(1, "prepare"))
        self.core.maintenance_finished(1, "prepare", dict(success=True, correct_lock=True,
                                                         valid_pair=True, death_animations_clear=True))
        args = dict(style=style, seed=984731, duration_s=2., tail_s=.5,
                    frozen_config=({"initial_tactic_delay_s": [.01, .01],
                                    "tactic_interval_s": [.05, .05], "move_interval_s": [.05, .05]}
                                   if style in {"random_mobile_light_roll_v1", "random_mobile_light_roll_jump_v1", "random_mobile_light_roll_no_chase_v1", "random_mobile_retreat_roll_v1"} else
                                   {"start_delay_s": [.01, .01]}))
        if style == "defense_random_light":
            args["frozen_config"]["blank_probability"] = 0.
        args.update(options)
        return self.core.handle_command(self.command(2, "opponent", round_id=1, **args))

    def tick(self, *, mutate=None, **kwargs):
        self.now = round(self.now + .05, 8)
        self.seq += 1
        row = self.row(**kwargs)
        if mutate is not None:
            mutate(row)
        self.core.on_sample(row)
        return row


@pytest.mark.parametrize("style", sorted(REACTIVE_STYLES - {"close_mixed_attacks", "close_mixed_release_focus_v1", "close_mixed_timing_focus_v1", "close_backstep_r1_only_v1", "close_mixed_hands_v1", "close_mixed_hands_v2", "close_mixed_hands_mobile_v1", "twohand_greatsword_mobile_v1", "random_mobile_light_roll_v1", "random_mobile_light_roll_jump_v1", "random_mobile_light_roll_no_chase_v1", "random_mobile_retreat_roll_v1", "stationary_light_spam_v1", "stationary_light_roll_stamina_v2", "stationary_light_roll_distance_stamina_v3"}))
def test_all_styles_dispatch_local_movement_and_light_without_macros(style):
    h = Harness()
    assert h.start(style)
    h.tick(distance=6.)
    assert h.runtime.held == (set() if style in {"stationary_r1_followup", "stationary_r1_followup_mixed",
                                                  "stationary_r1_followup_reengage"} else {"w"})
    h.tick(distance=1.2)
    request = h.runtime.actions[-1]
    assert (request.direction, request.sprint, request.tactic) == (0, 0, 2)
    assert h.runtime.held == set()
    assert request.policy_version == ("defense-random-light-v1" if style == "defense_random_light"
                                      else "stationary-r1-followup-mixed-v1-private-5to9-1p5to3"
                                      if style == "stationary_r1_followup_mixed"
                                      else "stationary-r1-followup-reengage-v1-close-1p5-diagnostic-12"
                                      if style == "stationary_r1_followup_reengage"
                                      else "stationary-r1-followup-v1-observed-27032000-to-27032010"
                                      if style == "stationary_r1_followup"
                                      else "pressure-r1-followup-committed-v1-observed-27032000-to-27032010"
                                      if style == "pressure_r1_followup_committed"
                                      else "pressure-r1-followup-v1-observed-27032000-to-27032010"
                                      if style == "pressure_r1_followup"
                                      else "spacing-punish-v2-f27-recovery-ids-only" if style == "spacing_punish_v2"
                                      else "stationary-light-roll-v1-private-85-light-15-forward-roll-no-chase-delay"
                                      if style == "stationary_light_roll_v1"
                                      else "frozen-opponents-v1")
    assert request.request_id == "fixture:1:2:frozen"
    assert request.sampled_log_prob is None  # scripted opponent is never a learner PPO sample


def test_spacing_observes_all_current_attack_segments_not_inter_segment_gap():
    h = Harness()
    assert h.start("spacing_punish")
    h.tick(enemy_phase=.5)
    assert (h.runtime.actions[-1].direction, h.runtime.actions[-1].tactic) == (3, 0)
    h.tick(enemy_phase=.75)
    assert (h.runtime.actions[-1].direction, h.runtime.actions[-1].tactic) == (0, 2)


def test_pending_light_is_not_resubmitted_and_none_releases_previous_movement():
    h = Harness()
    assert h.start("pressure")
    h.tick(distance=6.)
    h.runtime.pending["light"] = "existing-pulse"
    h.tick(distance=1.2)
    assert h.runtime.actions[-1].tactic == 0
    assert h.runtime.held == set()
    assert h.runtime.pending == {"light": "existing-pulse"}


@pytest.mark.parametrize("unknown", ["geometry", "lock", "stale_slot"])
def test_unknown_or_stale_fields_release_prior_movement_without_invented_inputs(unknown):
    h = Harness()
    assert h.start("pressure")
    h.tick(distance=6.)
    def mutate(row):
        if unknown == "geometry":
            row["slots"][1]["facing_x"] = None
        elif unknown == "lock":
            row["slots"][0]["lock_target_handle"] = 99
        else:
            row["slots"][1]["sample_ended"] -= .08
    h.tick(distance=6., mutate=mutate)
    if unknown == "lock":
        assert h.core.phase == "lock_recovery"
        assert not h.runtime.enabled and h.launched[-1][0] == "relock"
        assert h.runtime.held == set()
        return
    assert (h.runtime.actions[-1].direction, h.runtime.actions[-1].sprint,
            h.runtime.actions[-1].tactic) == (0, 0, 0)
    assert h.runtime.held == set()


def test_finite_tail_releases_movement_and_sprint_but_keeps_hp_sampling():
    h = Harness()
    assert h.start("delay_mix", duration_s=.2, tail_s=.1)
    h.tick(distance=6.)
    h.runtime.held.add("space")
    h.runtime.pending["light"] = "last-scheduled-release"
    h.tick(distance=6.)  # tail starts at 1.1
    assert h.core.phase == "draining"
    assert h.runtime.held == set()
    assert h.runtime.pending == {"light": "last-scheduled-release"}
    h.tick(mutate=lambda row: row["slots"][0].update(hp=93.))
    transitions = [event for event in h.events if event["event"] == "combat_transition"]
    assert transitions[-1]["self_damage"] == 7.
    count = len(h.runtime.actions)
    h.tick()
    assert h.core.phase == "terminal"
    assert h.core.terminal["kind"] == "trial_complete"
    assert len(h.runtime.actions) == count
    assert not h.runtime.enabled


@pytest.mark.parametrize("kind", ["death", "gap", "lease", "stop"])
def test_existing_terminal_and_stop_paths_precede_reactive_action(kind):
    h = Harness()
    assert h.start("pressure")
    h.tick(distance=6.)
    count = len(h.runtime.actions)
    if kind == "death":
        h.tick(mutate=lambda row: row["slots"][1].update(hp=0., animation_a=60502))
        assert h.core.terminal["enemy_damage"] == 100.
        assert [event["event"] for event in h.events][-2:] == ["combat_transition", "terminal_recorded"]
    elif kind == "gap":
        h.tick(mutate=lambda row: row.update(external_gap=True))
        assert h.core.error == "observation_external_interruption"
    elif kind == "lease":
        h.runtime.fault_reason = "control_lease_invalid:fixture"
        h.tick()
        assert h.core.error == "runtime_fault:control_lease_invalid:fixture"
    else:
        assert h.core.handle_command(h.command(3, "stop", round_id=1))
        h.tick()
        assert h.core.should_stop
    assert len(h.runtime.actions) == count
    assert h.runtime.held == set()
    assert not h.runtime.enabled


def test_new_styles_require_preloaded_frames_before_enabling_policy():
    h = Harness(frames=False)
    assert not h.start("pressure")
    assert "--enable-reactive-opponents" in h.core.error
    assert not any(call[0] == "resume" for call in h.runtime.calls)
    assert not h.runtime.actions


@pytest.mark.parametrize("options", [
    {"frozen_config": []}, {"frozen_config": {"unknown_field": 1}},
    {"frozen_config": {"start_delay_s": [0, 0]}}, {"seed": True},
    {"blank_probability": .5}, {"duration_s": float("inf")},
])
def test_invalid_reactive_configuration_stops_before_control(options):
    h = Harness()
    assert not h.start("pressure", **options)
    assert h.core.error.startswith("invalid_opponent_config:")
    assert not any(call[0] == "resume" for call in h.runtime.calls)


def test_private_config_is_recorded_without_entering_status_or_mutating_slots():
    h = Harness()
    assert h.start("delay_mix")
    h.now += .05
    h.seq += 1
    row = h.row()
    original = deepcopy(row)
    h.core.on_sample(row)
    assert row == original
    metadata = h.private[0]["frozen_metadata"]
    assert metadata["version"] == "frozen-opponents-v1"
    assert metadata["frame_data_version"] == "fixture-two-hit"
    assert metadata["seed"] == 984731 and metadata["live_calibrated"] is False
    assert h.private[0]["exclude_from_policy_inputs"] is True
    serialized = json.dumps(h.core.status([]))
    for forbidden in ("984731", "seed", "frozen_config", "next_attack", "start_delay", "burst_remaining"):
        assert forbidden not in serialized


def test_defense_blank_tail_and_final_counts_are_private_and_not_forged_requests():
    h = Harness()
    assert h.start("defense_random_light", duration_s=.3, tail_s=.1,
                   frozen_config={"start_delay_s": [.01, .01], "defense_interval_s": [1., 1.],
                                  "blank_probability": 1.})
    for _ in range(6):
        h.tick()
    assert h.core.phase == "terminal" and h.core.terminal["kind"] == "trial_complete"
    assert all(action.tactic == 0 for action in h.runtime.actions)
    assert not h.runtime.enabled and not h.runtime.held
    finished = [p for p in h.private if p.get("event") == "defense_opponent_finished"]
    assert len(finished) == 1
    metadata = finished[0]["frozen_metadata"]
    assert metadata["version"] == "defense-random-light-v1"
    assert (metadata["attempted_opportunities"], metadata["blank_opportunities"], metadata["requested_lights"]) == (1, 1, 0)
    assert metadata["config"]["defense_interval_s"] == (1., 1.)
    public = json.dumps(h.core.status([]))
    for forbidden in ("blank_probability", "seed", "next_attack", "attempted_opportunities", "blank_opportunities"):
        assert forbidden not in public
    # Tail observations still include real damage, while no future plan leaks.
    assert len([e for e in h.events if e['event'] == 'combat_transition']) == 6


@pytest.mark.parametrize("reason", ["stop", "gap", "death", "receipt_death"])
def test_defense_private_counts_survive_early_stop_without_extra_action(reason):
    h = Harness()
    assert h.start("defense_random_light", require_terminal_receipt=reason == "receipt_death")
    h.tick()
    actions = len(h.runtime.actions)
    if reason == "stop":
        assert h.core.handle_command(h.command(3, "stop", round_id=1))
    elif reason == "gap":
        h.tick(mutate=lambda row: row.update(external_gap=True))
    else:
        h.tick(mutate=lambda row: row["slots"][1].update(hp=0., animation_a=60502))
    assert len(h.runtime.actions) == actions and not h.runtime.enabled
    finished = [p for p in h.private if p.get("event") == "defense_opponent_finished"]
    assert len(finished) == 1
    assert finished[0]["frozen_metadata"]["requested_lights"] == 1
    if reason == "receipt_death":
        assert h.core.phase == "death_draining"
        assert h.core.drain_proof['queue_cancellation'] == 'runtime.pause_policy_completed'
        assert h.core.final_receipt_id is None


def test_defense_default_config_and_preload_requirement():
    from scripts.game_worker import ReactiveFrozenScript
    script = ReactiveFrozenScript({'style':'defense_random_light','seed':11,'duration_s':30,'tail_s':2},0.,FakeFrames())
    metadata = script.private_metadata()
    assert metadata['config']['start_delay_s'] == (.25, 2.8)
    assert metadata['config']['defense_interval_s'] == (.95, 1.5)
    assert metadata['config']['blank_probability'] == .2
    assert script.end == 28. and script.tail_end == 30.
    h = Harness(frames=False)
    assert not h.start('defense_random_light')
    assert '--enable-reactive-opponents' in h.core.error


def test_pressure_r1_followup_final_audit_counts_only_observed_second_animation():
    h = Harness()
    assert h.start('pressure_r1_followup', frozen_config={
        'start_delay_s': [.01, .01], 'pressure_interval_s': [1., 1.]})
    h.tick(enemy_phase=.1)   # first request; pre-request source is not proof
    h.tick(enemy_phase=.5)   # actual locally observed first Light
    h.tick(enemy_phase=.75)  # measured source phase permits follow-up request
    assert [action.tactic for action in h.runtime.actions].count(2) == 2
    h.tick(distance=1.0, mutate=lambda row: row['slots'][0].update(
        animation_internal_id=27032010, animation_a=27032010, animation_b=27032010,
        animation_elapsed_seconds=.05))
    assert h.core.handle_command(h.command(3, 'stop', round_id=1))
    finished = [row for row in h.private if row.get('event') == 'pressure_r1_followup_finished']
    assert len(finished) == 1
    followup = finished[0]['frozen_metadata']['r1_followup']
    assert followup['followup_requests'] == 1
    assert followup['observed_second_hits'] == 1
    assert followup['max_requested_lights_per_burst'] == 2


def test_mixed_stationary_phase_history_is_finalized_only_in_private_audit():
    h = Harness()
    assert h.start('stationary_r1_followup_mixed', duration_s=.3, tail_s=.1, frozen_config={
        'start_delay_s': [.01, .01], 'blank_probability': 1.,
        'stationary_phase_s': [5., 5.], 'pursuit_phase_s': [1.5, 1.5]})
    for _ in range(6): h.tick()
    finished = [row for row in h.private if row.get('event') == 'stationary_r1_followup_mixed_finished']
    assert len(finished) == 1
    history = finished[0]['frozen_metadata']['mixed_schedule']['phase_history']
    assert history == [{'phase': 'stationary', 'started_at': 1., 'ended_at': 1.3, 'movement_requests': 0}]
    public = json.dumps(h.core.status([]))
    for private in ('mixed_schedule', 'stationary_phase_s', 'pursuit_phase_s'):
        assert private not in public


def test_reengage_adapter_keeps_walking_after_private_far_diagnostic_then_resumes_only_at_close():
    h = Harness()
    assert h.start('stationary_r1_followup_reengage', frozen_config={
        'start_delay_s': [.01, .01], 'blank_probability': 0., 'stationary_phase_s': [5., 5.],
        'pursuit_diagnostic_after_s': .1})
    h.core._script._opponent._reengage_phase_deadline = 1.05
    h.tick(distance=6.)
    assert h.core.phase == 'opponent'
    assert h.runtime.actions[-1].direction == 1 and h.runtime.actions[-1].tactic == 0
    h.tick(distance=6.)
    h.tick(distance=6.)
    h.tick(distance=6.)
    metadata = h.core._script.private_metadata()['reengage_schedule']
    assert h.core.should_stop is False and metadata['not_reached_within_window'] is True
    assert metadata['phase_history'][-1]['phase'] == 'pursuit'
    public = json.dumps(h.core.status([]))
    for private in ('reengage_schedule', 'reengage_close_distance', 'not_reached_within_window'):
        assert private not in public
    h.tick(distance=1.5)
    assert h.runtime.actions[-1].direction == 0 and h.runtime.actions[-1].tactic == 2


def test_close_mixed_script_key_uses_worker_owned_runtime_and_final_audit_stays_private():
    h = Harness()
    assert h.start('close_mixed_attacks', frozen_config={
        'start_delay_s': [.01, .01], 'inter_action_s': [.35, .35]})
    paper = h.core._script._opponent
    paper._close_bag = ['r2_hold']
    h.tick(distance=1.0, mutate=lambda row: row['slots'][0].update(
        animation_internal_id=10000000, animation_a=10000000, animation_b=10000000,
        animation_elapsed_seconds=.1))
    assert h.runtime.actions[-1].tactic == 0
    assert len(h.runtime.script_actions) == 1
    request = h.runtime.script_actions[0]
    assert (request.key, request.duration_s) == ('heavy', 1.6)
    assert h.core.handle_command(h.command(3, 'stop', round_id=1))
    finished = [row for row in h.private if row.get('event') == 'close_mixed_attacks_finished']
    assert len(finished) == 1
    audit = finished[0]['frozen_metadata']['close_mixed_attacks']
    assert audit['planned_input_counts'] == {'r2_hold': 1}
    public = json.dumps(h.core.status([]))
    for private in ('close_mixed_attacks', 'planned_input_counts', 'plan_and_observation_audit'):
        assert private not in public


def test_mobile_mixed_hands_uses_existing_script_runtime_and_private_finished_audit():
    h = Harness()
    assert h.start('close_mixed_hands_mobile_v1', frozen_config={
        'start_delay_s': [.01, .01], 'inter_action_s': [.35, .35]})
    paper = h.core._script._opponent
    paper._close_bag = ['r2_hold']
    h.tick(distance=1.0, mutate=lambda row: row['slots'][0].update(
        animation_internal_id=2000000, animation_a=2000000, animation_b=2000000,
        animation_elapsed_seconds=.1))
    assert h.runtime.actions[-1].tactic == 0
    assert [(request.key, request.duration_s) for request in h.runtime.script_actions] == [('heavy', 1.6)]
    assert h.core.handle_command(h.command(3, 'stop', round_id=1))
    finished = [row for row in h.private if row.get('event') == 'close_mixed_hands_mobile_finished']
    assert len(finished) == 1
    metadata = finished[0]['frozen_metadata']
    assert metadata['close_mixed_hands_mobile']['bag_weights']['r1_pair'] == 2
    assert metadata['close_mixed_attacks']['planned_input_counts'] == {'r2_hold': 1}
    public = json.dumps(h.core.status([]))
    for private in ('close_mixed_hands_mobile', 'r1_pair', 'planned_input_counts', 'plan_and_observation_audit'):
        assert private not in public


def test_release_focus_reuses_close_mixed_worker_lifecycle_and_keeps_weight_private():
    h = Harness()
    assert h.start('close_mixed_release_focus_v1', frozen_config={
        'start_delay_s': [.01, .01], 'inter_action_s': [.35, .35]})
    paper = h.core._script._opponent
    paper._close_bag = ['r2_tap']
    h.tick(distance=1.0, mutate=lambda row: row['slots'][0].update(
        animation_internal_id=10000000, animation_a=10000000, animation_b=10000000,
        animation_elapsed_seconds=.1))
    assert h.runtime.actions[-1].tactic == 3
    assert h.core.handle_command(h.command(3, 'stop', round_id=1))
    finished = [row for row in h.private if row.get('event') == 'close_mixed_release_focus_finished']
    assert len(finished) == 1
    audit = finished[0]['frozen_metadata']['close_mixed_release_focus']
    assert audit['bag_weights'] == {'r2_tap': 6}
    public = json.dumps(h.core.status([]))
    for private in ('close_mixed_release_focus', 'bag_weights', 'r2_tap_total_per_bag'):
        assert private not in public


def test_timing_focus_builder_reuses_runtime_and_keeps_bag_private():
    h = Harness()
    assert h.start('close_mixed_timing_focus_v1', frozen_config={
        'start_delay_s': [.01, .01], 'inter_action_s': [.35, .35]})
    paper = h.core._script._opponent
    paper._close_bag = ['backstep_r1']
    h.tick(distance=1.0, mutate=lambda row: row['slots'][0].update(
        animation_internal_id=10000000, animation_a=10000000, animation_b=10000000,
        animation_elapsed_seconds=.1))
    assert (h.runtime.actions[-1].direction, h.runtime.actions[-1].tactic) == (0, 1)
    assert h.runtime.script_actions == []
    assert h.core.handle_command(h.command(3, 'stop', round_id=1))
    finished = [row for row in h.private if row.get('event') == 'close_mixed_timing_focus_finished']
    assert len(finished) == 1
    assert finished[0]['exclude_from_policy_inputs'] is True
    assert finished[0]['frozen_metadata']['close_mixed_timing_focus']['bag_weights'] == {
        'backstep_r1': 6, 'run_r1': 3, 'r2_tap': 3}
    public = json.dumps(h.core.status([]))
    for private in ('close_mixed_timing_focus', 'bag_weights', 'total_per_bag', 'plan_and_observation_audit'):
        assert private not in public


def test_random_mobile_style_uses_existing_worker_runtime_and_writes_only_private_final_plan_audit():
    h = Harness()
    assert h.start('random_mobile_light_roll_v1', frozen_config={
        'initial_tactic_delay_s': [.01, .01], 'tactic_interval_s': [.05, .05],
        'move_interval_s': [.05, .05], 'light_probability': 1., 'roll_probability': 0.})
    h.tick(distance=4.)
    first = h.runtime.actions[-1]
    assert first.direction in range(1, 9) and (first.sprint, first.tactic) == (1, 0)
    # The script returns only the same ActionRequest triple; it has no macro
    # scheduler and never asks the worker for Heavy/Jump/Skill.
    h.tick(distance=1.2)
    second = h.runtime.actions[-1]
    assert second.direction in range(1, 9) and second.tactic in {0, 1, 2}
    assert not h.runtime.script_actions
    assert h.core.handle_command(h.command(3, 'stop', round_id=1))
    finished = [row for row in h.private if row.get('event') == 'random_mobile_light_roll_finished']
    assert len(finished) == 1
    metadata = finished[0]['frozen_metadata']
    assert metadata['style'] == 'random_mobile_light_roll_v1'
    assert metadata['random_mobile_light_roll']['private_only'] is True
    public = json.dumps(h.core.status([]))
    for private in ('random_mobile_light_roll', 'planned_input_counts', 'seed', 'tactic_interval_s'):
        assert private not in public


def test_random_mobile_jump_style_uses_existing_script_scheduler_and_private_body_audit():
    h = Harness()
    assert h.start('random_mobile_light_roll_jump_v1', frozen_config={
        'initial_tactic_delay_s': [.01, .01], 'tactic_interval_s': [.05, .05],
        'move_interval_s': [.05, .05], 'light_probability': 0., 'roll_probability': 0.,
        'jump_probability': 1., 'body_observation_timeout_s': .2})
    h.tick(distance=1.2)
    assert h.runtime.actions[-1].tactic == 0
    assert len(h.runtime.script_actions) == 1
    assert h.runtime.script_actions[-1].key == 'jump'
    # Same body does not send another Jump while the previous request awaits a
    # later observed local body or its private deadline.
    h.tick(distance=1.2)
    assert len(h.runtime.script_actions) == 1
    assert h.core.handle_command(h.command(3, 'stop', round_id=1))
    finished = [row for row in h.private if row.get('event') == 'random_mobile_light_roll_jump_finished']
    assert len(finished) == 1
    metadata = finished[0]['frozen_metadata']
    assert metadata['style'] == 'random_mobile_light_roll_jump_v1'
    audit = metadata['random_mobile_light_roll_jump']
    assert audit['private_only'] is True
    assert audit['planned_input_counts']['jump'] == 1
    public = json.dumps(h.core.status([]))
    for private in ('random_mobile_light_roll_jump', 'plan_and_observation_audit', 'seed'):
        assert private not in public


def test_random_mobile_combat_style_uses_existing_runtime_without_jump_and_writes_private_audit():
    h = Harness()
    assert h.start('random_mobile_light_roll_no_chase_v1', frozen_config={
        'initial_tactic_delay_s': [.01, .01], 'tactic_interval_s': [.05, .05],
        'move_interval_s': [.05, .05], 'run_interval_s': [.05, .05],
        'light_probability': 1., 'roll_probability': 0., 'run_probability': 0.})
    h.tick(distance=30.)
    request = h.runtime.actions[-1]
    assert request.direction in range(1, 9) and (request.sprint, request.tactic) == (0, 2)
    assert h.runtime.script_actions == []
    assert h.core.handle_command(h.command(3, 'stop', round_id=1))
    finished = [row for row in h.private if row.get('event') == 'random_mobile_light_roll_no_chase_finished']
    assert len(finished) == 1
    metadata = finished[0]['frozen_metadata']
    assert metadata['random_mobile_light_roll_no_chase']['tactic_distance_gated'] is False
    assert metadata['random_mobile_light_roll_no_chase']['private_only'] is True
    assert 'random_mobile_light_roll_no_chase' not in json.dumps(h.core.status([]))


def test_stationary_light_spam_uses_existing_light_runtime_and_private_observation_audit():
    h = Harness()
    assert h.start('stationary_light_spam_v1')
    h.tick(distance=30.)
    request = h.runtime.actions[-1]
    assert (request.direction, request.sprint, request.tactic) == (0, 0, 2)
    assert h.runtime.held == set() and h.runtime.script_actions == []
    h.tick(distance=30., mutate=lambda row: row['slots'][0].update(
        animation_internal_id=27032010, animation_a=27032010, animation_b=27032010,
        animation_elapsed_seconds=.01))
    assert h.core.handle_command(h.command(3, 'stop', round_id=1))
    finished = [row for row in h.private if row.get('event') == 'stationary_light_spam_finished']
    assert len(finished) == 1
    audit = finished[0]['frozen_metadata']['stationary_light_spam']
    assert audit['requested_lights'] == 2
    assert audit['observed_local_animation_ids'] == {27032010: 1}
    assert audit['private_only'] is True
    assert 'stationary_light_spam' not in json.dumps(h.core.status([]))
