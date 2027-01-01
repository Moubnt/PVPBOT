"""Receipt-gated D tails with synthetic local observations and fake inputs."""
from copy import deepcopy

import pytest

from scripts.game_worker import COMMAND_SCHEMA, WorkerCore


class Runtime:
    def __init__(self):
        self.enabled = False
        self.fault_reason = None
        self.held, self.pending, self.queue, self.calls = [], {}, [], []

    def pause_policy(self, reason):
        self.enabled = False
        self.held.clear()
        self.pending.clear()
        self.queue.clear()
        self.calls.append(("pause", reason))

    def resume_policy(self):
        self.enabled = True
        self.calls.append(("resume",))

    def request_stop(self, reason):
        self.pause_policy(reason)
        self.calls.append(("stop", reason))

    def heartbeat(self):
        self.calls.append(("heartbeat",))

    def submit(self, action):
        assert self.enabled
        self.calls.append(("submit", action))

    def snapshot(self):
        return dict(enabled=self.enabled, fault_reason=self.fault_reason,
                    held=list(self.held), pending=dict(self.pending))


class Harness:
    def __init__(self, **args):
        self.now, self.seq = 10., 0
        self.runtime, self.events, self.launched, self.cancelled = Runtime(), [], [], []
        self.core = WorkerCore(run_id="D-test", node_id="peer", runtime=self.runtime,
            launch_maintenance=lambda *args: self.launched.append(args),
            cancel_maintenance=lambda: self.cancelled.append(True), log=self.events.append,
            clock=lambda: self.now)
        self.core.on_sample(self.row())
        assert self.core.handle_command(self.command(1, "prepare"))
        self.prepared(1)
        options = dict(style="passive", duration_s=30, require_terminal_receipt=True)
        options.update(args)
        self.started = self.core.handle_command(self.command(2, "opponent", round_id=1, **options))

    def row(self):
        return dict(sequence=self.seq, read_ended=self.now, interval_s=.05, external_gap=False,
            slots=[dict(valid=True, local_id=actor + 1, hp=100, max_hp=100,
                lock_target_handle=2 - actor, animation_a=10000000, animation_b=10000000,
                animation_internal_id=10000000, animation_clock_observed=True,
                animation_elapsed_seconds=.5, animation_duration_seconds=3.) for actor in (0, 1)])

    def command(self, seq, mode, round_id=0, **args):
        return dict(schema=COMMAND_SCHEMA, run_id="D-test", round_id=round_id,
                    command_seq=seq, mode=mode, args=args)

    def tick(self, change=None, dt=.05):
        self.now = round(self.now + dt, 8)
        self.seq += 1
        row = self.row()
        if change:
            change(row)
        self.core.on_sample(row)
        return row

    def death(self, actor=1, *, internal_only=False):
        def change(row):
            row["slots"][actor].update(hp=100 if internal_only else 0,
                animation_internal_id=60502, animation_elapsed_seconds=.033,
                animation_duration_seconds=12.,
                animation_a=10000000 if internal_only else 60502,
                animation_b=10000000 if internal_only else 60502)
        return self.tick(change)

    def prepared(self, seq):
        self.core.maintenance_finished(seq, "prepare", dict(success=True, correct_lock=True,
            valid_pair=True, death_animations_clear=True))

    def ready_to_close(self):
        self.death()
        self.tick()  # observed exit on all channels, rather than HP heal alone
        assert self.core.status([])["death_complete"]


def test_first_internal_death_quiesces_queued_and_held_input_without_closing_round():
    h = Harness()
    h.runtime.held[:] = ["w", "light"]
    h.runtime.pending["light"] = "old-pulse"
    h.runtime.queue.append("not-yet-sent")
    row = h.death(internal_only=True)
    status = h.core.status([])
    assert status["phase"] == "death_draining" and status["final_receipt_id"] is None
    assert status["inputs_disabled"] and status["maintenance_disabled"]
    assert not h.runtime.held and not h.runtime.pending and not h.runtime.queue
    assert h.core.terminal["dead_slots"] == [1]
    assert h.core.terminal["learning_reward"] is False
    assert status["drain"]["observation_sequence"] == status["latest_observation_sequence"] == row["sequence"]
    assert not status["death_complete"]
    before = len([call for call in h.runtime.calls if call[0] == "submit"])
    h.tick()
    assert len([call for call in h.runtime.calls if call[0] == "submit"]) == before
    assert h.core.phase == "death_draining"


def test_tail_damage_and_second_death_are_diagnostics_until_same_round_receipt():
    h = Harness()
    h.death()
    h.tick(lambda row: row["slots"][0].update(hp=60))
    followup = next(event for event in reversed(h.events) if event["event"] == "terminal_followup")
    assert followup["self_damage"] == 40 and followup["diagnostic_only"]
    assert followup["learning_reward"] is False
    h.death(actor=0)
    assert h.core.terminal["dead_slots"] == [0, 1]
    assert not h.core.status([])["death_complete"]
    h.tick()
    assert h.core.status([])["death_complete"]
    command = h.command(3, "close_round", round_id=1, receipt_id="final-ledger-row-17")
    assert h.core.handle_command(command)
    assert h.core.phase == "terminal" and h.core.final_receipt_id == "final-ledger-row-17"
    events = deepcopy(h.events)
    assert not h.core.handle_command(command)  # same sequence is an idempotent no-op
    assert h.events == events and not h.core.should_stop


def test_remote_drain_before_local_death_only_stops_inputs_and_preserves_strict_sampling():
    h = Harness()
    assert h.core.handle_command(h.command(3, "drain", round_id=1))
    proof = deepcopy(h.core.drain_proof)
    assert h.core.terminal is None and not h.core.status([])["death_complete"]
    h.tick()
    assert h.core.phase == "death_draining" and h.core.terminal is None
    assert h.core.handle_command(h.command(4, "drain", round_id=1))
    assert h.core.drain_proof == proof
    h.death(internal_only=True)
    assert h.core.terminal["dead_slots"] == [1]
    assert h.core.terminal["outside_combat"] is False
    h.tick()
    assert h.core.handle_command(h.command(5, "close_round", round_id=1, receipt_id="observed-after-drain"))


@pytest.mark.parametrize("next_mode", ["prepare", "reset", "opponent"])
def test_idle_cannot_bypass_receipt_barrier(next_mode):
    h = Harness()
    h.ready_to_close()
    assert h.core.handle_command(h.command(3, "idle", round_id=1))
    assert h.core.phase == "death_draining"
    count = len(h.launched)
    assert not h.core.handle_command(h.command(4, next_mode, round_id=2 if next_mode == "opponent" else 1,
        style="passive", barrier_id="B1"))
    assert h.core.error == "terminal_receipt_required_before_" + next_mode
    assert len(h.launched) == count and not h.runtime.enabled


def test_receipt_allows_existing_prepare_reset_and_only_then_a_fresh_round():
    h = Harness()
    h.ready_to_close()
    assert h.core.handle_command(h.command(3, "close_round", round_id=1, receipt_id="receipt-1"))
    assert h.core.handle_command(h.command(4, "prepare", round_id=1))
    h.prepared(4)
    assert h.core.handle_command(h.command(5, "reset", round_id=1, barrier_id="paired-B1"))
    h.core.maintenance_finished(5, "reset", dict(success=True, own_e3_cycle_complete=True,
        item_steps=["E+1", "E+2", "E+3"], own_e3_animation_id=50180))
    assert h.core.handle_command(h.command(6, "opponent", round_id=2, style="passive",
                                         require_terminal_receipt=True))
    assert h.core.phase == "opponent" and h.runtime.enabled
    assert h.core.final_receipt_id is None and h.core.drain_proof is None


@pytest.mark.parametrize("receipt", [None, "", "   ", 123])
def test_empty_or_invalid_receipt_cannot_close(receipt):
    h = Harness()
    h.ready_to_close()
    assert not h.core.handle_command(h.command(3, "close_round", round_id=1, receipt_id=receipt))
    assert h.core.final_receipt_id is None and h.core.should_stop


@pytest.mark.parametrize("obstacle", ["still_internal", "no_local_death", "not_draining",
                                      "enabled", "held", "pending", "maintenance"])
def test_close_requires_observed_exit_and_actual_runtime_release(obstacle):
    h = Harness()
    if obstacle == "no_local_death":
        h.core.handle_command(h.command(3, "drain", round_id=1))
    elif obstacle != "not_draining":
        h.ready_to_close()
    if obstacle == "still_internal":
        h.tick(lambda row: row["slots"][1].update(animation_internal_id=60502))
    elif obstacle == "unknown_clock":
        h.tick(lambda row: row["slots"][1].update(animation_clock_observed=False))
    elif obstacle == "enabled":
        h.runtime.enabled = True
    elif obstacle == "held":
        h.runtime.held.append("w")
    elif obstacle == "pending":
        h.runtime.pending["light"] = "not-released"
    elif obstacle == "maintenance":
        h.core.maintenance_active = True
    assert not h.core.handle_command(h.command(4, "close_round", round_id=1, receipt_id="premature"))
    assert h.core.final_receipt_id is None and h.core.should_stop


def test_drain_cancels_maintenance_and_late_result_cannot_reopen_control():
    h = Harness()
    h.core.maintenance_active = True  # injected race with an already running job
    h.core.maintenance_seq = 2
    assert h.core.handle_command(h.command(3, "drain", round_id=1))
    assert not h.core.status([])["maintenance_disabled"]
    h.core.maintenance_finished(2, "prepare", dict(success=False, cancelled=True))
    assert h.core.phase == "death_draining" and not h.core.should_stop
    assert h.core.status([])["maintenance_disabled"] and not h.runtime.enabled


@pytest.mark.parametrize("fault", ["external_gap", "sequence_gap", "unflagged_80ms_gap", "lease"])
def test_tail_observation_or_lease_fault_stops_instead_of_joining_missing_frames(fault):
    h = Harness()
    h.death()
    if fault == "lease":
        h.runtime.fault_reason = "control_lease_invalid:fixture"
        h.tick()
    elif fault == "unflagged_80ms_gap":
        h.tick(dt=.08)
    else:
        h.tick(lambda row: row.update(external_gap=True) if fault == "external_gap" else row.update(sequence=row["sequence"] + 1))
    assert h.core.should_stop and h.core.phase == "external_interrupt"
    assert h.core.final_receipt_id is None and not h.runtime.enabled


def test_stop_has_priority_over_receipt_barrier_and_maintenance():
    h = Harness()
    h.death()
    h.core.maintenance_active = True
    assert h.core.handle_command(h.command(3, "stop", round_id=1))
    assert h.core.should_stop and h.core.phase == "stopping"
    assert h.runtime.calls[-1] == ("stop", "coordinator_stop")


def test_raw_status_keys_are_preserved_for_coordinator_physical_release_proof():
    h = Harness()
    h.ready_to_close()
    status = h.core.status(["w"])
    assert status["os_keys"] == ["w"]  # never replace actual OS evidence with desired empty state
    assert status["runtime"] == h.runtime.snapshot()
    assert status["latest_observation"] is h.core.latest
    assert status["drain_proof_id"] == status["drain"]["proof_id"]


def test_receipt_mode_does_not_turn_script_horizon_into_an_unimplemented_terminal():
    h = Harness(duration_s=.2, tail_s=.1)
    for _ in range(4):
        h.tick()
    assert h.core.error == "receipt_round_script_horizon_exhausted"
    assert h.core.terminal is None and h.core.final_receipt_id is None


def test_default_first_death_keeps_legacy_prepare_without_receipt():
    h = Harness(require_terminal_receipt=False)
    h.death()
    assert h.core.phase == "terminal"
    h.tick()
    assert h.core.handle_command(h.command(3, "prepare", round_id=1))
    assert h.core.phase == "preparing" and h.core.final_receipt_id is None


def test_receipt_flag_requires_an_actual_boolean_before_input_enable():
    h = Harness(require_terminal_receipt=1)
    assert not h.started and h.core.error == "require_terminal_receipt_must_be_boolean"
    assert not h.runtime.enabled
