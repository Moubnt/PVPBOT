"""Reuse one read-only maintenance reader; importing this module does no IO.

Initialize before sampling/input ownership. Each job uses a fresh context and
must finish before its successor. Construction deliberately does not call the
legacy disable_inputs(): that method sends key-up, which is forbidden before
this process owns the input mutex.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import threading
import time


RESOURCE_VERSION = "preloaded-exclusive-maintenance-range-relock-v3"


@dataclass
class MaintenanceJob:
    token: int
    mode: str
    command_seq: int
    round_id: int
    cancellation: object
    movement: dict
    deadline: float | None = None
    identities: tuple | None = None


class MaintenanceResources:
    def __init__(self, reader_factory, controller_factory, audit_factory, *,
                 event=lambda row: None, clock=time.perf_counter):
        self.clock, self.event = clock, event
        self.reader = self.controller = self.audit = None
        self._active = None
        self._next_token = 0
        self._closed = False
        self._lock = threading.RLock()
        started = clock()
        self._emit("maintenance_resources_init_begin")
        try:
            before = clock()
            self.reader = reader_factory()
            self._emit("maintenance_reader_initialized", seconds=clock() - before)
            before = clock()
            self.controller = controller_factory(self.reader, focus_callback=self._inactive_focus)
            input_ = self.controller.input
            # This newly constructed, unpublished object has never sent input.
            # Use the legacy object's own lock/flag without releasing OS keys.
            with input_._input_lock:
                if input_.held_snapshot:
                    raise RuntimeError("new_maintenance_controller_has_held_input")
                input_._inputs_permitted = False
            self.audit = audit_factory(input_)
            self._original_enable = input_.enable_inputs
            self._original_read_pair = getattr(self.controller, "read_pair", None)
            self._original_steps = {name: getattr(input_, name)
                                    for name in ("step_forward", "step_left")}
            self._emit("maintenance_controller_initialized", seconds=clock() - before,
                       input_io_performed=False)
        except BaseException:
            if self.reader is not None:
                self.reader.close()
            self._closed = True
            raise
        self._emit("maintenance_resources_ready", seconds=clock() - started,
                   input_io_performed=False)

    def _emit(self, name, **values):
        self.event(dict(event=name, monotonic=self.clock(), resource_version=RESOURCE_VERSION, **values))

    @staticmethod
    def _inactive_focus(**kwargs):
        raise RuntimeError("maintenance_focus_without_active_job")

    def _check(self, job):
        if self._closed or self._active is not job or job.cancellation.is_set():
            raise RuntimeError("maintenance_job_cancelled_or_stale")
        if job.deadline is not None and self.clock() >= job.deadline:
            raise RuntimeError("maintenance_job_deadline_expired")

    def check_job(self, job):
        """Recheck the caller's exact job before a range probe or scanner read."""
        self._check(job)

    @staticmethod
    def _pair_identities(pair):
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            slots = pair
        else:
            slots = (pair.self_state, pair.enemy_state)
        def value(slot, name):
            return slot.get(name) if isinstance(slot, dict) else getattr(slot, name, None)
        for slot in slots:
            hp = value(slot, "hp")
            if (value(slot, "valid") is not True or not isinstance(hp, (int, float))
                    or isinstance(hp, bool) or not math.isfinite(hp) or hp <= 0
                    or 60502 in (value(slot, "animation_internal_id"),
                                  value(slot, "animation_a"), value(slot, "animation_b"))):
                raise RuntimeError("maintenance_relock_pair_invalid_or_dead")
        identities = tuple(value(slot, "local_id") for slot in slots)
        if any(identity is None for identity in identities):
            raise RuntimeError("maintenance_relock_identity_unknown")
        return identities

    def _flush_between_jobs(self):
        # Runtime.start/stop and idle may release the persistent executor while
        # no job owns it. Preserve those actual events without assigning them
        # to the next command merely because its finish() drains later.
        for row in self.audit.drain_audit():
            self.event({**row, "command_seq": None, "round_id": None,
                        "job_context": "between_maintenance_jobs"})

    def begin(self, *, mode, command_seq, round_id, cancellation, focus,
              max_movement_s=12., max_movement_steps=11, deadline=None,
              expected_identities=None):
        if mode not in {"prepare", "relock", "reset", "opening_flame_spear"}:
            raise ValueError("unsupported maintenance job")
        budget = float(max_movement_s)
        count = int(max_movement_steps)
        if not math.isfinite(budget) or not 0 <= budget <= 30 or not 0 <= count <= 11:
            raise ValueError("invalid maintenance movement budget")
        if deadline is not None and (not isinstance(deadline, (int, float))
                or isinstance(deadline, bool) or not math.isfinite(deadline)):
            raise ValueError("invalid maintenance deadline")
        if deadline is not None and self.clock() >= deadline:
            raise RuntimeError("maintenance_job_deadline_expired")
        identities = None if expected_identities is None else tuple(expected_identities)
        if identities is not None and (len(identities) != 2 or any(i is None for i in identities)):
            raise ValueError("two known maintenance identities required")
        if mode == "relock":
            # The reused scanner falls back to short W/A steps if camera/Q
            # cannot acquire the target. These remain maintenance inputs,
            # subject to the current job cancellation and recovery deadline.
            budget, count = min(budget, 3.), min(count, 3)
        with self._lock:
            if self._closed or self._active is not None:
                raise RuntimeError("maintenance resource overlap or closed")
            if cancellation.is_set():
                raise RuntimeError("maintenance_job_cancelled_before_bind")
            if self.controller.input.inputs_permitted or self.controller.input.held_snapshot:
                raise RuntimeError("maintenance_resource_not_disabled_and_empty")
            self._flush_between_jobs()
            self._next_token += 1
            job = MaintenanceJob(self._next_token, mode, command_seq, round_id, cancellation,
                                 {"used_s": 0., "steps": 0}, deadline, identities)
            self._active = job
            input_ = self.controller.input

            def current_enable():
                # Share disable_inputs' lock, so cancellation cannot finish a
                # release and then be undone by this job's delayed enable.
                with input_._input_lock:
                    self._check(job)
                    return self._original_enable()

            input_.enable_inputs = current_enable

            if mode == "relock" and self._original_read_pair is not None:
                def current_read_pair():
                    self._check(job)
                    pair = self._original_read_pair()
                    self._check(job)
                    observed = self._pair_identities(pair)
                    if job.identities is None:
                        job.identities = observed
                    elif observed != job.identities:
                        raise RuntimeError("maintenance_relock_identity_changed")
                    return pair
                self.controller.read_pair = current_read_pair

            def current_focus(**kwargs):
                self._check(job)
                return focus(**kwargs)

            self.controller._focus_callback = current_focus
            for name, original in self._original_steps.items():
                def step(*, hold_s, original=original):
                    self._check(job)
                    requested = float(hold_s)
                    if not math.isfinite(requested) or requested <= 0:
                        raise ValueError("invalid maintenance hold duration")
                    # Reset currently makes no movements; retain its original
                    # method semantics, with the same current-job cancel guard.
                    remaining = budget - job.movement["used_s"]
                    if mode != "reset" and (remaining <= 0 or job.movement["steps"] >= count):
                        raise RuntimeError("relock_movement_budget_exhausted_or_cancelled")
                    actual = requested if mode == "reset" else min(requested, remaining)
                    job.movement["steps"] += 1
                    before = self.clock()
                    try:
                        return original(hold_s=actual)
                    finally:
                        job.movement["used_s"] += self.clock() - before
                setattr(self.controller.input, name, step)
            self._emit("maintenance_resources_bound", command_seq=command_seq,
                       round_id=round_id, operation=mode, context_token=job.token,
                       reader_reused=True, controller_reused=True)
            return job

    def finish(self, job):
        """Called by the only job thread, before publishing its completion."""
        with self._lock:
            if self._active is not job:
                raise RuntimeError("maintenance_finish_for_stale_job")
            self.controller.input.disable_inputs()
            rows = self.audit.drain_audit()
            self.controller._focus_callback = self._inactive_focus
            if self._original_read_pair is not None:
                self.controller.read_pair = self._original_read_pair
            # Retain this retired job's enable closure until the next begin;
            # a delayed caller must not reopen input after finish's release.
            for name, original in self._original_steps.items():
                setattr(self.controller.input, name, original)
            self._active = None
            self._emit("maintenance_resources_returned", command_seq=job.command_seq,
                       round_id=job.round_id, operation=job.mode, context_token=job.token,
                       cancelled=job.cancellation.is_set())
            return rows

    def close(self, *, thread=None):
        """Caller joins first and retains its input mutex until this succeeds."""
        with self._lock:
            if self._closed:
                return
            if self._active is not None or (thread is not None and thread.is_alive()):
                raise RuntimeError("maintenance_resources_still_in_use")
            if self.controller.input.inputs_permitted or self.controller.input.held_snapshot:
                raise RuntimeError("maintenance_resources_release_not_proved")
            self._flush_between_jobs()
            self.audit.detach()
            self.reader.close()
            self._closed = True
            self._emit("maintenance_resources_closed", input_io_performed=False,
                       thread_observed_exited=True)
