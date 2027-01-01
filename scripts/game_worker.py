"""Persistent local game worker. Import is inert; --help does not import game IO.

The coordinator atomically writes command.json and reads the live status
slots (or status.json for standalone use). The final JSON remains archival. Policy
timing and observations remain local. Opponent plans are private to this process.
"""
from __future__ import annotations

import argparse
import hashlib
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import queue
import random
import sys
import threading
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pvpbot2.input_runtime import ActionRequest, ScriptKeyRequest
from pvpbot2.async_line_writer import BoundedLineWriter, LineWriterError
from pvpbot2.window_focus import focus_paused_window,post_focus_reasons
from pvpbot2.lock_recovery import (ENVIRONMENT_VERSION, LockRecoveryConfig,
                                 own_lock_reason, control_wait_reason, finite)
from pvpbot2.trajectory import CombatFrame, micro_hp_events

COMMAND_SCHEMA = "pvpbot2_game_command_v1"
STATUS_SCHEMA = "pvpbot2_game_status_v1"
DEATH_ANIMATION = 60502
# The opening and final-receipt paths accept only the existing 10m standing
# identity and the P0-observed 2m mixed-hands standing identity. Crouching is
# final-receipt-only. Public A/B and reliable internal-clock checks stay
# mandatory at each call site.
STANDING_IDLE_IDS = frozenset((10000000, 2000000, 12000000))
FINAL_QUIET_POSE_IDS = STANDING_IDLE_IDS | frozenset((10300000, 12300000))
FINAL_QUIET_POSE_VERSION = "standing_f10_f02_f12_or_reviewed_crouching_idle_v3"
RESET_ANIMATIONS = {55200, 50210, 50180}
REACTIVE_STYLES = {"pressure", "spacing_punish", "spacing_punish_v2", "delay_mix", "defense_random_light",
                   "pressure_r1_followup", "pressure_r1_followup_committed", "stationary_r1_followup",
                   "stationary_r1_followup_mixed", "stationary_r1_followup_reengage", "stationary_light_spam_v1", "stationary_light_roll_v1", "stationary_light_roll_stamina_v2", "stationary_light_roll_distance_stamina_v3", "close_mixed_attacks",
                   "close_mixed_release_focus_v1", "close_mixed_timing_focus_v1", "close_backstep_r1_only_v1",
                   "close_mixed_hands_v1", "close_mixed_hands_v2", "close_mixed_hands_mobile_v1", "twohand_greatsword_mobile_v1",
                   "random_mobile_light_roll_v1", "random_mobile_light_roll_jump_v1", "random_mobile_light_roll_no_chase_v1",
                   "random_mobile_retreat_roll_v1"}


class WorkerEventLog:
    """Single main-thread producer; only the bounded writer touches the file."""

    def __init__(self, path, *, on_error=None, clock=time.perf_counter, allow_nan=False, **writer_options):
        self.writer = BoundedLineWriter(path, on_error=on_error, **writer_options)
        self.clock = clock
        self.allow_nan = allow_nan
        self.sequence = 0
        self.last_enqueued_at = -math.inf
        self.shutting_down = False
        self.rejected_count = 0
        self.first_rejected = self.last_rejected = None

    def __call__(self, payload):
        line = json.dumps(payload, ensure_ascii=False, allow_nan=self.allow_nan) + "\n"
        # These queue watermarks describe enqueue order, not observation time.
        # Keep the original event payload/timestamps byte-for-byte in meaning.
        enqueued_at = max(self.clock(), math.nextafter(self.last_enqueued_at, math.inf))
        try:
            self.writer.enqueue(line, sequence=self.sequence, observed_at=enqueued_at)
        except LineWriterError as exc:
            rejected = dict(event=payload.get("event"), sequence=self.sequence,
                            monotonic=payload.get("monotonic"), error=str(exc),
                            source=payload.get("source"), event_seq=payload.get("event_seq"),
                            maintenance_event_seq=payload.get("maintenance_event_seq"))
            self.rejected_count += 1
            if self.first_rejected is None:
                self.first_rejected = rejected
            self.last_rejected = rejected
            if not self.shutting_down:
                raise
            # A failed sink must not prevent input release or result publication.
            # Only shutdown may continue; rejection counts remain explicit.
            return
        self.sequence += 1
        self.last_enqueued_at = enqueued_at

    def begin_shutdown(self):
        self.shutting_down = True

    def snapshot(self):
        return dict(self.writer.snapshot(), watermark_clock="event_enqueue_perf_counter",
                    rejected_events=self.rejected_count, first_rejected_event=self.first_rejected,
                    last_rejected_event=self.last_rejected)


def flush_input_audit(runtime, maintenance_queue, log):
    """Preserve the existing runtime-then-maintenance FIFO and raw key times."""
    failure = None

    def enqueue(row):
        nonlocal failure
        try:
            log(row)
        except LineWriterError as exc:
            failure = failure or exc
            # The writer has already signalled fail-closed. Account for the
            # remaining drained records explicitly before unwinding to cleanup.
            log.begin_shutdown()

    for row in runtime.drain_audit():
        enqueue(row)
    while not maintenance_queue.empty():
        enqueue(maintenance_queue.get())
    if failure is not None:
        raise failure


def run_relock_range_recovery(*, control, resources, job, cancellation,
                             runtime, deadline, proof, event=lambda row: None,
                             clock=time.perf_counter, recover=None):
    """Bind the shared range helper to this worker's existing input owner."""
    if recover is None:
        from pvpbot2.relock_range_recovery import recover_relock_range
        recover = recover_relock_range

    def check_cancelled():
        resources.check_job(job)
        if cancellation.is_set() or runtime.fault_reason:
            raise RuntimeError("maintenance_range_recovery_cancelled")
        if deadline is not None and clock() >= deadline:
            raise RuntimeError("maintenance_range_recovery_deadline_expired")

    def press_direction(key):
        if key not in ("w", "a", "s", "d"):
            raise ValueError("range recovery only permits WASD")
        check_cancelled()
        # _press_keyboard retains the shared disable flag, input mutex and
        # MaintenanceInputAudit. Range probes do not consume scanner steps.
        control.input._press_keyboard(key, key)

    def audit_event(row):
        # The helper's proof grows during later probes; queued begin/probe
        # records must preserve what was known when each event occurred.
        event(deepcopy(row))

    return recover(read_pair=control.read_pair, press_direction=press_direction,
        release_inputs=control.input.release_all, wait=cancellation.wait,
        check_cancelled=check_cancelled, clock=clock, deadline=deadline,
        proof=proof, event=audit_event, prepare_input=control._focus_window)


def pair_valid(row):
    slots = row.get("slots", []) if row else []
    return (len(slots) == 2 and all(s.get("valid") is True and s.get("local_id") is not None
            and isinstance(s.get("hp"), (int, float)) and math.isfinite(s["hp"]) for s in slots))


def death_slots(row, *, include_internal=False):
    if not pair_valid(row):
        return []
    return [i for i, s in enumerate(row["slots"]) if s["hp"] <= 0 or
            DEATH_ANIMATION in (s.get("animation_a"), s.get("animation_b"),
                s.get("animation_internal_id") if include_internal and s.get("animation_clock_observed") is True else None)]


def correctly_locked(row):
    return pair_valid(row) and row["slots"][0].get("lock_target_handle") == row["slots"][1]["local_id"]


def walk_training_spacing(target, *, read, check, press, release, wait,
                          clock=time.perf_counter):
    """Set one precombat distance while the other player's inputs are released."""
    if type(target) not in (int,float) or not math.isfinite(target) or not .5 <= target <= 6.:
        raise ValueError("invalid_training_spacing_target")
    ends = clock()+5.
    reference = None
    held = None
    initial = None
    try:
        while True:
            check()
            if clock() >= ends:
                raise TimeoutError("peer_training_spacing_timeout")
            pair = read()
            if not correctly_locked(pair) or death_slots(pair, include_internal=True):
                raise RuntimeError("peer_training_spacing_pair_changed")
            actors = pair["slots"]
            current = tuple((a["local_id"],a["hp"]) for a in actors)
            if reference is not None and current != reference:
                raise RuntimeError("peer_training_spacing_life_changed")
            reference = current
            points = [(a.get("position_x"),a.get("position_z")) for a in actors]
            if not all(type(v) in (float,int) and math.isfinite(v) for pos in points for v in pos):
                raise RuntimeError("peer_training_spacing_position_unavailable")
            distance = math.dist(*points)
            if initial is None:
                initial = distance
            if abs(distance-target) <= .15:
                return dict(target_m=target, initial_m=initial, observed_m=distance,
                            deadline_s=5., identities=[a["local_id"] for a in actors])
            direction = "s" if distance < target else "w"
            if direction != held:
                if held is not None:
                    release()
                check()
                press(direction)
                held = direction
            if wait(.025):
                raise RuntimeError("peer_training_spacing_cancelled")
    finally:
        release()


def pair_baseline(row, *, allow_partial_hp=False):
    if not correctly_locked(row):
        return False
    for s in row["slots"]:
        maxima = [s.get(k) for k in ("max_hp", "max_hp_alt", "base_max_hp")]
        maxima = [v for v in maxima if isinstance(v, (int, float)) and math.isfinite(v) and v > 0]
        hp_ready = (s["hp"] > 0 and (not maxima or s["hp"] <= max(maxima))
                    if allow_partial_hp else bool(maxima) and s["hp"] == max(maxima))
        if (not hp_ready or
                any(s.get(k) in RESET_ANIMATIONS | {DEATH_ANIMATION} for k in ("animation_a", "animation_b"))):
            return False
    return True


def atomic_json(path: Path, payload):
    atomic_json_text(path, json.dumps(payload, ensure_ascii=False, allow_nan=False))


def atomic_json_text(path: Path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        # No sleeping retry on the fixed-clock worker. The outer loop treats a
        # persistent failed status publication as an external interruption.
        os.replace(temporary, path)
    finally:
        # Cleanup is best effort: a Windows sharing violation must not mask the
        # original publication error, and this path is this call's own temp.
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


class StatusPublicationError(RuntimeError):
    pass


class StatusFileWriter:
    """One IO owner. The reader sees either the old or the new whole file.

    The output directory is created during worker setup. No directory
    creation or redundant unlink on success in the 30 Hz path. Timing
    records contain no payload, and no stats lock spans a file operation.
    """
    def __init__(self, *, clock=time.perf_counter):
        self.clock = clock
        self.lock = threading.Lock()
        self.active = self.longest = None
        self.maxima = {}
        self.attempts = self.successes = 0

    def _stage(self, stage):
        now = self.clock()
        with self.lock:
            if self.active is not None:
                previous, start = self.active
                wall = now - start
                self.maxima[previous] = max(wall, self.maxima.get(previous, 0.))
                if not self.longest or wall > self.longest["wall_s"]:
                    self.longest = dict(stage=previous, started_at=start, wall_s=wall,
                                        attempt=self.attempts)
            self.active = (stage, now) if stage else None

    def snapshot(self):
        with self.lock:
            return dict(version="atomic_status_stages_v1", attempts=self.attempts,
                        successes=self.successes, max_wall_s=dict(self.maxima),
                        longest=None if self.longest is None else dict(self.longest),
                        active=None if self.active is None else dict(
                            stage=self.active[0], started_at=self.active[1]))

    def __call__(self, path, text):
        with self.lock:
            self.attempts += 1
        self._stage("prepare")
        temp = None
        owns_temp = False
        try:
            temp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
            raw = text.encode("utf-8")
            self._stage("open")
            with temp.open("xb") as stream:
                owns_temp = True
                self._stage("write")
                if stream.write(raw) != len(raw):
                    raise IOError("short status write")
                self._stage("close")
            self._stage("replace")
            os.replace(temp, path)
            owns_temp = False
            with self.lock:
                self.successes += 1
        finally:
            if owns_temp:
                self._stage("cleanup")
                try:
                    temp.unlink(missing_ok=True)
                except OSError:
                    pass
            self._stage(None)


class LiveStatusWriter(StatusFileWriter):
    """Create a single file before acquiring controls, then reuse its handle."""

    def __init__(self, *, clock=time.perf_counter):
        from pvpbot2.status_mailbox import Slots
        super().__init__(clock=clock)
        self.slots = Slots()
        self.stream_path = None

    def start(self, directory):
        from pvpbot2.status_mailbox import FILENAME
        self.stream_path = directory / FILENAME
        self._stage("open_before_control")
        try:
            self.slots.start(self.stream_path)
        finally:
            self._stage(None)

    def __call__(self, path, text):
        from pvpbot2.status_mailbox import encode
        with self.lock:
            self.attempts += 1
        self._stage("encode")
        try:
            frame = encode(self.slots.serial+1, text.encode("utf-8"))
            self._stage("write")
            self.slots.put(frame)
            with self.lock:
                self.successes += 1
        finally:
            self._stage(None)

    def snapshot(self):
        from pvpbot2.status_mailbox import VERSION
        return dict(super().snapshot(), version=VERSION, slot_bytes=self.slots.width,
                    serial=self.slots.serial)


class StatusPublisher:
    """One atomic write attempt; sharing failures retain a finite retry budget."""

    def __init__(self, path, *, clock=time.perf_counter, write=atomic_json,
                 timeout_s=.3, event=lambda _event, **_data: None):
        self.path, self.clock, self.write = Path(path), clock, write
        self.timeout_s, self.event = timeout_s, event
        self.failed_since = None
        self.failures = 0

    def publish(self, payload):
        try:
            self.write(self.path, payload)
        except OSError as exc:
            # os.replace commonly sees ACCESS_DENIED or SHARING_VIOLATION
            # while the RPC file reader has a handle open. Other IO errors are
            # not made recoverable by a retry budget.
            if not isinstance(exc, PermissionError) and getattr(exc, "winerror", None) not in {32, 33}:
                raise
            now = self.clock()
            if self.failed_since is None:
                self.failed_since = now
                self.event("status_publication_deferred", path=str(self.path), error=repr(exc))
            self.failures += 1
            elapsed = now - self.failed_since
            if elapsed >= self.timeout_s:
                raise StatusPublicationError(
                    f"status_publication_unavailable:path={self.path};duration_s={elapsed:.6f};"
                    f"attempts={self.failures};error={exc!r}") from exc
            return False
        if self.failed_since is not None:
            self.event("status_publication_recovered", path=str(self.path),
                       duration_s=self.clock() - self.failed_since, failed_attempts=self.failures)
        self.failed_since, self.failures = None, 0
        return True


class AsyncStatusPublisher:
    """One atomic IO owner and one replaceable, immutable pending snapshot.

    Status is a latched protocol snapshot, not the observation/event journal.
    Replacing an unpublished snapshot cannot acknowledge a receipt: only the
    coordinator's later command advances Core's latched receipt state.
    """

    def __init__(self, path, *, event=lambda _event, **_data: None,
                 write=atomic_json_text, clock=time.perf_counter,
                 health_timeout_s=.75, max_bytes=512 * 1024):
        self.clock, self.event = clock, event
        self.health_timeout_s, self.max_bytes = health_timeout_s, max_bytes
        self.condition = threading.Condition()
        self.thread = None
        self.pending = None
        self.active_since = None
        self.accepting = False
        self.error = None
        self.enqueued = self.published = self.replaced = 0
        self.last_published_at = None
        self.timeout_snapshot = None
        self.events = []
        self.writer = StatusPublisher(path, clock=clock, write=write, event=self._queue_event)

    def _queue_event(self, event, **data):
        with self.condition:
            # At most defer/recover pairs accumulate between fixed-clock checks.
            if len(self.events) >= 16:
                raise StatusPublicationError("status_publication_event_queue_overflow")
            self.events.append((event, data))

    def start(self):
        with self.condition:
            if self.thread is not None:
                raise StatusPublicationError("status publisher is single-use")
            self.accepting = True
            self.thread = threading.Thread(target=self._run, name="status-file-writer", daemon=True)
            self.thread.start()

    def check(self):
        with self.condition:
            if (self.active_since is not None and self.clock() - self.active_since > self.health_timeout_s
                    and self.error is None):
                self.error = "status_publication_io_timeout"
                self.timeout_snapshot = dict(at=self.clock(), active_since=self.active_since,
                    published=self.published, enqueued=self.enqueued,
                    io=self.writer.write.snapshot() if isinstance(self.writer.write, StatusFileWriter) else None)
                self.accepting = False
                self.condition.notify_all()
            error = self.error
            events, self.events = self.events, []
        for event, data in events:
            self.event(event, **data)  # Core/event journal remains main-thread owned.
        if error is not None:
            raise StatusPublicationError(error)

    def publish(self, payload):
        self.check()
        # Freeze nested observation and receipt state before returning. The
        # worker thread never reads a mutable Core/sampler object.
        text = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        if len(text.encode("utf-8")) > self.max_bytes:
            raise StatusPublicationError("status_publication_payload_too_large")
        with self.condition:
            if not self.accepting or self.error is not None:
                raise StatusPublicationError(self.error or "status publisher is not accepting")
            self.replaced += int(self.pending is not None)
            self.enqueued += 1
            self.pending = (self.enqueued, text)
            self.condition.notify_all()

    def _run(self):
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.pending is not None or not self.accepting)
                    if self.error is not None or (self.pending is None and not self.accepting):
                        return
                    sequence, text = self.pending
                    self.pending = None
                    self.active_since = self.clock()
                written = self.writer.publish(text)
                with self.condition:
                    self.active_since = None
                    if written:
                        self.published = sequence
                        self.last_published_at = self.clock()
                    elif self.pending is None:
                        # No sleeping retry in the consumer. Retry the latest
                        # snapshot on this IO thread within the old .3s budget.
                        self.pending = (sequence, text)
                        self.condition.wait(timeout=.01)
                    self.condition.notify_all()
        except BaseException as exc:
            with self.condition:
                self.error = self.error or repr(exc)
                self.accepting = False
                self.condition.notify_all()

    def close(self, *, timeout=2.):
        with self.condition:
            self.accepting = False
            self.condition.notify_all()
        if self.thread is not None:
            self.thread.join(timeout=timeout)
            if self.thread.is_alive():
                raise StatusPublicationError("status_publication_close_timeout_writer_still_active")
        self.check()
        if self.published != self.enqueued:
            raise StatusPublicationError("status_publication_close_unpublished_snapshot")

    def snapshot(self):
        with self.condition:
            return dict(enqueued=self.enqueued, published=self.published, replaced=self.replaced,
                pending=int(self.pending is not None), active_since=self.active_since,
                last_published_at=self.last_published_at, error=self.error,
                timeout_snapshot=self.timeout_snapshot,
                io=self.writer.write.snapshot() if isinstance(self.writer.write, StatusFileWriter) else None,
                writer_alive=self.thread is not None and self.thread.is_alive(),
                max_pending_snapshots=1, max_payload_bytes=self.max_bytes,
                health_timeout_s=self.health_timeout_s)


ROLL_COUNTER_STYLE = "roll_counter_v1"
ROLL_COUNTER_STYLES = frozenset((ROLL_COUNTER_STYLE, "roll_counter_no_facing_v1"))


def is_roll_counter(script):
    return script is not None and getattr(script, "style", None) in ROLL_COUNTER_STYLES


def command_is_priority_stop(core, command):
    seq, round_id = command.get("command_seq"), command.get("round_id")
    return (command.get("run_id") == core.run_id and command.get("mode") == "stop"
            and type(seq) is int and seq > core.last_processed_seq
            and type(round_id) is int and round_id >= core.round_id)


def command_stop_priority(core, commands):
    """A newer observed STOP wins over queued starts; Core validates identity."""
    for command in commands:
        if command_is_priority_stop(core, command):
            core.handle_command(command)
            return core.should_stop
    return False


def handle_command_batch(core, commands):
    for command in commands:
        if core.should_stop:
            break
        core.handle_command(command)


class WorkerCore:
    """Pure coordination logic; tests inject fake runtime and maintenance calls."""

    def __init__(self, *, run_id, node_id, runtime, launch_maintenance,
                 cancel_maintenance, log, private_log=lambda _row: None,
                 clock=time.perf_counter, maintenance_timeout_s=45,
                 reactive_frames=None, lock_recovery_config=None, frozen_model_resources=None,
                 input_quiet_evidence=None, human_controlled=False):
        self.run_id, self.node_id, self.runtime = run_id, node_id, runtime
        self.launch_maintenance, self.cancel_maintenance, self.log = launch_maintenance, cancel_maintenance, log
        self.clock, self.maintenance_timeout_s = clock, maintenance_timeout_s
        self.private_log = private_log
        self.input_quiet_evidence = input_quiet_evidence
        self.human_controlled = human_controlled
        # A preloaded, verified table is injected before sampling/input starts.
        # Never parse the large frame snapshot on a combat command or tick.
        self.reactive_frames = reactive_frames
        self.frozen_model_resources = frozen_model_resources
        self._model_script = None
        self._counter_life = None
        self._retired_model_life = None
        self.round_id = 0
        self.last_processed_seq = -1
        self.phase = "idle"
        self.error = None
        self.should_stop = False
        self.latest = None
        self.previous_combat = None
        self.last_sample_seq = None
        self.prepared_round = None
        self.reset_completed_round = None
        self.maintenance_proof = None
        self.maintenance_active = False
        self.maintenance_seq = None
        self.maintenance_started = None
        self.pending_prepare_args = None
        self.opening_attempted_round = None
        self.opening_flame_spear_proof = None
        self.terminal = None
        self.terminal_last = None
        self.death_animation_seen = set()
        self.require_terminal_receipt = False
        self.allow_time_limit = False
        self._finite_life = None
        self.time_limit_proof = None
        self.final_receipt_id = None
        self.drain_proof = None
        self._close_clear_observation = None
        self._pending_close = None
        self._script = None
        self.lock_recovery_config = lock_recovery_config or LockRecoveryConfig()
        self.lock_recovery = None
        self._recovery_counter = 0
        self._relock_job_id = None
        self._retired_recoveries = set()
        self._recovery_inputs_paused = False
        self.start_barrier = None
        self._armed_args = None
        self._arm_clock_wait = None

    def event(self, event, **payload):
        self.log({"event": event, "run_id": self.run_id, "node_id": self.node_id,
                  "round_id": self.round_id, "command_seq": self.last_processed_seq,
                  "monotonic": self.clock(), **payload})

    def _audit_defense_script(self, script, reason):
        """Final private counts only, after input release; never in status."""
        if is_roll_counter(script):
            script.retire(reason)
            if not script.private_audit_written:
                self.private_log(dict(event="roll_counter_finished", run_id=self.run_id,
                    round_id=self.round_id, reason=reason, frozen_metadata=script.private_metadata(),
                    exclude_from_policy_inputs=True))
                script.private_audit_written = True
            return
        if (not isinstance(script, ReactiveFrozenScript) or script.style not in
                {"defense_random_light", "pressure_r1_followup", "pressure_r1_followup_committed",
                 "stationary_r1_followup", "stationary_r1_followup_mixed", "stationary_r1_followup_reengage", "stationary_light_spam_v1", "stationary_light_roll_v1", "stationary_light_roll_stamina_v2", "stationary_light_roll_distance_stamina_v3"}
                | {"close_mixed_attacks", "close_mixed_release_focus_v1", "close_mixed_timing_focus_v1", "close_backstep_r1_only_v1", "close_mixed_hands_v1", "close_mixed_hands_v2", "close_mixed_hands_mobile_v1", "twohand_greatsword_mobile_v1", "random_mobile_light_roll_v1", "random_mobile_light_roll_jump_v1", "random_mobile_light_roll_no_chase_v1", "random_mobile_retreat_roll_v1"}
                or script.private_audit_written):
            return
        script.finalize_private_audit(self.clock())
        self.private_log({"event": ("defense_opponent_finished" if script.style == "defense_random_light"
                                     else "pressure_r1_followup_committed_finished"
                                     if script.style == "pressure_r1_followup_committed"
                                     else "stationary_r1_followup_finished"
                                     if script.style == "stationary_r1_followup"
                                     else "stationary_r1_followup_mixed_finished"
                                     if script.style == "stationary_r1_followup_mixed"
                                     else "stationary_r1_followup_reengage_finished"
                                     if script.style == "stationary_r1_followup_reengage"
                                     else "stationary_light_roll_finished"
                                     if script.style == "stationary_light_roll_v1"
                                     else "stationary_light_roll_stamina_finished"
                                     if script.style in ("stationary_light_roll_stamina_v2", "stationary_light_roll_distance_stamina_v3")
                                     else "stationary_light_spam_finished"
                                     if script.style == "stationary_light_spam_v1"
                                     else "close_mixed_attacks_finished"
                                     if script.style == "close_mixed_attacks"
                                     else "close_mixed_release_focus_finished"
                                     if script.style == "close_mixed_release_focus_v1"
                                     else "close_mixed_timing_focus_finished"
                                     if script.style == "close_mixed_timing_focus_v1"
                                     else "close_backstep_r1_only_finished"
                                     if script.style == "close_backstep_r1_only_v1"
                                     else "close_mixed_hands_finished"
                                     if script.style == "close_mixed_hands_v1"
                                     else "close_mixed_hands_v2_finished"
                                     if script.style == "close_mixed_hands_v2"
                                     else "twohand_greatsword_mobile_finished"
                                     if script.style == "twohand_greatsword_mobile_v1"
                                     else "close_mixed_hands_mobile_finished"
                                     if script.style == "close_mixed_hands_mobile_v1"
                                     else "random_mobile_retreat_roll_finished"
                                     if script.style == "random_mobile_retreat_roll_v1"
                                     else "random_mobile_light_roll_jump_finished"
                                     if script.style == "random_mobile_light_roll_jump_v1"
                                     else "random_mobile_light_roll_no_chase_finished"
                                     if script.style == "random_mobile_light_roll_no_chase_v1"
                                     else "random_mobile_light_roll_finished"
                                     if script.style == "random_mobile_light_roll_v1"
                                     else "pressure_r1_followup_finished"), "run_id": self.run_id,
                          "round_id": self.round_id, "node_id": self.node_id,
                          "command_seq": self.last_processed_seq, "monotonic": self.clock(),
                          "reason": reason, "frozen_metadata": script.private_metadata(),
                          "exclude_from_policy_inputs": True})
        script.private_audit_written = True

    def _idle(self, *, cancel=False):
        self._cancel_lock_recovery("worker_idle")
        if self._receipt_pending():
            self._enter_death_draining("coordinator_idle_before_receipt")
            return
        self._retire_model("worker_idle")
        self._counter_life = None  # closed/aborted old round; receipt-pending returns above
        if self.start_barrier and self.start_barrier["state"] == "armed":
            self.start_barrier["state"] = "aborted"
        script, self._script = self._script, None
        self.previous_combat = None
        self.runtime.pause_policy("worker_idle")
        self.cancel_maintenance()
        self._audit_defense_script(script, "worker_idle")
        self.phase = ("cancelling" if cancel and self.maintenance_active
                      else "terminal" if self.terminal else "idle")

    def _receipt_pending(self):
        return self.require_terminal_receipt and self.final_receipt_id is None

    def _human_jitter_deaths(self, row):
        """None refuses the exception. A tuple carries validated transient zero HP."""
        if not self._receipt_pending():
            return ()  # Existing non-receipt recording case.
        # Receipt is pending throughout a committed duel, not just during
        # settlement. Never bypass a drain, close or finite-life check.
        barrier = self.start_barrier or {}
        if (barrier.get("state") != "committed" or barrier.get("first_enabled_observation_at") is None
                or getattr(self._script, "style", None) != "human335_v1"
                or self.allow_time_limit != (self._finite_life is not None)
                or self.terminal or self.drain_proof or self._pending_close
                or self.previous_combat is not self.latest
                or not pair_valid(self.latest)):
            return None
        for item in (self.latest, row):
            state = item.get("input") or {}
            if (item.get("mode") != "opponent" or state.get("control_owner") != "human"
                    or state.get("human_round") != self.round_id
                    or state.get("human_capture_phase") != "human_combat"
                    or not state.get("enabled") or state.get("fault_reason")
                    or state.get("maintenance_held")):
                return None
        if self._finite_life is not None:
            # Its own ingest checks the full chain and latches deaths below.
            return ()
        # Validate the actual HP chain, including identity and endpoint timing.
        # Keep external_gap on both the original recording and diagnostic frames.
        episode = f"{self.run_id}:{self.round_id}"
        before, after = (CombatFrame.from_sample(item, episode_id=episode, mode="combat",
                                                max_slot_age_s=.075) for item in (self.latest, row))
        if not before.hp_valid or not after.hp_valid:
            return None
        _, zeros, error, _ = micro_hp_events(before, after, scope="human_recording")
        if error:
            return None
        return tuple(i for i, dead in enumerate(zeros) if dead)


    def _human_micro_gap_candidate(self, row, now):
        """Only a committed, passive human peer can request endpoint validation."""
        if (not self.human_controlled or not self._receipt_pending() or self._finite_life is None
                or self.phase != "opponent" or self._arm_clock_wait is not None
                or not isinstance(row.get("hp_micro"), dict) or row["hp_micro"].get("complete") is not False
                or row["hp_micro"].get("reasons") != ["micro_sampling_gap"]
                or self.latest is None or self.latest.get("external_gap")
                or self._model_script is not None or self.lock_recovery or self.maintenance_active
                or not pair_valid(row) or self._human_jitter_deaths(row) != ()
                or not 0 <= now - row["read_ended"] <= .05 or now >= self._script.end
                or not finite(row.get("interval_s")) or not 0 < row["interval_s"] <= .05
                or row.get("missed_slots") != 0):
            return False
        for sample in (self.latest, row):
            state = sample["input"]
            if (state.get("held") or state.get("pending") or state.get("held_tactics")
                    or death_slots(sample, include_internal=True)
                    or any(s.get("read_errors") or s.get("animation_clock_observed") is not True
                           or any(s.get(k) in RESET_ANIMATIONS or s.get(k) == DEATH_ANIMATION
                                  for k in ("animation_a", "animation_b", "animation_internal_id"))
                           for s in sample["slots"])):
                return False
        return True

    def _human_quiet_death_interval(self, row):
        """A late recording during an already latched death cannot drive an input.
        Check both identities and the full HP chain. Never infer a death or its
        completion from a late row. Preserve external_gap in the actual record.
        """
        previous = self.latest
        terminal = self.terminal or {}
        drain = self.drain_proof or {}
        if (not self._receipt_pending() or self._pending_close is not None
                or self.phase != "death_draining" or terminal.get("kind") != "death"
                or not terminal.get("dead_slots") or self.terminal_last is not previous
                or self._script is not None or self._model_script is not None
                or self.maintenance_active or self.lock_recovery is not None
                or (self.start_barrier or {}).get("state") != "committed"
                or drain.get("run_id") != self.run_id or drain.get("round_id") != self.round_id
                or drain.get("node_id") != self.node_id
                or drain.get("queue_cancellation") != "runtime.pause_policy_completed"
                or not pair_valid(previous)):
            return False
        def released(state):
            return (state.get("enabled") is False and state.get("held") == []
                    and state.get("pending") == {} and not state.get("fault_reason")
                    and not state.get("maintenance_held") and not state.get("held_tactics"))
        if not released(self.runtime.snapshot()) or not released(drain.get("runtime_at_stop") or {}):
            return False
        for sample in (previous, row):
            state = sample.get("input") or {}
            if (sample.get("mode") != "death_draining"
                    or state.get("human_capture_phase") != "death_draining"
                    or state.get("control_owner") != "none" or not released(state)
                    or state.get("human_round") != self.round_id
                    or state.get("human_os_held") != []
                    or not set(terminal["dead_slots"]).intersection(death_slots(sample,include_internal=True))):
                return False
        for old, new in zip(previous["slots"],row["slots"],strict=True):
            if any(old.get(k) != new.get(k) for k in ("local_id","hp","max_hp")):
                return False
        episode = f"{self.run_id}:{self.round_id}"
        before,after = (CombatFrame.from_sample(sample, episode_id=episode, mode="combat",
                                               max_slot_age_s=.075) for sample in (previous,row))
        if not before.hp_valid or not after.hp_valid:
            return False
        events,zeros,error,_ = micro_hp_events(before,after,scope="human_death_drain")
        return not error and not events and not any(zeros)

    def _enter_death_draining(self, reason):
        # pause_policy cancels queued requests/pulses, disables the backend and
        # releases keys while retaining the input mutex and sampling heartbeat.
        self._cancel_lock_recovery(reason)
        self.cancel_maintenance()
        self.runtime.pause_policy("worker_death_draining:" + reason)
        if self._model_script is not None:
            self._model_script.pause(reason)  # observer survives until receipt
        self._audit_defense_script(self._script, reason)
        self._script = None
        self.previous_combat = None
        self.phase = "death_draining"
        if self.drain_proof is None:
            sequence = None if self.latest is None else self.latest["sequence"]
            self.drain_proof = dict(
                proof_id=f"{self.run_id}:{self.round_id}:{self.node_id}:drain:{sequence}:{self.last_processed_seq}",
                run_id=self.run_id, round_id=self.round_id, node_id=self.node_id,
                command_seq=self.last_processed_seq, observation_sequence=sequence,
                stopped_monotonic=self.clock(), reason=reason,
                queue_cancellation="runtime.pause_policy_completed",
                runtime_at_stop=self.runtime.snapshot())
            self.event("death_draining_started", drain=self.drain_proof, diagnostic_only=True)
        self._maybe_retire_dead_model()

    def _maybe_retire_dead_model(self):
        model = self._model_script
        state = self.runtime.snapshot()
        if (model is None or not any(model.dead_latched) or self.phase != "death_draining"
                or self.should_stop or self.maintenance_active or self.lock_recovery is not None
                or state.get('enabled') is not False or state.get('held') != [] or state.get('pending') != {}
                or state.get('fault_reason')):
            return
        # This is a permanent same-round handoff, not a living maintenance
        # pause. The first death row was validated by the active model ingest.
        self._retired_model_life = model.retire_to_tail(self.latest)
        self._model_script = None
        self.private_log(dict(event='frozen_model_round_retired', run_id=self.run_id,
            round_id=self.round_id, reason='original_life_death_inputs_quiesced',
            metadata=model.private_metadata(), exclude_from_policy_inputs=True))
        self.event('frozen_model_actor_retired_on_death', observation_sequence=self.latest['sequence'],
                   life=self._retired_model_life.snapshot(), runtime_at_retirement=state,
                   diagnostic_only=True)

    def interrupt(self, reason):
        if self.should_stop:
            return
        self.error = reason
        self._pending_close = None
        self._cancel_lock_recovery(reason)
        # Last reliable row is retained separately; never call a corrupt row a
        # valid terminal observation or join across this interruption.
        self.event("external_interrupt", reason=reason,
                   last_trustworthy_sequence=None if self.latest is None else self.latest["sequence"])
        self.phase = "external_interrupt"
        self.should_stop = True
        self.cancel_maintenance()
        self.runtime.request_stop(reason)
        self._audit_defense_script(self._script, reason)
        self._retire_model(reason)

    def _retire_model(self, reason):
        model, self._model_script = self._model_script, None
        if model is not None and not model.retired:
            model.retire(reason)
            self.private_log(dict(event="frozen_model_round_retired", run_id=self.run_id,
                round_id=self.round_id, reason=reason, metadata=model.private_metadata(),
                exclude_from_policy_inputs=True))

    def _model_tick(self, row):
        model = self._model_script
        if model is None or model.retired:
            return
        blocked = (self.phase != "opponent" or self.maintenance_active or self.lock_recovery is not None
                   or self.should_stop or self._recovery_inputs_paused)
        result = model.execute_intent(row, runtime=self.runtime, clock=self.clock,
            blocked=blocked, maintenance_active=self.maintenance_active or self.lock_recovery is not None,
            death_draining=self.phase in {"death_draining", "terminal"} or any(model.dead_latched))
        if result.get('skipped'):
            if result.get('release_required'):
                state=self.runtime.snapshot()
                if state.get('enabled') and (state.get('held') or state.get('pending')):
                    raise RuntimeError('full_opponent_unavailable_with_live_policy_keys')
            return
        decision = result['decision']
        self.private_log(dict(event="frozen_model_decision", run_id=self.run_id, round_id=self.round_id,
            opponent_style=model.style,
            decision_origin=("passive_rule_script" if model.style in {"passive_retreat4_v1", "mirror_breakaway_v1"} else
                "coverage_script" if model.style == "frame_coverage_v1" else "frozen_policy"),
            observation_sequence=row['sequence'], observation_at=row['read_ended'],
            observation_sha256=hashlib.sha256(decision.observation.vector.tobytes()).hexdigest(),
            decision_id=decision.decision_id, sampled_at=decision.sampled_at,
            intent_prepared_at=result['intent_prepared_at'],
            sampled_action=decision.sampled_action, log_probability=decision.log_probability,
            actual_mask=decision.actual_mask, raw_logits=decision.raw_logits, probabilities=decision.probabilities,
            policy_version=decision.policy_version, lifecycle=vars(decision.observation.lifecycle),
            primitive=result['primitive'], request=result['request'], cancelled=result['cancelled'],
            learning=False, exclude_from_policy_inputs=True))
        if result['request'] is not None:
            if not 0 <= self.clock()-row['read_ended'] <= .075:
                raise RuntimeError('frozen_model_observation_stale_before_actual_submit')
            request = dict(result['request'])
            action_id = request.pop('action_id')
            self._start_first_submit(row, action_id)
            if result.get('full_backend') is not None:
                result['full_backend'].submit()
            else:
                self.runtime.submit(ActionRequest(action_id, **request))
        elif result['release_required']:
            state = self.runtime.snapshot()
            # Handoffs already released policy inputs. Releasing again here
            # could release maintenance keys: verify rather than send key-up.
            if state.get('held') or state.get('pending'):
                raise RuntimeError('frozen_model_suppressed_request_with_unreleased_policy_keys')

    def _start_first_submit(self, row, action_id):
        barrier = self.start_barrier
        if barrier is not None and barrier["state"] == "committed" and barrier["first_submit_at"] is None:
            barrier.update(first_submit_at=self.clock(), first_submit_sequence=row["sequence"],
                           first_submit_action_id=action_id)
            self.event("armed_commit_first_submit", start_barrier=deepcopy(barrier),
                       physical_key_evidence="input_events.jsonl; submit is not key-down")

    def _armed_observation_state(self, row, *, anchor=None):
        """Classify a disabled opening row without promoting uncertainty to idle.

        A command may wait for one of the explicitly named ``waiting_*`` states,
        but only ``idle`` can create an armed baseline.  In particular, a public
        A/B residual beside a reliable internal idle clock is not an idle
        certificate: it is only safe to keep inputs released while waiting for a
        new, fully consistent row.
        """
        state = self.runtime.snapshot()
        if (not pair_valid(row) or state.get("enabled") is not False or state.get("held") != []
                or state.get("pending") != {} or state.get("fault_reason") or self.maintenance_active
                or not finite(row.get("read_ended"))):
            return "invalid"
        observation_age = self.clock() - row["read_ended"]
        if observation_age < 0:
            return "invalid"
        waiting_fresh = observation_age > .075
        missing = False
        public_residual = False
        for slot in row["slots"]:
            stamp = slot.get("sample_ended")
            phase, duration = slot.get("animation_elapsed_seconds"), slot.get("animation_duration_seconds")
            if (not finite(stamp) or row["read_ended"] - stamp < 0
                    or not finite(slot.get("max_hp")) or not 0 < slot["hp"] <= slot["max_hp"]):
                return "invalid"
            waiting_fresh = waiting_fresh or row["read_ended"] - stamp > .075
            public_idle = (slot.get("animation_a") in STANDING_IDLE_IDS,
                           slot.get("animation_b") in STANDING_IDLE_IDS)
            if slot.get("animation_clock_observed") is False and slot.get("animation_internal_id") in (None, *STANDING_IDLE_IDS):
                if public_idle != (True, True):
                    return "invalid"
                missing = True
            elif (slot.get("animation_clock_observed") is not True or slot.get("animation_internal_id") not in STANDING_IDLE_IDS
                    or not finite(phase) or not finite(duration) or not 0 <= phase < duration):
                return "invalid"
            elif public_idle != (True, True):
                # The only tolerated public inconsistency is one retained idle
                # identity beside a reliable internal idle clock.  It must
                # advance to a wholly idle A/B row before ``arm`` is accepted.
                if public_idle.count(True) != 1:
                    return "invalid"
                public_residual = True
        if anchor is not None and self._start_identity(row) != anchor:
            return "invalid"
        micro = row.get("hp_micro") or {}
        quiet = (micro.get("complete") is True and micro.get("events") == []
                and row.get("input", {}).get("enabled") is False
                and row["input"].get("held") == [] and row["input"].get("pending") == {})
        if not quiet:
            return "invalid"
        if waiting_fresh:
            return "waiting_fresh_disabled_idle"
        if public_residual:
            return "waiting_public_idle"
        return "waiting_clock_valid" if missing else "idle"

    def _armed_observation_ok(self, row, *, anchor=None):
        return self._armed_observation_state(row, anchor=anchor) == "idle"

    @staticmethod
    def _start_identity(row):
        return [dict(identity=s["local_id"], hp=s["hp"], max_hp=s.get("max_hp")) for s in row["slots"]]

    def _commit_start(self, args, seq, received_at):
        barrier = self.start_barrier
        if (barrier is None or args != {"start_protocol": "armed_commit_v2",
                "start_token": barrier["start_token"], "arm_seq": barrier["arm_seq"],
                "trial_id": barrier["trial_id"]}):
            self.interrupt("commit_without_matching_arm_identity")
            return False
        if barrier["state"] == "committed":
            self.event("armed_commit_duplicate_ignored", original_commit_seq=barrier["commit_seq"])
            return True
        state = self._armed_observation_state(self.latest, anchor=barrier["baseline_identity"])
        if (barrier["state"] != "armed" or self.phase != "armed" or self._script is None
                or self.clock()-barrier["arm_received_at"] >= 5.
                # Missing internal clocks retain the pre-existing commit
                # contract.  New public-residual/stale states are wait-only:
                # they never certify that it is safe to enable inputs.
                or state not in {"idle", "waiting_clock_valid"}):
            self.interrupt("commit_without_fresh_unchanged_armed_observation")
            return False
        now = self.clock()
        # Move only the unstarted schedule: no new RNG draws/history reset.
        if is_roll_counter(self._script):
            if not self._script.quiet_proved(self.runtime.snapshot(), self.input_quiet_evidence(), self.clock()):
                self.interrupt("roll_counter_commit_without_actual_quiet_owner")
                return False
        self._script.activate(now)
        self.require_terminal_receipt = self._armed_args["require_terminal_receipt"]
        self.previous_combat = self.latest
        self.phase = "opponent"
        barrier.update(state="committed", commit_seq=seq, commit_received_at=received_at,
                       commit_activation_at=now,
                       commit_clock_state=state, baseline_recreated_at_commit=False,
                       reliable_arm_baseline_sequence=barrier["baseline_sequence"],
                       commit_observation_sequence=self.latest["sequence"],
                       commit_observation_at=self.latest["read_ended"])
        self.cancel_maintenance()
        self.runtime.resume_policy()
        barrier["policy_resumed_at"] = self.clock()
        self.event("armed_commit_released", start_barrier=deepcopy(barrier))
        self.event("combat_started", style=self._script.style,
                   first_observation_sequence=self.latest["sequence"],
                   environment_version=ENVIRONMENT_VERSION, start_protocol="armed_commit_v2")
        return True

    def armed_sample(self, row, command=None):
        """Read a published commit before consuming a pre-acquired row.

        Used only in armed mode. The row keeps its original input snapshot;
        committing never turns a disabled sample into an enabled sample.
        """
        if command is not None:
            self.handle_command(command)
        self.on_sample(row)

    def _begin_maintenance(self, mode, args):
        self.maintenance_active = True
        self.maintenance_seq = self.last_processed_seq
        self.maintenance_started = self.clock()
        self.phase = "preparing" if mode in {"prepare", "opening_flame_spear"} else "resetting"
        self.event("maintenance_started", operation=mode)
        self.launch_maintenance(mode, dict(args), self.maintenance_seq, self.round_id)

    def _cancel_lock_recovery(self, reason):
        recovery, self.lock_recovery = self.lock_recovery, None
        if recovery is None:
            return
        self._retired_recoveries.add(recovery["recovery_id"])
        if is_roll_counter(self._script):
            self._script.retire("maintenance_cancelled:" + reason)
        self.cancel_maintenance()
        self.event("lock_recovery_cancelled", recovery_id=recovery["recovery_id"],
                   reason=reason, observation_sequence=None if self.latest is None else self.latest["sequence"])

    def _start_lock_recovery(self, row, now, reason):
        self._recovery_counter += 1
        recovery_id = f"{self.run_id}:{self.round_id}:{self.last_processed_seq}:relock:{self._recovery_counter}"
        self.runtime.pause_policy("opponent_lock_recovery:" + reason)
        self.cancel_maintenance()
        if is_roll_counter(self._script):
            try:
                self._script.begin_maintenance(reason, observed_at=row["read_ended"])
            except (ValueError, RuntimeError) as exc:
                self.interrupt("roll_counter_maintenance:" + repr(exc))
                return
        self._recovery_inputs_paused = True
        self.lock_recovery = dict(recovery_id=recovery_id, started_at=now,
            round_id=self.round_id, command_seq=self.last_processed_seq,
            identities=[s["local_id"] for s in row["slots"]], phase="waiting_control_exit",
            initial_sequence=row["sequence"], wait_reason=reason, completed_result=None)
        self.phase = "lock_recovery"
        self.event("lock_lost", recovery_id=recovery_id, reason=reason,
                   observation_sequence=row["sequence"], environment_version=ENVIRONMENT_VERSION,
                   script_identity_preserved=True, input_owner="none")
        self.event("opponent_attack_suppressed", recovery_id=recovery_id, reason=reason,
                   observation_sequence=row["sequence"], maintenance_active=False)

    def _finish_lock_recovery(self, seq, result):
        recovery_id = result.get("recovery_id")
        if recovery_id != self._relock_job_id:
            if recovery_id in self._retired_recoveries:
                self.event("lock_recovery_late_callback_ignored", recovery_id=recovery_id)
                return
            self.interrupt("relock_completion_identity_mismatch")
            return
        self.maintenance_active = False
        self._relock_job_id = None
        recovery = self.lock_recovery
        if (self.should_stop or recovery is None or recovery_id != recovery["recovery_id"]
                or self.phase != "lock_recovery"):
            self.event("lock_recovery_late_callback_ignored", recovery_id=recovery_id)
            if self.phase == "cancelling":
                self.phase = "terminal" if self.terminal else "idle"
            return
        if seq != recovery["command_seq"] or seq != self.last_processed_seq:
            self.interrupt("relock_completion_command_changed")
            return
        if recovery.get("death_wait_reason"):
            # Cancellation/late success cannot reopen an observed dying life.
            # The real terminal/coordinator command still owns its boundary.
            self.event("lock_recovery_callback_awaiting_terminal", recovery_id=recovery_id,
                       reason=recovery["death_wait_reason"], resume_callback_executed=False)
            return
        if (result.get("success") is not True or not all(result.get(k) is True for k in
                ("correct_lock", "valid_pair", "death_animations_clear"))
                or not finite(result.get("completed_monotonic"))
                or not self.maintenance_started <= result["completed_monotonic"] <= self.clock()):
            self.interrupt("relock_failed:" + str(result.get("error", "missing_actual_lock_proof")))
            return
        recovery["completed_result"] = result
        self.maintenance_proof = dict(run_id=self.run_id, round_id=self.round_id,
            command_seq=seq, operation="relock", **result)
        recovery["phase"] = "awaiting_fresh_post_relock_observation"
        recovery["wait_reason"] = "awaiting_fresh_post_relock_observation"
        self.event("lock_recovery_maintenance_complete", recovery_id=recovery_id, proof=result)

    def _recovery_step(self, row, now):
        """Return True while policy requests must remain suppressed; HP already recorded."""
        recovery = self.lock_recovery
        if recovery is None:
            return False
        if (recovery["round_id"] != self.round_id or recovery["command_seq"] != self.last_processed_seq
                or recovery["identities"] != [s["local_id"] for s in row["slots"]]):
            self.interrupt("lock_recovery_pair_or_round_changed")
            return True
        if now >= self._script.end:
            self._cancel_lock_recovery("original_script_tail_reached")
            self.phase = "draining"
            return True
        if now - recovery["started_at"] >= self.lock_recovery_config.timeout_s:
            self.interrupt("lock_recovery_timeout")
            return True
        wait = control_wait_reason(row["slots"], now, self.lock_recovery_config)
        if wait and wait.endswith("_observed_internal_death") and not recovery.get("death_wait_reason"):
            recovery["death_wait_reason"] = wait
            recovery["death_wait_sequence"] = row["sequence"]
            recovery["phase"] = "awaiting_terminal_after_internal_death"
            recovery["completed_result"] = None
            self.cancel_maintenance()
            self.event("lock_recovery_death_wait_latched", recovery_id=recovery["recovery_id"],
                       reason=wait, observation_sequence=row["sequence"], terminal_created=False)
        if recovery.get("death_wait_reason"):
            # A/B may lag while internal briefly hands off through idle. Keep
            # this observed death gate until this recovery is actually retired.
            wait = recovery["death_wait_reason"]
        elif row["slots"][0].get("lock_target_observed") is not True:
            wait = "own_lock_field_unknown"
        if wait:
            if self.maintenance_active and "observed_control_chain" in wait:
                self.interrupt("control_process_reentered_during_relock")
                return True
            if recovery["wait_reason"] != wait:
                recovery["wait_reason"] = wait
                self.event("recovery_wait", recovery_id=recovery["recovery_id"], reason=wait,
                           observation_sequence=row["sequence"],
                           input_owner="maintenance" if self.maintenance_active else "none")
            return True
        proof = recovery["completed_result"]
        if proof is not None:
            if row["read_ended"] < proof["completed_monotonic"]:
                return True
            if own_lock_reason(row["slots"]) is not None:
                self.interrupt("relock_completion_did_not_restore_current_target")
                return True
            self.cancel_maintenance()
            counter = is_roll_counter(self._script)
            if counter:
                try:
                    if not self._script.resume_after_maintenance(row, runtime=self.runtime,
                            evidence=self.input_quiet_evidence, clock=self.clock):
                        return True
                except (ValueError, RuntimeError) as exc:
                    self.interrupt("roll_counter_resume:" + repr(exc))
                    return True
            self.runtime.resume_policy()
            self._recovery_inputs_paused = False
            self.phase = "opponent"
            self.event("lock_recovery_end", recovery_id=recovery["recovery_id"],
                       observation_sequence=row["sequence"], duration_s=now-recovery["started_at"],
                       reason="fresh_correct_lock_restored", input_owner="policy")
            self._retired_recoveries.add(recovery["recovery_id"])
            self.lock_recovery = None
            return counter  # counter's new baseline is observe-only; next row may decide
        if self.maintenance_active:
            return True
        # Even spontaneous relock waits for observed control exit. It needs no
        # Q press, focus operation, sleep or fresh script/reset when already correct.
        if own_lock_reason(row["slots"]) is None:
            recovery["completed_result"] = dict(completed_monotonic=row["read_ended"])
            return self._recovery_step(row, now)
        self.maintenance_active = True
        self.maintenance_seq = recovery["command_seq"]
        self.maintenance_started = now
        self._relock_job_id = recovery["recovery_id"]
        recovery["phase"] = "relocking"
        recovery["wait_reason"] = "maintenance_relock_in_progress"
        self.event("lock_recovery_begin", recovery_id=recovery["recovery_id"],
                   observation_sequence=row["sequence"], input_owner="maintenance",
                   reason="observed_control_chain_clear", position_or_hp_reset=False)
        self.event("maintenance_started", operation="relock", recovery_id=recovery["recovery_id"])
        self.launch_maintenance("relock", dict(recovery_id=recovery["recovery_id"],
            max_movement_s=3., max_movement_steps=3, relock_attempts=12,
            deadline=recovery["started_at"] + self.lock_recovery_config.timeout_s,
            expected_identities=list(recovery["identities"])),
            recovery["command_seq"], self.round_id)
        return True

    def finalize_stopped_maintenance(self, *, thread, controller, os_keys):
        """Only after main's actual join: prove release, never run a resume callback."""
        state = self.runtime.snapshot()
        controller_quiet = (controller is None or (controller.input.inputs_permitted is False
                                                   and not controller.input.held_snapshot))
        if (self.should_stop is not True or (thread is not None and thread.is_alive())
                or not controller_quiet or state.get("enabled") is not False
                or state.get("held") != [] or state.get("pending") != {} or list(os_keys)):
            raise RuntimeError("stopped_maintenance_release_not_proved")
        self._cancel_lock_recovery("shutdown_join_complete")
        self.maintenance_active = False
        self._relock_job_id = None
        proof = dict(thread_observed_exited=thread is None or not thread.is_alive(),
                     controller_removed_or_disabled_and_empty=controller_quiet,
                     policy_disabled_and_released=True, os_keys=[], resume_callback_executed=False)
        self.event("maintenance_shutdown_confirmed", proof=proof)
        return proof

    def _enter_time_limit_draining(self, reason):
        # The coordinator owns the finite-task clock. Its authenticated command
        # is the cutoff; never subtract clocks across the two machines.
        if (not self.allow_time_limit or not self._receipt_pending()
                or self.start_barrier is None or self.start_barrier["state"] != "committed"):
            self.interrupt("time_limit_without_explicit_finite_arm")
            return False
        self._enter_death_draining(reason)  # same cancellation, mutex and lease
        if self.terminal and self.terminal.get("kind") == "death":
            return True  # a real observed death always takes precedence
        if self.time_limit_proof is None:
            self.time_limit_proof = dict(version="finite-defense-receipt-v1",
                round_id=self.round_id, command_seq=self.last_processed_seq,
                arm_seq=self.start_barrier["arm_seq"], reason=reason,
                observation_sequence=self.latest["sequence"],
                received_at=self.clock(), observed_at=self.latest["read_ended"])
            self.terminal = dict(kind="time_limit", dead_slots=[],
                observation_sequence=self.latest["sequence"], observed_at=self.latest["read_ended"],
                diagnostic_only=True, learning_reward=False, time_limit=self.time_limit_proof)
            self.terminal_last = self.latest
            self.event("time_limit_draining_started", proof=self.time_limit_proof,
                       not_death=True, not_win=True, learning_reward=False)
        return True

    def _receipt_boundary_complete(self):
        if self.terminal and self.terminal.get("kind") == "time_limit":
            # Alive closure needs a current complete local life window as well
            # as all three animation channels idle. No HP reward is calculated.
            if (not self.allow_time_limit or self.time_limit_proof is None
                    or self._finite_life is None or any(self._finite_life.dead_latched)
                    or self._finite_life.previous_sequence != self.latest["sequence"]
                    or self.latest["read_ended"] <= self.time_limit_proof["received_at"]
                    or any(s.get("sample_started", -math.inf) < self.time_limit_proof["received_at"]
                           for s in self.latest["slots"])
                    or self._close_observation_state() != "idle"
                    or any(s["hp"] <= 0 for s in self.latest["slots"])
                    or self.input_quiet_evidence is None):
                return False
            from pvpbot2.roll_counter_worker import RollCounterScript
            return RollCounterScript.quiet_proved(self.runtime.snapshot(),
                self.input_quiet_evidence(), self.clock())
        return self._death_complete()

    def _death_complete(self):
        if not self.terminal or self.terminal.get("kind") != "death":
            return not self._receipt_pending()
        if self.require_terminal_receipt:
            # A missing internal channel is not proof of exit. For D, wait for
            # fresh observed clocks as well as clear public A/B on both slots.
            if not pair_valid(self.latest) or any(
                s.get("animation_clock_observed") is not True
                or type(s.get("animation_internal_id")) is not int
                or not 0 <= s["animation_internal_id"] < 10**9
                or type(s.get("animation_elapsed_seconds")) not in (int, float)
                or type(s.get("animation_duration_seconds")) not in (int, float)
                or not math.isfinite(s["animation_elapsed_seconds"])
                or not math.isfinite(s["animation_duration_seconds"])
                or not 0 <= s["animation_elapsed_seconds"] < s["animation_duration_seconds"]
                for s in self.latest["slots"]):
                return False
        return (pair_valid(self.latest) and set(self.terminal["dead_slots"]).issubset(self.death_animation_seen)
                and all(DEATH_ANIMATION not in (s.get("animation_a"), s.get("animation_b"),
                        s.get("animation_internal_id") if s.get("animation_clock_observed") else None)
                        for s in self.latest["slots"]))

    def _close_observation_state(self):
        """Standing/crouching idle or a missing internal channel; never repair it."""
        if not pair_valid(self.latest) or not 0 <= self.clock()-self.latest["read_ended"] <= .1:
            return "invalid"
        missing = False
        for slot in self.latest["slots"]:
            if (slot.get("animation_a") not in FINAL_QUIET_POSE_IDS
                    or slot.get("animation_b") not in FINAL_QUIET_POSE_IDS):
                return "active"
            internal = slot.get("animation_internal_id")
            if slot.get("animation_clock_observed") is not True:
                if internal is not None and internal not in FINAL_QUIET_POSE_IDS:
                    return "active"
                missing = True
            elif (internal not in FINAL_QUIET_POSE_IDS
                  or type(slot.get("animation_elapsed_seconds")) not in (int, float)
                  or type(slot.get("animation_duration_seconds")) not in (int, float)
                  or not 0 <= slot["animation_elapsed_seconds"] < slot["animation_duration_seconds"]):
                return "active"
        return "missing_clock" if missing else "idle"

    def _remember_close_clear(self):
        if self.phase == "death_draining" and self._receipt_boundary_complete() and self._close_observation_state() == "idle":
            self._close_clear_observation = dict(round_id=self.round_id, sequence=self.latest["sequence"],
                at=self.latest["read_ended"], identities=[s["local_id"] for s in self.latest["slots"]],
                hp=[s["hp"] for s in self.latest["slots"]], max_hp=[s["max_hp"] for s in self.latest["slots"]],
                dead_slots=list(self.terminal["dead_slots"]))

    def _advance_pending_close(self):
        pending = self._pending_close
        if pending is None:
            return
        state, anchor = self.runtime.snapshot(), pending["anchor"]
        observation = self._close_observation_state()
        if (self.should_stop or self.phase != "death_draining" or self.round_id != pending["round_id"]
                or self.last_processed_seq != pending["command_seq"] or not self._receipt_pending()
                or state.get("enabled") is not False or state.get("held") != [] or state.get("pending") != {}
                or state.get("fault_reason") or self.maintenance_active or observation in {"invalid", "active"}
                or [s["local_id"] for s in self.latest["slots"]] != anchor["identities"]
                or [s["hp"] for s in self.latest["slots"]] != anchor["hp"]
                or [s["max_hp"] for s in self.latest["slots"]] != anchor["max_hp"]
                or not self.terminal or self.terminal.get("dead_slots") != anchor["dead_slots"]):
            self.interrupt("close_round_state_changed_while_pending")
            return
        if self.clock()-pending["started_at"] >= 5.:
            self.interrupt("close_round_fresh_observation_timeout")
            return
        if observation == "missing_clock":
            return  # Keep sampling/heartbeat with all inputs disabled.
        if not self._receipt_boundary_complete():
            self.interrupt("close_round_death_not_complete")
            return
        self.final_receipt_id = pending["receipt_id"]
        if self.frozen_model_resources is not None:
            from pvpbot2.paired_rollout import current_collector
            paired = current_collector(self)
            if paired is not None:
                paired.close(self)
        self.phase = "terminal"
        self._pending_close = None
        self.event("round_closed", final_receipt_id=self.final_receipt_id,
                   drain_proof_id=self.drain_proof["proof_id"], observation_sequence=self.latest["sequence"],
                   pending_seconds=self.clock()-pending["started_at"],
                   current_complete_observation_required=True, diagnostic_only=True,
                   boundary_kind=self.terminal["kind"], time_limit=self.time_limit_proof)
        self._retire_model("paired_terminal_receipt_completed")
        if self._retired_model_life is not None:
            self.event('frozen_model_retired_tail_completed', life=self._retired_model_life.snapshot(),
                       final_receipt_id=self.final_receipt_id, diagnostic_only=True)
        self._retired_model_life = None

    def handle_command(self, command):
        received_at = self.clock()
        if self.should_stop:
            return False
        if command.get("run_id") != self.run_id:
            return False  # stale command file from another run cannot acquire control
        seq, round_id = command.get("command_seq"), command.get("round_id")
        if (isinstance(seq, bool) or not isinstance(seq, int) or seq < 0 or
                isinstance(round_id, bool) or not isinstance(round_id, int) or round_id < 0):
            self.interrupt("malformed_command_identity")
            return False
        if seq <= self.last_processed_seq or round_id < self.round_id:
            return False
        mode, args = command.get("mode"), command.get("args", {})
        if (command.get("schema") != COMMAND_SCHEMA or not isinstance(args, dict)
                or mode not in {"idle", "prepare", "reset", "opening_flame_spear", "opponent", "stop", "drain", "close_round", "arm", "commit"}):
            self.interrupt("malformed_command")
            return False
        if round_id != self.round_id and not (mode in {"opponent", "arm"} and round_id == self.round_id + 1):
            self.interrupt("unexpected_future_round")
            return False
        if mode == "arm" and round_id == self.round_id+1 and self.phase in {"ready", "reset_ready"}:
            wait = self._arm_clock_wait
            if wait is not None and command != wait["command"]:
                self.interrupt("arm_clock_wait_command_identity_changed")
                return False
            state = self._armed_observation_state(self.latest,
                anchor=None if wait is None else wait["identity"])
            if state.startswith("waiting_"):
                if wait is None:
                    self._arm_clock_wait = dict(command=deepcopy(command), at=received_at,
                        identity=self._start_identity(self.latest))
                self.event("waiting_armed_baseline", state=state, operation="arm_before_model_baseline",
                           observation_sequence=self.latest["sequence"], trainable=False)
                return False  # Same file/seq will be retried after the next actual row.
            if state == "invalid" and wait is not None:
                self.interrupt("arm_clock_wait_observation_changed")
                return False
        # Replays cannot cancel a newer recovery/close handshake or change its
        # command-sequence authority. Same-payload network retries normally
        # already exited above; this also handles a new seq repeating commit.
        barrier = self.start_barrier
        if mode == "commit" and barrier is not None and barrier["state"] == "committed":
            expected = dict(start_protocol="armed_commit_v2", start_token=barrier["start_token"],
                            arm_seq=barrier["arm_seq"], trial_id=barrier["trial_id"])
            if args == expected:
                self.event("armed_commit_duplicate_ignored", ignored_seq=seq,
                           original_commit_seq=barrier["commit_seq"], side_effects=False)
                return True
        if mode == "arm" and round_id == self.round_id and barrier is not None:
            if barrier["state"] == "armed" and args == self._armed_args:
                self.event("arm_duplicate_ignored", ignored_seq=seq,
                           original_arm_seq=barrier["arm_seq"], side_effects=False)
                return True
        self.last_processed_seq = seq
        self._arm_clock_wait = None
        if self._pending_close is not None:
            self.event("close_round_pending_cancelled", receipt_id=self._pending_close["receipt_id"], next_mode=mode)
            self._pending_close = None
        self.event("command_accepted", mode=mode, target_round_id=round_id, received_at=received_at)
        self._cancel_lock_recovery("new_command:" + mode)
        if mode == "stop":
            self.phase, self.should_stop = "stopping", True
            self.cancel_maintenance()
            self.runtime.request_stop("coordinator_stop")
            self._audit_defense_script(self._script, "coordinator_stop")
            self._retire_model("coordinator_stop")
            return True
        if mode == "commit":
            return self._commit_start(args, seq, received_at)
        if mode == "arm" and round_id == self.round_id:
            if (self.start_barrier is None or self.start_barrier["state"] != "armed"
                    or args != self._armed_args):
                self.interrupt("arm_replay_identity_or_state_mismatch")
                return False
            self.event("arm_duplicate_ignored", original_arm_seq=self.start_barrier["arm_seq"])
            return True
        if mode == "drain":
            if not self._receipt_pending():
                self.interrupt("drain_without_open_receipt_round")
                return False
            boundary = args.get("boundary_kind", "death")
            if boundary == "time_limit":
                return self._enter_time_limit_draining("coordinator_time_limit")
            if boundary != "death":
                self.interrupt("unknown_drain_boundary_kind")
                return False
            self._enter_death_draining("coordinator_drain")
            return True
        if mode == "close_round":
            receipt = args.get("receipt_id")
            state = self.runtime.snapshot()
            if (not isinstance(receipt, str) or not receipt.strip()
                    or not self._receipt_pending() or self.phase != "death_draining"
                    or not self.terminal
                    or args.get("boundary_kind", "death") != self.terminal.get("kind")
                    or not (self.terminal.get("kind") == "death" and self.terminal.get("dead_slots")
                            or self.terminal.get("kind") == "time_limit" and self.allow_time_limit
                            and self.time_limit_proof is not None and not self.terminal.get("dead_slots"))
                    or state.get("enabled") is not False or state.get("held") != []
                    or state.get("pending") != {} or state.get("fault_reason")
                    or self.maintenance_active):
                self.interrupt("close_round_without_complete_death_and_released_inputs")
                return False
            self._remember_close_clear()
            anchor = self._close_clear_observation
            if (anchor is None or anchor["round_id"] != self.round_id
                    or self._close_observation_state() not in {"idle", "missing_clock"}):
                self.interrupt("close_round_without_complete_death_and_released_inputs")
                return False
            self._pending_close = dict(receipt_id=receipt, round_id=self.round_id, command_seq=seq,
                                       started_at=self.clock(), anchor=deepcopy(anchor))
            if self._close_observation_state() == "missing_clock":
                self.event("close_round_pending_observation", receipt_id=receipt,
                           observation_sequence=self.latest["sequence"], prior_complete_observation=anchor,
                           inputs_remain_disabled=True)
            self._advance_pending_close()
            return not self.should_stop
        if mode == "idle":
            self._idle(cancel=True)
            return True
        if self._receipt_pending():
            self.interrupt("terminal_receipt_required_before_" + mode)
            return False
        if self.maintenance_active:
            self.interrupt("command_while_maintenance_busy")
            return False
        if mode == "prepare":
            if type(args.get("reset_only", False)) is not bool:
                self.interrupt("invalid_reset_prepare_mode")
                return False
            if "training_spacing_m" in args:
                target = args["training_spacing_m"]
                if (args.get("reset_only") or type(target) not in (int,float)
                        or not math.isfinite(target) or not .5 <= target <= 6.):
                    self.interrupt("invalid_training_spacing_target")
                    return False
            self._idle()
            self.prepared_round = None
            self.maintenance_proof = None
            self.pending_prepare_args = dict(args)
            self.maintenance_started = self.clock()
            if not self._death_complete():
                self.phase = "waiting_death"
            else:
                self._begin_maintenance("prepare", args)
            return True
        if mode == "opening_flame_spear":
            if (self.phase != "ready" or self.prepared_round != self.round_id
                    or (self.maintenance_proof or {}).get("reset_only") is True
                    or self.opening_attempted_round == self.round_id):
                self.interrupt("opening_requires_prepared_round_and_single_attempt")
                return False
            expected = args.get("expected_identities")
            if (not isinstance(expected, list) or len(expected) != 2 or not pair_valid(self.latest)
                    or expected != [s["local_id"] for s in self.latest["slots"]]):
                self.interrupt("opening_expected_pair_identity_mismatch")
                return False
            self._idle()
            self.opening_attempted_round = self.round_id
            self.opening_flame_spear_proof = None
            self._begin_maintenance(mode, args)
            return True
        if mode == "reset":
            if (self.prepared_round != self.round_id or self.phase != "ready" or
                    self.reset_completed_round == self.round_id or not args.get("barrier_id")):
                self.interrupt("reset_without_fresh_local_prepare_and_pair_barrier")
                return False
            self._idle()
            reset_args = dict(args, allow_unlocked_reset=(self.maintenance_proof or {}).get("reset_only") is True)
            self._begin_maintenance("reset", reset_args)
            return True
        if mode in {"arm", "opponent"} and (self.maintenance_proof or {}).get("reset_only") is True:
            self.interrupt("combat_requires_normal_locked_prepare")
            return False
        if mode == "arm":
            if (args.get("start_protocol") != "armed_commit_v2"
                    or not isinstance(args.get("start_token"), str) or not 1 <= len(args["start_token"]) <= 200
                    or not isinstance(args.get("trial_id"), str) or not args["trial_id"]
                    or args.get("require_terminal_receipt") is not True
                    or not self._armed_observation_ok(self.latest)):
                self.interrupt("arm_requires_fresh_disabled_idle_D_baseline")
                return False
        elif args.get("start_protocol", "legacy") != "legacy":
            self.interrupt("opponent_requires_legacy_protocol")
            return False
        allow_time_limit = args.get("allow_time_limit", False)
        if (type(allow_time_limit) is not bool or allow_time_limit and
                (mode != "arm" or args.get("require_terminal_receipt") is not True
                 or type(args.get("duration_s")) not in (int, float)
                 or not math.isfinite(args["duration_s"]) or not 3 <= args["duration_s"] <= 3600
                 or self.input_quiet_evidence is None)):
            self.interrupt("invalid_finite_time_limit_authorization")
            return False
        allow_partial_hp = args.get("allow_partial_hp", False)
        require_receipt = args.get("require_terminal_receipt", False)
        if not isinstance(require_receipt, bool):
            self.interrupt("require_terminal_receipt_must_be_boolean")
            return False
        if not isinstance(allow_partial_hp, bool):
            self.interrupt("allow_partial_hp_must_be_boolean")
            return False
        if (self.phase not in {"ready", "reset_ready"} or self.prepared_round != self.round_id
                or round_id != self.round_id + 1
                or not pair_baseline(self.latest, allow_partial_hp=allow_partial_hp)):
            self.interrupt("opponent_without_fresh_ready_baseline")
            return False
        if self.terminal and self.terminal.get("kind") == "death" and self.reset_completed_round != self.round_id:
            self.interrupt("opponent_before_terminal_reset")
            return False
        model_start = self.clock() if args.get("style") in {"frozen_model", "frame_coverage_v1", "passive_retreat4_v1", "mirror_breakaway_v1"} else None
        model_stages = []
        stage_at = model_start
        def model_stage(name):
            nonlocal stage_at
            if model_start is not None:
                completed = self.clock()
                model_stages.append(dict(stage=name, started_at=stage_at,
                                         ended_at=completed, seconds=completed-stage_at))
                stage_at = completed
        finite_life = None
        try:
            if (args.get('style') == 'human335_v1') != self.human_controlled:
                raise ValueError('human recording and opponent style must agree')
            if allow_time_limit:
                # Reuse the existing complete micro-window/identity/dedup latch;
                # this class has no policy, HP settlement or reward ownership.
                from pvpbot2.roll_counter_worker import RollCounterLife
                finite_life = RollCounterLife(f"{self.run_id}:{round_id}:finite")
                finite_life.ingest(self.latest, baseline=True)
            if model_start is not None:
                if self.frozen_model_resources is None:
                    raise ValueError("frozen model assets were not preloaded at startup")
                state = self.runtime.snapshot()
                if state.get('enabled') or state.get('held') or state.get('pending'):
                    raise ValueError("model round requires actual paused/released input baseline")
                script = self.frozen_model_resources.new_round(args, run_id=self.run_id,
                    round_id=round_id, row=self.latest, now=self.clock(), clock=self.clock)
                model_stage('round_resources')
            elif args.get("style") in ROLL_COUNTER_STYLES:
                from pvpbot2.roll_counter_worker import RollCounterScript
                if self.input_quiet_evidence is None:
                    raise ValueError("roll counter needs an actual joined-maintenance/OS input witness")
                script = RollCounterScript(args, self.clock(), self.reactive_frames,
                    round_key=f"{self.run_id}:{round_id}")
                if not script.quiet_proved(self.runtime.snapshot(), self.input_quiet_evidence(), self.clock()):
                    raise ValueError("roll counter requires a released owner at arm")
                script.life.ingest(self.latest, baseline=True)
            else:
                script = (ReactiveFrozenScript(args, self.clock(), self.reactive_frames)
                          if args.get("style") in REACTIVE_STYLES
                          else FrozenOpponent(args, self.clock()))
        except (ValueError, TypeError) as exc:
            self.interrupt(f"invalid_opponent_config:{exc}")
            return False
        self.round_id = round_id
        self.allow_time_limit, self._finite_life = allow_time_limit, finite_life
        self.time_limit_proof = None
        self.require_terminal_receipt = require_receipt if mode != "arm" else False
        self.final_receipt_id = None
        self.drain_proof = None
        self._close_clear_observation = None
        self._pending_close = None
        metadata = script.private_metadata() if hasattr(script, "private_metadata") else None
        model_stage('round_metadata')
        self.private_log({"run_id": self.run_id, "round_id": round_id, "node_id": self.node_id,
                          "command_seq": seq, "opponent_config": dict(args),
                          "frozen_metadata": metadata,
                          "exclude_from_policy_inputs": True})
        model_stage('private_log')
        self.terminal = None
        self.terminal_last = None
        self._retired_model_life = None
        self.death_animation_seen.clear()
        self.previous_combat = self.latest
        self.phase, self._script = ("armed" if mode == "arm" else "opponent"), script
        self._counter_life = script.life if is_roll_counter(script) else None
        self._armed_args = deepcopy(args) if mode == "arm" else None
        self.start_barrier = (dict(protocol="armed_commit_v2", state="armed", arm_seq=seq,
            start_token=args["start_token"], trial_id=args["trial_id"], arm_received_at=received_at,
            baseline_sequence=self.latest["sequence"], baseline_at=self.latest["read_ended"],
            baseline_identity=self._start_identity(self.latest),
            opponent_identity={key:args.get(key) for key in
                ("style", "model_manifest_sha256", "equipment_sha256", "configuration_id")},
            commit_seq=None, commit_received_at=None, policy_resumed_at=None,
            first_enabled_observation_at=None, first_enabled_observation_sequence=None,
            first_submit_at=None, first_submit_sequence=None, first_submit_action_id=None)
            if mode == "arm" else None)
        if args.get("style") in {"frozen_model", "frame_coverage_v1", "passive_retreat4_v1", "mirror_breakaway_v1"}:
            self._model_script = script
            try:
                # Keep the real disabled-input baseline in history, without
                # inventing a policy choice on an already recorded row. The
                # next consecutive fresh sample is the first decision. Never
                # rebase past missing rows or intervening HP/death events.
                observed = script.observe(self.latest)
                model_stage('baseline_observe_only')
                self.private_log(dict(event='frozen_model_baseline_observed', run_id=self.run_id,
                    round_id=round_id, observation_sequence=self.latest['sequence'],
                    observation_at=self.latest['read_ended'], observed_at=self.clock(),
                    observation_sha256=hashlib.sha256(observed.vector.tobytes()).hexdigest(),
                    input_enabled=self.latest['input']['enabled'], policy_decision=False,
                    learning=False, exclude_from_policy_inputs=True))
                model_stage('baseline_log')
            except Exception as exc:
                self.event('frozen_model_command_timing', stages=model_stages,
                           baseline_sequence=self.latest['sequence'], failed_stage='baseline_observe_only')
                self.interrupt("frozen_model_baseline:" + repr(exc))
                return False
        self._recovery_inputs_paused = False
        self.cancel_maintenance()  # explicitly disable the separate maintenance input
        model_stage('maintenance_cancel_release')
        if mode == "arm":
            # Keep all keys disabled. No policy inference or random draw here.
            self.event("opponent_armed", start_barrier=deepcopy(self.start_barrier))
            return True
        self.runtime.resume_policy()
        model_stage('policy_resume')
        self.event("combat_started", style=script.style, first_observation_sequence=self.latest["sequence"],
                   environment_version=ENVIRONMENT_VERSION)
        if model_start is not None:
            self.event('frozen_model_command_timing', stages=model_stages,
                round_initialization=script.round_initialization_timing,
                baseline_sequence=self.latest['sequence'], baseline_at=self.latest['read_ended'],
                baseline_age_at_resume=stage_at-self.latest['read_ended'],
                total_before_combat_event_s=stage_at-model_start,
                first_decision='next_consecutive_fresh_observation')
        return True

    def maintenance_finished(self, seq, mode, result):
        if mode == "relock":
            self._finish_lock_recovery(seq, result)
            return
        if seq != self.maintenance_seq:
            self.interrupt("maintenance_completion_identity_mismatch")
            return
        self.maintenance_active = False
        if self.should_stop:
            return
        if self.phase == "death_draining":
            # A drain can cancel an in-flight maintenance thread. Its late
            # completion must not reopen ready/reset_ready or authorize inputs.
            self.event("maintenance_cancelled", operation=mode, during_death_drain=True)
            return
        if self.phase == "cancelling":
            self.phase = "terminal" if self.terminal else "idle"
            self.event("maintenance_cancelled", operation=mode)
            return
        if result.get("success") is not True:
            self.interrupt(f"maintenance_{mode}_failed:{result.get('error', 'unknown')}")
            return
        if mode == "opening_flame_spear":
            if (not all(result.get(key) is True for key in
                    ("effect_confirmed", "idle_confirmed", "hp_stable", "inputs_released",
                     "valid_pair", "correct_lock", "death_animations_clear"))
                    or result.get("tap_count") != 1):
                self.interrupt("opening_completion_missing_actual_effect_idle_release_proof")
                return
            self.opening_flame_spear_proof = dict(result, command_seq=seq, round_id=self.round_id)
        if mode == "prepare":
            reset_only = (self.pending_prepare_args or {}).get("reset_only") is True
            required = ("reset_only", "valid_pair", "death_animations_clear") if reset_only else ("correct_lock", "valid_pair", "death_animations_clear")
            if not all(result.get(key) is True for key in required):
                self.interrupt("prepare_completion_missing_actual_pair_proof")
                return
        if mode == "reset" and (result.get("own_e3_cycle_complete") is not True
                                or result.get("item_steps") != ["E+1", "E+2", "E+3"]
                                or result.get("own_e3_animation_id") != 50180):
            self.interrupt("reset_completion_missing_own_e3_cycle_proof")
            return
        self.maintenance_proof = {"run_id": self.run_id, "round_id": self.round_id,
                                  "command_seq": seq, "operation": mode, **result}
        if mode in {"prepare", "opening_flame_spear"}:
            self.prepared_round, self.phase = self.round_id, "ready"
        else:
            self.reset_completed_round, self.phase = self.round_id, "reset_ready"
        self.event("maintenance_complete", proof=self.maintenance_proof)

    def on_sample(self, row):
        if self.frozen_model_resources is not None:
            from pvpbot2.paired_rollout import current_collector
            paired = current_collector(self)
            if paired is not None and not paired.finished:
                paired.advance(row)
                self._process_sample(row)
                if not self.should_stop and self.latest is row:
                    paired.quiet(row, self)
                return
        return self._process_sample(row)

    def _process_sample(self, row):
        if self._counter_life is not None:
            if self.should_stop:
                return
            try:
                evidence = self._counter_life.ingest(row)
                self.private_log(dict(event="roll_counter_life_observed", run_id=self.run_id,
                    round_id=self.round_id, evidence=evidence, exclude_from_policy_inputs=True))
                self._on_sample(row)
            except Exception as exc:
                self.interrupt("roll_counter_life:" + repr(exc))
            return
        if self._retired_model_life is not None:
            if self.should_stop:
                return
            try:
                state = self.runtime.snapshot()
                if (self.phase != 'death_draining' or self._script is not None or self._model_script is not None
                        or self.maintenance_active or self.lock_recovery is not None
                        or state.get('enabled') is not False or state.get('held') != [] or state.get('pending') != {}
                        or row.get('input', {}).get('enabled') is not False
                        or row.get('input', {}).get('held') != [] or row.get('input', {}).get('pending') != {}):
                    raise ValueError('retired model round cannot resume or acquire inputs')
                evidence = self._retired_model_life.ingest(row)
                if evidence['micro_unknown'] is not None or evidence['additional_dead_slots']:
                    self.event('frozen_model_retired_life_diagnostic', evidence=evidence, diagnostic_only=True)
                self._on_sample(row)
            except Exception as exc:
                self.interrupt('frozen_model_tail:' + repr(exc))
            return
        # Legacy paths retain their original behavior and exception propagation.
        if self._model_script is None:
            return self._on_sample(row)
        try:
            if not self.should_stop:
                self._model_script.ingest(row)
                if (row.get("external_gap") or (self.latest and
                        row["read_ended"] - self.latest["read_ended"] > .050)):
                    from pvpbot2.frozen_worker_model import isolated_peer_jitter
                    jitter = isolated_peer_jitter(self, row, self.clock())
                    if jitter is not None:
                        # The normal history builder rejects a 50ms edge. Start
                        # a new history at this real row, without joining across
                        # the gap or changing the worker's HP and action clocks.
                        self._model_script.adapter.backend.observer.reset("frozen_peer_jitter")
                        self.event("frozen_peer_jitter", history_reset=True, **jitter)
                        # Keep the measured gap on the recorder's original row.
                        row = dict(row, external_gap=False, frozen_peer_jitter=jitter)
            self._on_sample(row)
            self._maybe_retire_dead_model()
            # Early relock/death returns must still consume each real row.
            if not self.should_stop and self.latest is row and self._model_script is not None:
                if self.phase == "armed" or (self.start_barrier is not None
                        and self.start_barrier["state"] == "committed"
                        and self.start_barrier["first_enabled_observation_at"] is None):
                    self._model_script.observe(row)  # history only, no RNG decision
                else:
                    self._model_tick(row)
                if self._pending_close is not None:
                    self._advance_pending_close()
        except Exception as exc:
            self.interrupt("frozen_model_step:" + repr(exc))

    def _diagnostic_stage(self, name):
        timing = getattr(self, "_diagnostic_timing", None)
        if timing is not None:
            timing.enter(name)  # bounded in-memory timing; no logging or IO

    def _execution_observation_fresh(self, row):
        checked_at = self.clock()
        age = checked_at - row["read_ended"]
        if 0 <= age <= .075:  # same 75 ms execution budget; no new sample/mask gate
            return True
        # Use the existing stop/release path before persisting diagnostics.
        self.interrupt("observation_stale_before_submit")
        self.execution_freshness_failure = {
            "checked_at": checked_at, "observation_sequence": row.get("sequence"),
            "read_ended": row["read_ended"], "observation_age_s": age,
            "execution_budget_s": .075, "submitted": False,
        }
        return False

    def _on_sample(self, row):
        if self.should_stop:
            return
        self._diagnostic_stage("sample_precheck")
        now = self.clock()
        seq = row.get("sequence")
        bad_sequence = self.last_sample_seq is not None and seq != self.last_sample_seq + 1
        gap = bool(row.get("external_gap") or bad_sequence)
        # A recording-only micro overrun is already excluded on disk. Preserve
        # its gap flag through the life check, which must validate both anchors.
        micro_gap = (not bad_sequence and row.get("human_hp_micro_gap_only") is True
                     and self._human_micro_gap_candidate(row, now))
        if micro_gap:
            gap = False
        jitter_deaths = None
        jitter_read_gap = None
        # A human drives this client locally. A slightly late recording sample
        # need not cancel a healthy fight. Keep the raw gap so offline outcome
        # windows crossing it are still excluded. Never relax a sequence loss,
        # a broken HP stream, stale state, or the bot's policy clock.
        quiet_death_interval = False
        if (gap and not bad_sequence and self.human_controlled
                and self.phase in ("opponent", "death_draining")
                and self.latest is not None and self._arm_clock_wait is None
                and not self.latest.get("external_gap")
                and pair_valid(row) and 0 <= now-row["read_ended"] <= .05
                and .05 < (row.get("interval_s") or 0) <= .065
                and 0 < row["read_ended"]-self.latest["read_ended"] <= .065
                and (row.get("hp_micro") or {}).get("complete") is True):
            if self.phase == "opponent" and row.get("input",{}).get("human_capture_phase") == "human_combat":
                jitter_deaths = self._human_jitter_deaths(row)
            elif self._human_quiet_death_interval(row):
                quiet_death_interval = True
                jitter_deaths = ()
            if jitter_deaths is not None:
                jitter_read_gap = row["read_ended"] - self.latest["read_ended"]
                gap=False
        if self._receipt_pending() and self.latest is not None:
            elapsed = row["read_ended"] - self.latest["read_ended"]
            gap = gap or not 0 < elapsed <= .075
        requires_continuity = self._arm_clock_wait is not None or self.phase in {"armed", "opponent", "draining", "lock_recovery", "death_draining", "terminal", "waiting_death", "cancelling"}
        if requires_continuity and self.latest is not None:
            gap = gap or not 0 < row["read_ended"] - self.latest["read_ended"] <= .075
        if (not pair_valid(row) or (gap and requires_continuity) or now - row["read_ended"] > .1):
            # Preserve rejected row identity BEFORE stop/logging can block.
            # The existing fatal condition above is unchanged.
            self.observation_failure = {
                "checked_at": now, "phase": self.phase, "rejected_sequence": seq,
                "last_accepted_sequence": self.last_sample_seq,
                "expected_sequence": None if self.last_sample_seq is None else self.last_sample_seq + 1,
                "read_ended": row["read_ended"], "observation_age_s": now-row["read_ended"],
                "previous_read_ended": None if self.latest is None else self.latest["read_ended"],
                "read_end_gap_s": None if self.latest is None else row["read_ended"]-self.latest["read_ended"],
                "raw_interval_s": row.get("interval_s"), "raw_external_gap": bool(row.get("external_gap")),
                "bad_sequence": bad_sequence, "gap": gap, "requires_continuity": requires_continuity,
                "pair_valid": pair_valid(row), "age_over_100ms": now-row["read_ended"] > .1,
                "receipt_pending": self._receipt_pending(),
                "human_capture_phase": (row.get("input") or {}).get("human_capture_phase"),
                "control_owner": (row.get("input") or {}).get("control_owner"),
                "human_round": (row.get("input") or {}).get("human_round"),
                "slot_quality": [{key:s.get(key) for key in ("valid", "local_id", "hp", "max_hp",
                    "sample_ended", "animation_clock_observed", "animation_clock_status",
                    "animation_internal_id", "animation_clock_read_index", "animation_clock_write_index")}
                    for s in row.get("slots", [])],
                "micro": {key:(row.get("hp_micro") or {}).get(key) for key in
                    ("complete", "max_gap_s", "end_age_s", "from_at", "through_at")},
            }
            self.interrupt("observation_external_interruption")
            return
        if gap:
            # Already-closed positioning/refresh is outside the combat ledger.
            # A focus handoff can briefly delay this loop; retain the gap as
            # nontraining evidence and demand a fresh baseline before fighting.
            self.event("noncombat_observation_gap", previous_sequence=self.last_sample_seq,
                       next_sequence=seq, phase=self.phase, trainable=False)
        self.last_sample_seq, self.latest = seq, row
        if (self.start_barrier is not None and self.start_barrier["state"] == "committed"
                and self.start_barrier["first_enabled_observation_at"] is None
                and row.get("input", {}).get("enabled") is True):
            self.start_barrier.update(first_enabled_observation_at=row["read_ended"],
                                     first_enabled_observation_sequence=seq)
        self.runtime.heartbeat()
        if self.runtime.fault_reason:
            self.interrupt(f"runtime_fault:{self.runtime.fault_reason}")
            return
        if self._arm_clock_wait is not None:
            wait = self._arm_clock_wait
            if self.clock()-wait["at"] >= 5. or self._armed_observation_state(row, anchor=wait["identity"]) == "invalid":
                self.interrupt("arm_clock_wait_changed_or_timeout")
                return
        if self._finite_life is not None and (self.phase == "armed" or self._receipt_pending()):
            try:
                # Only the life latch gets a view of the continuous HP stream.
                # The recorder, current row and next jitter check see the raw gap.
                if micro_gap:
                    self._finite_life.quarantine_human_recording_gap(row)
                else:
                    life_row = row if jitter_deaths is None else dict(row, external_gap=False)
                    self._finite_life.ingest(life_row)
            except ValueError as exc:
                if micro_gap:
                    # Keep the release/collection protocol's original reason.
                    # The exact rejection is diagnostic only, not a new class
                    # of failures eligible for a physical-key idle recheck.
                    self.observation_failure = {
                        "checked_at": now, "phase": self.phase, "rejected_sequence": seq,
                        "last_accepted_sequence": self._finite_life.previous_sequence,
                        "human_hp_micro_gap_rejected": str(exc),
                        "max_gap_s": (row.get("hp_micro") or {}).get("max_gap_s"),
                    }
                    self.interrupt("finite_life_observation:counter_life:hp_micro_incomplete_window")
                else:
                    self.interrupt("finite_life_observation:" + str(exc))
                return
        if jitter_deaths is not None:
            self.event("human_death_recording_jitter" if quiet_death_interval else "human_recording_jitter",
                       sequence=seq, interval_s=row["interval_s"],
                       read_end_gap_s=jitter_read_gap,
                       receipt_pending=self._receipt_pending(), raw_external_gap=True, trainable=False)
        if self.phase == "armed":
            if self.clock()-self.start_barrier["arm_received_at"] >= 5.:
                self.interrupt("armed_commit_timeout")
            else:
                state = self._armed_observation_state(row, anchor=self.start_barrier["baseline_identity"])
                self.start_barrier["waiting_clock_valid"] = state == "waiting_clock_valid"
                if state == "invalid":
                    self.interrupt("armed_observation_changed_or_invalid")
                elif state.startswith("waiting_"):
                    self.event("waiting_armed_baseline", state=state, operation="armed",
                               observation_sequence=seq, trainable=False)
            if self.phase == "armed" or self.should_stop:
                return
        for index, slot in enumerate(row["slots"]):
            if DEATH_ANIMATION in (slot.get("animation_a"), slot.get("animation_b"),
                    slot.get("animation_internal_id") if self.require_terminal_receipt and slot.get("animation_clock_observed") is True else None):
                self.death_animation_seen.add(index)
        model_life = self._retired_model_life or self._model_script or self._counter_life
        dead = ([i for i, value in enumerate(model_life.dead_latched) if value]
                if model_life is not None else
                death_slots(row, include_internal=self.require_terminal_receipt or self.lock_recovery is not None))
        if self._finite_life is not None and self._receipt_pending():
            dead = sorted(set(dead) | {i for i,value in enumerate(self._finite_life.dead_latched) if value})
        if jitter_deaths:
            dead = sorted(set(dead).union(jitter_deaths))
        if self.terminal and self.terminal.get("kind") == "time_limit" and dead:
            # Same local life; do not overwrite/replay earlier HP diagnostics.
            self.terminal.update(kind="death", dead_slots=dead, observation_sequence=seq,
                                 observed_at=row["read_ended"], superseded_time_limit=True)
            self._close_clear_observation = None
            if self._pending_close is not None:
                self.event("time_limit_receipt_superseded_by_death",
                           receipt_id=self._pending_close["receipt_id"])
                self._pending_close = None
            self.event("terminal_recorded", terminal=self.terminal)
        if not self.terminal and dead and self.phase in {"idle", "ready", "preparing", "death_draining"}:
            self.terminal = {"kind": "death", "dead_slots": dead, "observation_sequence": seq,
                             "observed_at": now, "outside_combat": self.phase != "death_draining",
                             "diagnostic_only": True, "learning_reward": False}
            self.terminal_last = row
            self.event("terminal_recorded", terminal=self.terminal)
            self._idle(cancel=True)
            if not self.maintenance_active and not self._receipt_pending():
                self.phase = "terminal"
            return
        if self.terminal and self.terminal.get("kind") in {"death", "time_limit"} and self.phase in {"terminal", "waiting_death", "cancelling", "death_draining"}:
            # Latch a same-round second death before any refresh. Keep the raw
            # delayed edge as terminal follow-up evidence; the coordinator owns
            # final simultaneous-death adjudication, not a future action sample.
            prior = self.terminal_last
            if prior is not None:
                damage = [max(0, prior["slots"][i]["hp"] - row["slots"][i]["hp"]) for i in (0, 1)]
                extra_dead = set(dead) - set(self.terminal["dead_slots"])
                if extra_dead or any(damage):
                    self.terminal["dead_slots"] = sorted(set(self.terminal["dead_slots"]) | extra_dead)
                    self.event("terminal_followup", previous_sequence=prior["sequence"], next_sequence=seq,
                               self_damage=damage[0], enemy_damage=damage[1], additional_dead_slots=sorted(extra_dead),
                               diagnostic_only=True, learning_reward=False)
            self.terminal_last = row
        if self.phase in {"opponent", "draining", "lock_recovery"}:
            previous = self.previous_combat
            damage = [max(0, previous["slots"][i]["hp"] - row["slots"][i]["hp"]) for i in (0, 1)]
            self._diagnostic_stage("combat_event_write")
            if micro_gap:
                micro = row["hp_micro"]
                self.event("human_hp_micro_gap", previous_sequence=previous["sequence"], next_sequence=seq,
                           from_at=micro["from_at"], through_at=micro["through_at"],
                           max_gap_s=micro["max_gap_s"], max_gap_limit_s=micro["max_gap_limit_s"],
                           stream_id=micro["stream_id"], raw_complete=False, damage_unknown=True,
                           diagnostic_only=True, trainable=False, learning_reward=False)
            else:
                self.event("combat_transition", previous_sequence=previous["sequence"], next_sequence=seq,
                           self_damage=damage[0], enemy_damage=damage[1], interval_s=row.get("interval_s"),
                           diagnostic_only=True, learning_reward=False)
            self._diagnostic_stage("combat_after_event")
            self.previous_combat = row
            if dead:
                self.terminal = {"kind": "death", "dead_slots": dead, "observation_sequence": seq,
                                 "self_damage": damage[0], "enemy_damage": damage[1], "observed_at": now,
                                 "diagnostic_only": True, "learning_reward": False}
                self.terminal_last = row
                self.event("terminal_recorded", terminal=self.terminal)
                if self.require_terminal_receipt:
                    self._enter_death_draining("local_observed_death")
                else:
                    self._idle()
                    self.phase = "terminal"
                return
            if (self.start_barrier is not None and self.start_barrier["state"] == "committed"
                    and self.start_barrier["first_enabled_observation_at"] is None):
                return  # genuine pre-commit row; observe it, never infer/relabel
            if self._model_script is self._script and self._model_script is not None:
                if (self.lock_recovery is None and self.phase == "opponent" and now < self._script.end
                        and own_lock_reason(row["slots"]) is not None):
                    self._start_lock_recovery(row, now, own_lock_reason(row["slots"]))
                if self._recovery_step(row, now):
                    return
                if now >= self._script.end:
                    if not self._recovery_inputs_paused:
                        self.runtime.pause_policy("frozen_model_horizon_tail")
                        self._model_script.pause("frozen_model_horizon_tail")
                        self._recovery_inputs_paused = True
                    state = "complete" if now >= self._script.tail_end else "draining"
                else:
                    state = "active"
            elif is_roll_counter(self._script):
                if (self.lock_recovery is None and self.phase == "opponent" and now < self._script.end
                        and own_lock_reason(row["slots"]) is not None):
                    self._start_lock_recovery(row, now, own_lock_reason(row["slots"]))
                if self.should_stop or self._recovery_step(row, now):
                    return
                request_id = f"{self.run_id}:{self.round_id}:{seq}:roll_counter"
                try:
                    result = self._script.execute(row, runtime=self.runtime,
                        evidence=self.input_quiet_evidence, clock=self.clock, request_id=request_id,
                        owner_permitted=not self.maintenance_active and not self._recovery_inputs_paused)
                except (ValueError, RuntimeError) as exc:
                    self.interrupt("roll_counter_execution:" + repr(exc))
                    return
                if result['submitted']:
                    self._start_first_submit(row, request_id)
                self.private_log(dict(event="roll_counter_decision", run_id=self.run_id,
                    round_id=self.round_id, observation_sequence=seq, observation_at=row["read_ended"],
                    result=result, exclude_from_policy_inputs=True))
                state = result['state']
            elif isinstance(self._script, ReactiveFrozenScript):
                if (self.lock_recovery is None and self.phase == "opponent" and now < self._script.end
                        and own_lock_reason(row["slots"]) is not None):
                    self._start_lock_recovery(row, now, own_lock_reason(row["slots"]))
                if self._recovery_step(row, now):
                    return
                self._diagnostic_stage("reactive_runtime_snapshot")
                reactive_runtime_state = self.runtime.snapshot()
                self._diagnostic_stage("reactive_step")
                action, state = self._script.step(now, row["slots"], reactive_runtime_state)
                if self._script.observation_fault is not None:
                    self.interrupt(self._script.observation_fault)
                    return
                if action is not None and not self._recovery_inputs_paused:
                    # Submit None as well: direction None releases prior WASD.
                    # Actual held/pending arbitration remains in InputRuntime.
                    request_id = f"{self.run_id}:{self.round_id}:{seq}:frozen"
                    self._start_first_submit(row, request_id)
                    self._diagnostic_stage("reactive_submit")
                    if not self._execution_observation_fresh(row):
                        return
                    if hasattr(action, "direction"):
                        direction, sprint, tactic = action.direction, action.sprint, action.tactic
                    else:
                        direction, sprint, tactic = action
                    self.runtime.submit(ActionRequest(request_id, direction=direction, sprint=sprint, tactic=tactic,
                        policy_version=self._script.policy_version))
                    # Script-only keys are deliberately outside ActionRequest
                    # and learner samples.  They still traverse the same
                    # runtime queue, lease, pending-key and stop paths.
                    script_key = getattr(action, "script_key", None)
                    if script_key is not None:
                        self.runtime.submit_script_key(ScriptKeyRequest(
                            request_id=f"{request_id}:script:{script_key}", key=script_key,
                            duration_s=getattr(action, "script_duration_s", None)))
            else:
                action, state = self._script.step(now)
                if action:
                    pending = self.runtime.snapshot()["pending"]
                    if "light" not in pending:
                        self._start_first_submit(row, f"{self.run_id}:{self.round_id}:{seq}:light")
                        if not self._execution_observation_fresh(row):
                            return
                        self.runtime.submit(ActionRequest(f"{self.run_id}:{self.round_id}:{seq}:light",
                                                          tactic=2, policy_version="frozen-script-v1"))
            if state == "draining":
                self.phase = "draining"
            elif state == "complete":
                if self.require_terminal_receipt:
                    if self.allow_time_limit:
                        self._enter_time_limit_draining("authorized_local_script_horizon")
                        return
                    self.interrupt("receipt_round_script_horizon_exhausted")
                    return
                self.terminal = {"kind": "trial_complete", "dead_slots": [], "observation_sequence": seq,
                                 "observed_at": now}
                self.event("terminal_recorded", terminal=self.terminal)
                self._idle()
                self.phase = "terminal"
        if self.phase == "waiting_death" and self._death_complete():
            self._begin_maintenance("prepare", self.pending_prepare_args or {})
        if self.phase in {"waiting_death", "preparing", "resetting", "cancelling"}:
            if now - self.maintenance_started >= self.maintenance_timeout_s:
                self.interrupt(f"{self.phase}_timeout")
        if self._pending_close is not None and self._model_script is None:
            self._advance_pending_close()
        elif not self.should_stop:
            self._remember_close_clear()

    def status(self, os_keys):
        state = self.runtime.snapshot()
        return {"schema": STATUS_SCHEMA, "run_id": self.run_id, "node_id": self.node_id,
                "round_id": self.round_id, "last_processed_seq": self.last_processed_seq,
                "phase": self.phase, "latest_observation": self.latest,
                "frozen_model_retired_life": (None if self._retired_model_life is None
                                              else self._retired_model_life.snapshot()),
                "start_protocol": "legacy" if self.start_barrier is None else "armed_commit_v2",
                "start_barrier": deepcopy(self.start_barrier),
                "runtime": state, "os_keys": list(os_keys),
                "require_terminal_receipt": self.require_terminal_receipt,
                "drain": self.drain_proof,
                "drain_proof_id": None if self.drain_proof is None else self.drain_proof["proof_id"],
                "final_receipt_id": self.final_receipt_id, "death_complete": self._death_complete(),
                "boundary_complete": self._receipt_boundary_complete(),
                "receipt_boundary_kind": None if self.terminal is None else self.terminal.get("kind"),
                "time_limit": deepcopy(self.time_limit_proof),
                "close_pending": deepcopy(self._pending_close),
                "close_handshake_version": "fresh_observation_receipt_v2",
                "final_quiet_pose_version": FINAL_QUIET_POSE_VERSION,
                "final_quiet_pose_ids": sorted(FINAL_QUIET_POSE_IDS),
                "inputs_disabled": state.get("enabled") is False,
                "maintenance_disabled": not self.maintenance_active,
                "latest_observation_sequence": None if self.latest is None else self.latest["sequence"],
                "maintenance_proof": self.maintenance_proof, "terminal": self.terminal,
                "opening_flame_spear_proof": self.opening_flame_spear_proof,
                "environment_version": ENVIRONMENT_VERSION,
                "frozen_model_identity": None if self.frozen_model_resources is None else {
                    "manifest_sha256": self.frozen_model_resources.manifest_sha256,
                    "equipment_sha256": self.frozen_model_resources.equipment_sha256,
                    "configuration_id": self.frozen_model_resources.equipment['configuration_id']},
                "attack_suppression_reason": (self.lock_recovery["wait_reason"] if self.lock_recovery else
                    "original_script_tail" if self._recovery_inputs_paused and self.phase == "draining" else None),
                "lock_recovery": None if self.lock_recovery is None else {key:self.lock_recovery[key]
                    for key in ("recovery_id", "started_at", "initial_sequence", "phase", "wait_reason")},
                "error": self.error, "updated_wall": time.time(), "updated_monotonic": self.clock()}


class FrozenOpponent:
    """Internal schedule: never serialize this object into status/observations."""

    def __init__(self, args, now):
        self.style = args.get("style", "passive")
        if self.style not in {"passive", "single_light", "continuous_light", "human335_v1"}:
            raise ValueError("unknown opponent style")
        self.rng = random.Random(args.get("seed", 0))
        self.delay = self._range(args.get("start_delay_range_s", [.2, .9]))
        self.interval = self._range(args.get("interval_range_s", [.7, 1.4]))
        self.blank = float(args.get("blank_probability", 0))
        duration = float(args.get("duration_s", 10))
        tail = float(args.get("tail_s", 1.5))
        if not 0 <= self.blank <= 1 or not 0 < duration <= 3600 or not 0 < tail <= min(10, duration):
            raise ValueError("invalid blank probability, duration or light-only observation tail")
        if not all(math.isfinite(v) for v in (self.blank, duration, tail)):
            raise ValueError("nonfinite opponent config")
        # duration_s is the total trial horizon, including its quiet light-only
        # observation tail. It is unrelated to death/reset readiness.
        self.end, self.tail_end = now + duration - tail, now + duration
        self.next_attack = now + self.rng.uniform(*self.delay)
        self.attempts = 0
        self.created_at = now

    def activate(self, now):
        shift = now - self.created_at
        self.end += shift
        self.tail_end += shift
        self.next_attack += shift
        self.created_at = now

    @staticmethod
    def _range(value):
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise ValueError("timing range must contain two values")
        low, high = map(float, value)
        if not math.isfinite(low) or not math.isfinite(high) or not 0 <= low <= high <= 60:
            raise ValueError("invalid timing range")
        return low, high

    def step(self, now):
        if now >= self.tail_end:
            return False, "complete"
        if now >= self.end:
            return False, "draining"
        if self.style in {"passive", "human335_v1"} or now < self.next_attack or (self.style == "single_light" and self.attempts):
            return False, "active"
        self.attempts += 1
        fire = self.rng.random() >= self.blank
        self.next_attack = now + self.rng.uniform(*self.interval)
        return fire, "active"


class ReactiveFrozenScript:
    """Finite worker adapter around the pure D/F opponent implementation.

    Only current local slots and current executor state reach ``act``. Private
    seeds/configuration are kept out of worker status and sampled observations.
    These styles and their distance defaults still need live calibration.
    """

    def __init__(self, args, now, frames):
        if frames is None:
            raise ValueError("reactive styles require startup --enable-reactive-opponents and verified frame data")
        from pvpbot2.frozen_opponents import (FrozenOpponent as ReactiveOpponent, FrozenOpponentConfig,
                                            StationaryLightRollStaminaConfig, STATIONARY_LIGHT_ROLL_STAMINA_STYLE, STAMINA_STYLES,
                                            DefenseRandomLightConfig, PressureR1FollowupConfig,
                                            PressureR1CommittedFollowupConfig, DEFENSE_STYLE,
                                            CloseMixedAttacksConfig, CLOSE_MIXED_ATTACKS_STYLE,
                                            CloseMixedReleaseFocusConfig, CLOSE_MIXED_RELEASE_FOCUS_STYLE,
                                            CloseMixedTimingFocusConfig, CLOSE_MIXED_TIMING_FOCUS_STYLE,
                                            CloseBackstepR1OnlyConfig, CLOSE_BACKSTEP_R1_ONLY_STYLE,
                                            CloseMixedHandsConfig, CLOSE_MIXED_HANDS_STYLE,
                                            CloseMixedHandsV2Config, CLOSE_MIXED_HANDS_V2_STYLE,
                                            CloseMixedHandsMobileConfig, CLOSE_MIXED_HANDS_MOBILE_STYLE,
                                            TwohandGreatswordMobileConfig, TWOHAND_GREATSWORD_MOBILE_STYLE,
                                            RandomMobileOpponentConfig, RANDOM_MOBILE_LIGHT_ROLL_STYLE,
                                            RandomMobileLightRollJumpConfig, RANDOM_MOBILE_LIGHT_ROLL_JUMP_STYLE,
                                            RandomMobileLightRollNoChaseConfig, RANDOM_MOBILE_LIGHT_ROLL_NO_CHASE_STYLE,
                                            RandomMobileRetreatRollConfig, RANDOM_MOBILE_RETREAT_ROLL_STYLE,
                                            StationaryR1FollowupConfig, PRESSURE_R1_FOLLOWUP_STYLE,
                                            StationaryR1FollowupMixedConfig, PRESSURE_R1_COMMITTED_FOLLOWUP_STYLE,
                                            StationaryR1FollowupReengageConfig, STATIONARY_R1_FOLLOWUP_STYLE,
                                            STATIONARY_R1_FOLLOWUP_MIXED_STYLE, STATIONARY_R1_FOLLOWUP_REENGAGE_STYLE)

        if any(key in args for key in ("start_delay_range_s", "interval_range_s", "blank_probability")):
            raise ValueError("reactive styles use frozen_config, not light-only timing/blank options")
        options = args.get("frozen_config", {})
        if not isinstance(options, dict):
            raise ValueError("frozen_config must be an object")
        options = dict(options)
        for key in ("light_animation_ids", "start_delay_s", "pressure_interval_s", "punish_interval_s",
                    "burst_interval_s", "pause_interval_s", "defense_interval_s", "stationary_phase_s",
                    "pursuit_phase_s", "inter_action_s", "roll_light_phase_s", "standing_animation_ids",
                    "recovery_stamina_fraction"):
            if isinstance(options.get(key), list):
                options[key] = tuple(options[key])
        self.style = args["style"]
        for key in ("initial_tactic_delay_s", "tactic_interval_s", "move_interval_s", "run_interval_s", "direction_weights"):
            if isinstance(options.get(key), list):
                options[key] = tuple(options[key])
        config_type = (RandomMobileRetreatRollConfig if self.style == RANDOM_MOBILE_RETREAT_ROLL_STYLE else
                       StationaryLightRollStaminaConfig if self.style in STAMINA_STYLES else
                       RandomMobileLightRollNoChaseConfig if self.style == RANDOM_MOBILE_LIGHT_ROLL_NO_CHASE_STYLE else
                       RandomMobileLightRollJumpConfig if self.style == RANDOM_MOBILE_LIGHT_ROLL_JUMP_STYLE else
                       RandomMobileOpponentConfig if self.style == RANDOM_MOBILE_LIGHT_ROLL_STYLE else
                       DefenseRandomLightConfig if self.style == DEFENSE_STYLE else
                       CloseBackstepR1OnlyConfig if self.style == CLOSE_BACKSTEP_R1_ONLY_STYLE else
                       CloseMixedHandsConfig if self.style == CLOSE_MIXED_HANDS_STYLE else
                       TwohandGreatswordMobileConfig if self.style == TWOHAND_GREATSWORD_MOBILE_STYLE else
                       CloseMixedHandsMobileConfig if self.style == CLOSE_MIXED_HANDS_MOBILE_STYLE else
                       CloseMixedHandsV2Config if self.style == CLOSE_MIXED_HANDS_V2_STYLE else
                       CloseMixedTimingFocusConfig if self.style == CLOSE_MIXED_TIMING_FOCUS_STYLE else
                       CloseMixedReleaseFocusConfig if self.style == CLOSE_MIXED_RELEASE_FOCUS_STYLE else
                       CloseMixedAttacksConfig if self.style == CLOSE_MIXED_ATTACKS_STYLE else
                       StationaryR1FollowupConfig if self.style == STATIONARY_R1_FOLLOWUP_STYLE else
                       StationaryR1FollowupMixedConfig if self.style == STATIONARY_R1_FOLLOWUP_MIXED_STYLE else
                       StationaryR1FollowupReengageConfig if self.style == STATIONARY_R1_FOLLOWUP_REENGAGE_STYLE else
                       PressureR1CommittedFollowupConfig if self.style == PRESSURE_R1_COMMITTED_FOLLOWUP_STYLE else
                       PressureR1FollowupConfig if self.style == PRESSURE_R1_FOLLOWUP_STYLE else
                       FrozenOpponentConfig)
        self._opponent = ReactiveOpponent(self.style, frames, config=config_type(**options))
        self.policy_version = self._opponent.version
        self.private_audit_written = False
        self._opponent.reset(args.get("seed", 0), now)
        # Reuse the existing finite trial/tail validation without changing the
        # legacy scripts or interpreting their timing parameters as D settings.
        horizon = FrozenOpponent({"style": "passive", "duration_s": args.get("duration_s", 10),
                                  "tail_s": args.get("tail_s", 1.5)}, now)
        self.end, self.tail_end = horizon.end, horizon.tail_end
        self.created_at = now

    def activate(self, now):
        shift = now - self.created_at
        self.end += shift
        self.tail_end += shift
        self._opponent.shift_schedule(shift)
        self.created_at = now

    def private_metadata(self):
        return self._opponent.private_metadata()

    @property
    def observation_fault(self):
        return self._opponent.observation_fault

    def finalize_private_audit(self, now):
        self._opponent.finalize_private_audit(now)

    def step(self, now, slots, runtime_snapshot):
        if now >= self.tail_end:
            return None, "complete"
        if now >= self.end:
            # End movement as well as new attacks; already scheduled light key
            # releases finish normally while the worker keeps recording HP.
            return (0, 2 if "space" in runtime_snapshot.get("held", []) else 0, 0), "draining"
        return self._opponent.act(slots, now, runtime_snapshot), "active"


class _FrozenTiming:
    """Keep high-resolution waits local to the worker. No clock or gate changes."""
    def __init__(self, enabled, *, timer_only=False):
        self.enabled = enabled and os.name == 'nt'
        self.timer_only = timer_only
        self.timer = None
        self.priority = None
        self.report = dict(enabled=self.enabled, guards_changed=False)

    def start(self):
        if not self.enabled:
            return
        import ctypes
        if not self.timer_only:
            from pvpbot2.process_scheduling import TrainerPriority
            self.priority = TrainerPriority('above_normal')
            self.report['priority'] = self.priority.apply()
        else:
            self.report['timer_only'] = True
        timer = ctypes.WinDLL('winmm')
        self.report['begin_ms_1'] = int(timer.timeBeginPeriod(1))
        if self.report['begin_ms_1'] == 0:
            self.timer = timer

    def close(self):
        try:
            if self.timer is not None:
                self.report['end_ms_1'] = int(self.timer.timeEndPeriod(1))
                self.timer = None
        finally:
            if self.priority is not None:
                self.priority.restore()
                self.priority = None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--node-id", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--command-file")
    parser.add_argument("--status-file")
    parser.add_argument("--live-status-pair", action="store_true")
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--hp-micro-source", choices=("thread", "process"), default="thread",
                        help="Explicit local HP reader source; both retain the 5ms period and 20ms gap guard")
    parser.add_argument("--enable-reactive-opponents", action="store_true",
                        help="preload verified frame data before sampling; enable pressure/pressure_r1_followup/pressure_r1_followup_committed/stationary_r1_followup/stationary_r1_followup_reengage/stationary_light_spam_v1/spacing_punish/spacing_punish_v2/delay_mix/defense_random_light/random_mobile_light_roll_v1/random_mobile_light_roll_jump_v1/random_mobile_light_roll_no_chase_v1/roll_counter_v1/roll_counter_no_facing_v1 (not live calibrated)")
    parser.add_argument("--frozen-model-manifest")
    parser.add_argument("--frozen-model-manifest-sha256")
    parser.add_argument("--frozen-model-equipment")
    parser.add_argument("--frozen-model-equipment-sha256")
    parser.add_argument("--alternate-frozen-manifest", nargs=2, metavar=("PATH", "SHA256"))
    parser.add_argument("--max-seconds", type=float, default=3600)
    parser.add_argument("--maintenance-timeout", type=float, default=45)
    parser.add_argument("--allow-no-lease", action="store_true")
    parser.add_argument("--human-controlled", action="store_true")
    parser.add_argument("--human-demonstration", action="store_true")
    args = parser.parse_args()
    if not 0 < args.max_seconds <= 86400 or not 0 < args.maintenance_timeout <= 120:
        parser.error("finite worker and maintenance timeouts are required")
    model_options = (args.frozen_model_manifest, args.frozen_model_manifest_sha256,
                     args.frozen_model_equipment, args.frozen_model_equipment_sha256)
    if any(model_options) and not all(model_options):
        parser.error("all four frozen model artifact/path SHA arguments are required together")
    if args.alternate_frozen_manifest and not all(model_options):
        parser.error("an alternate frozen manifest requires a primary frozen opponent")
    if args.human_demonstration and not args.human_controlled:
        parser.error('human demonstrations require a human-controlled partner')
    if args.human_controlled and any(model_options):
        parser.error('human-controlled partner cannot also have a frozen policy')
    reactive_frames = None
    frozen_model_resources = None
    if args.enable_reactive_opponents or all(model_options):
        # Legacy A/P0 deployments keep working without these optional files.
        # Import and hash/parse before any sampler, lease ownership or input IO.
        from pvpbot2.frame_data import FrameData
        from pvpbot2 import frozen_opponents
        from pvpbot2.roll_counter_worker import RollCounterScript  # pure, before ownership
        if set(frozen_opponents.STYLES) != REACTIVE_STYLES:
            raise RuntimeError("worker/pure opponent style versions do not match")
        reactive_frames = FrameData.load()
    if all(model_options):
        from pvpbot2.frozen_worker_model import FrozenModelResources
        frozen_model_resources = FrozenModelResources.load(ROOT, reactive_frames, node_id=args.node_id,
            manifest_path=args.frozen_model_manifest, manifest_sha256=args.frozen_model_manifest_sha256,
            equipment_path=args.frozen_model_equipment, equipment_sha256=args.frozen_model_equipment_sha256)
        if args.alternate_frozen_manifest:
            from pvpbot2.full_opponent_resources import FrozenSelfplayPair
            path, digest = args.alternate_frozen_manifest
            alternate = FrozenModelResources.load(ROOT, reactive_frames, node_id=args.node_id,
                manifest_path=path, manifest_sha256=digest, equipment_path=args.frozen_model_equipment,
                equipment_sha256=args.frozen_model_equipment_sha256)
            frozen_model_resources = FrozenSelfplayPair(frozen_model_resources, alternate)
    from pvpbot2.input_runtime import InputRuntime, LegacyInputBackend
    from pvpbot2.async_command_reader import AsyncCommandReader, CommandReadError
    from pvpbot2.live_io import LiveSampler, GameRecorder
    from pvpbot2.maintenance_input import MaintenanceInputAudit
    from pvpbot2.maintenance_resources import MaintenanceResources
    from pvpbot2.gc_boundary import GCBoundary
    from pvpbot.control.control_lease import ControlLease, ControlLeaseReadGuard
    from pvpbot.control.hard_rules import HardRuleController
    from pvpbot.memory.elden_ring import EldenRingMemoryReader
    import win32api

    output = (ROOT / args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    human_journal = None
    if args.human_controlled:
        from pvpbot2.human_capture import PartnerHumanJournal, reject_automated_request, cue
        if args.capture or args.human_demonstration:
            human_journal = PartnerHumanJournal(output / 'human_inputs.jsonl')
    human_phase = None
    command_path = (ROOT / args.command_file).resolve() if args.command_file else output / "command.json"
    status_path = (ROOT / args.status_file).resolve() if args.status_file else output / "status.json"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    if (output / "worker_started.json").exists():
        raise RuntimeError("new worker requires a new output directory; old evidence is retained")
    if frozen_model_resources is not None:
        atomic_json(output / "frozen_model_startup.json", frozen_model_resources.public_metadata())
    lease = ControlLease.from_environment()
    if lease is None and not args.allow_no_lease:
        raise RuntimeError("worker requires server/local control lease; explicit --allow-no-lease is P0 only")
    lease_guard = None if lease is None else ControlLeaseReadGuard(lease)
    atomic_json(output / "worker_started.json", {"run_id": args.run_id, "node_id": args.node_id,
                                                "pid": os.getpid(), "started_wall": time.time(),
                                                "reactive_opponents_enabled": reactive_frames is not None,
                                                "frame_data_version": None if reactive_frames is None else reactive_frames.version})
    events = WorkerEventLog(output / "events.jsonl", max_records=1024, max_bytes=8*1024*1024,
                           flush_interval_s=.1,
                           on_error=lambda reason: runtime.request_stop("event_log_writer:" + reason)
                           if owned and not events.shutting_down else None)
    input_events = WorkerEventLog(output / "input_events.jsonl", max_records=1024,
                                 max_bytes=8*1024*1024, flush_interval_s=.1, allow_nan=True,
                                 on_error=lambda reason: runtime.request_stop("input_event_writer:" + reason)
                                 if owned and not input_events.shutting_down else None)
    private_events = WorkerEventLog(output / "opponent_private.jsonl", max_records=2048,
                                   max_bytes=16*1024*1024, flush_interval_s=.1,
                                   on_error=lambda reason: runtime.request_stop("private_log_writer:" + reason)
                                   if owned and not private_events.shutting_down else None)
    journals = (("event_writer", events), ("input_event_writer", input_events),
                ("private_event_writer", private_events))
    audit_queue = queue.SimpleQueue()
    done_queue = queue.SimpleQueue()
    holder_lock = threading.RLock()
    holder = {"controller": None, "thread": None, "cancel": threading.Event()}
    def cancel_maintenance():
        with holder_lock:
            holder["cancel"].set()
            if holder["controller"] is not None:
                holder["controller"].input.disable_inputs()
    full_peer = bool(getattr(frozen_model_resources, 'full_tactics', False))
    runtime = InputRuntime(LegacyInputBackend.from_toml(ROOT / "configs/actions/base_actions.toml"),
                           heartbeat_timeout_s=.3, lease_status=None if lease_guard is None else lease_guard.status,
                           emergency_release=cancel_maintenance,
                           full_tactics=full_peer, retap_gap_s=.020 if full_peer else .010,
                           resource_tactics=bool(full_peer and frozen_model_resources.adapter.backend.full_tactic_manager.resource_tactics))
    def input_snapshot():
        state = runtime.snapshot(include_timing=True) if full_peer else runtime.snapshot()
        with holder_lock:
            control = holder["controller"]
            state["maintenance_held"] = [] if control is None else sorted(control.input.held_snapshot)
            state["control_owner"] = ("maintenance" if control is not None and control.input.inputs_permitted
                                      else "policy" if state["enabled"] else "none")
        if args.human_controlled and state['control_owner'] == 'policy':
            state['control_owner'] = 'human'
        if human_journal is not None:
            state['human_os_held'] = human_journal.snapshot()
            state['human_capture_phase'] = human_journal.phase
            state['human_round'] = human_journal.round
            state['human_input_events_are_authoritative'] = True
        return state
    def stress_reset_active(mode):
        if mode != 'opponent' or not full_peer:
            return False
        adapter = frozen_model_resources.adapter
        rule = getattr(adapter, 'rule', None)
        return bool(getattr(rule, 'use_combat_view', False)
                    and rule.config.get('version') == 'mirror-stationary-reset-v1')
    def execution_pending():
        mode = sampler.mode
        if mode != 'combat' and not stress_reset_active(mode):
            return False
        state=input_snapshot()
        return bool(state['enabled'] and not state['fault_reason'] and state['control_owner']=='policy'
                    and (state.get('guard_reset_light') is not None
                         or (mode == 'combat' and state.get('stop_light_pending') is not None)))
    def execution_observer(row):
        available=row['mode']=='combat' and row['input']['control_owner']=='policy'
        if stress_reset_active(row['mode']):
            state = row['input']
            available = bool(sampler.mode == 'opponent' and state['enabled']
                             and state['control_owner'] == 'policy' and not state['fault_reason']
                             and not state.get('maintenance_held') and not row.get('external_gap'))
        runtime.observe_guard_reset_source(row,control_available=available,consume_result=False)
        runtime.observe_stop_light_observation(row,control_available=available)
    if full_peer:
        frozen_model_resources.bind_runtime(runtime, private_events)
    sampler = LiveSampler(output, input_snapshot=input_snapshot, hp_micro_source=args.hp_micro_source,
        **(dict(period_s=1/30,max_gap_s=.05,execution_pending=execution_pending,
                execution_observer=execution_observer,
                execution_failure=lambda reason:runtime.request_stop('execution_observer:'+str(reason))) if full_peer else
           dict(period_s=1/30, max_gap_s=.05, human_recording_wakeups=True) if args.human_controlled else {}))
    video = GameRecorder(output, sampler) if args.capture else None
    if args.human_controlled:
        runtime.submit = reject_automated_request
        if video:
            video.fps = 30.
    maintenance_resources = None
    command_reader = AsyncCommandReader(command_path, stop_paths=(output / "STOP", ROOT / "runs/STOP"))

    def launch_maintenance(mode, options, seq, round_id):
        with holder_lock:
            if holder["thread"] is not None and holder["thread"].is_alive():
                raise RuntimeError("maintenance thread overlap")
            cancellation = threading.Event()
            holder["cancel"] = cancellation
        def work():
            control = maintenance_resources.controller
            job = None
            result = {"success": False}
            range_proof = {}
            focus_completed = None
            try:
                # Heavy reader/controller construction finished before sampler
                # and input start. Only this one job may use those resources.
                def maintenance_focus(**options):
                    nonlocal focus_completed
                    proof=focus_paused_window(runtime,cancelled=cancellation.is_set,
                        maintenance_input=control.input,
                        event=lambda row:audit_queue.put({**row,"source":"maintenance",
                            "command_seq":seq,"round_id":round_id}),**options)
                    focus_completed=proof['completed_at']
                    return proof['hwnd']
                job = maintenance_resources.begin(mode=mode, command_seq=seq,
                    round_id=round_id, cancellation=cancellation, focus=maintenance_focus,
                    max_movement_s=options.get("max_movement_s", 12),
                    max_movement_steps=options.get("max_movement_steps", 11),
                    deadline=options.get("deadline") if mode == "relock" else None,
                    expected_identities=options.get("expected_identities") if mode == "relock" else None)
                with holder_lock:
                    if cancellation.is_set() or runtime.fault_reason:
                        raise RuntimeError("maintenance_cancelled_before_input")
                    control.input.enable_inputs()
                began = time.perf_counter()
                if mode == "opening_flame_spear":
                    from pvpbot2.opening_flame_spear import run_opening
                    from pynput.keyboard import Key
                    maintenance_focus(move_cursor=True, settle_s=.05)
                    def opening_check():
                        maintenance_resources.check_job(job)
                        if cancellation.is_set() or runtime.fault_reason:
                            raise RuntimeError("opening_maintenance_cancelled_or_fault")
                    result = run_opening(
                        read_next=lambda sequence, timeout: sampler.wait_next(sequence, timeout=timeout),
                        tap=lambda: control.input.tap_key(Key.right, hold_s=.04),
                        release=control.input.release_all, check=opening_check,
                        expected_identities=options["expected_identities"])
                elif mode == "prepare" and options.get("reset_only") is True:
                    maintenance_focus(move_cursor=True,settle_s=.05)
                    pair = control.read_pair()
                    observed = {"slots": [pair.self_state.to_dict(),pair.enemy_state.to_dict()]}
                    if not pair_valid(observed) or death_slots(observed,include_internal=True):
                        raise RuntimeError("reset_prepare_pair_invalid")
                    result = dict(success=True,reset_only=True,valid_pair=True,
                                  death_animations_clear=True,correct_lock=correctly_locked(observed))
                elif mode in {"prepare", "relock"}:
                    # Same-life maintenance may make bounded W/A scanner
                    # movements; it does not refresh HP or reset private RNG.
                    movement = job.movement
                    audit_queue.put({"source": "maintenance", "operation": "focus_and_relock_begin",
                                     "monotonic": began, "command_seq": seq})
                    if mode == "relock":
                        run_relock_range_recovery(control=control, resources=maintenance_resources,
                            job=job, cancellation=cancellation, runtime=runtime,
                            deadline=options.get("deadline"), proof=range_proof,
                            event=lambda row: audit_queue.put({**row, "source": "maintenance",
                                "command_seq": seq, "round_id": round_id,
                                "recovery_id": options.get("recovery_id")}))
                        maintenance_resources.check_job(job)
                    relock = control.acquire_correct_lock(attempts=int(options.get("relock_attempts", 12)),
                                                          settle_s=.1, lock_stable_s=.15)
                    pair = control.read_pair()
                    observed = {"slots": [pair.self_state.to_dict(), pair.enemy_state.to_dict()]}
                    if not relock.success or not correctly_locked(observed):
                        raise RuntimeError("prepare_pair_or_correct_lock_not_proved")
                    result = {"success": True, "correct_lock": True, "valid_pair": True,
                              "death_animations_clear": not any(DEATH_ANIMATION in
                                  (s.get("animation_a"), s.get("animation_b")) for s in observed["slots"]),
                              "attempts": relock.attempts, "attempt_log": list(relock.attempt_log),
                              "pair": observed["slots"], "movement": movement}
                    if not result["death_animations_clear"]:
                        raise RuntimeError("death_animation_reappeared_during_prepare")
                    if mode == "prepare" and "training_spacing_m" in options:
                        def read_spacing_pair():
                            pair = control.read_pair()
                            return {"slots": [pair.self_state.to_dict(), pair.enemy_state.to_dict()]}
                        def check_spacing_owner():
                            maintenance_resources.check_job(job)
                            if cancellation.is_set() or runtime.fault_reason:
                                raise RuntimeError("peer_training_spacing_cancelled")
                        result["training_spacing"] = walk_training_spacing(options["training_spacing_m"],
                            read=read_spacing_pair, check=check_spacing_owner,
                            press=lambda direction: control.input._press_keyboard(direction, direction),
                            release=control.input.release_all, wait=cancellation.wait)

                else:
                    pair = control.read_pair()
                    observed = {"slots": [pair.self_state.to_dict(), pair.enemy_state.to_dict()]}
                    if (not pair_valid(observed) or
                            (not correctly_locked(observed) and options.get("allow_unlocked_reset") is not True)) or any(DEATH_ANIMATION in
                            (s.get("animation_a"), s.get("animation_b")) for s in observed["slots"]):
                        raise RuntimeError("reset_started_without_valid_locked_clear_pair")
                    steps = control.use_reset_items(slots=(1, 2, 3), post_item_s=0.0)
                    if steps != ("E+1", "E+2", "E+3"):
                        raise RuntimeError("reset_item_cycles_incomplete")
                    result = {"success": True, "item_steps": list(steps), "own_e3_cycle_complete": True,
                              "own_e3_animation_id": 50180, "barrier_id": options["barrier_id"],
                              "proof_id": f"{args.run_id}:{round_id}:{args.node_id}:{seq}:e3"}
                if focus_completed is None:raise RuntimeError('maintenance_focus_completion_missing')
                # Sampling/main thread continues heartbeats while this worker
                # waits for a truly new post-focus read, never a cached row.
                fresh_deadline=time.perf_counter()+.35
                sequence=-1
                while True:
                    if cancellation.is_set() or runtime.fault_reason:raise RuntimeError('maintenance_cancelled')
                    remaining=fresh_deadline-time.perf_counter()
                    if remaining<=0:raise RuntimeError('post_focus_baseline_timeout')
                    fresh=sampler.wait_next(sequence,timeout=min(.25,remaining));sequence=fresh['sequence']
                    reasons=post_focus_reasons(fresh,completed_at=focus_completed,now=time.perf_counter())
                    if not reasons:break
                    audit_queue.put(dict(event='startup_focus_row_skipped',source='maintenance',
                        command_seq=seq,round_id=round_id,sequence=sequence,reasons=reasons,trainable=False))
                result.update(started_monotonic=began, completed_monotonic=time.perf_counter(),
                              focus_completed_at=focus_completed,post_focus_sample_sequence=sequence)
            except BaseException as exc:
                result = {"success": False, "error": repr(exc), "cancelled": cancellation.is_set()}
            finally:
                if job is not None:
                    for row in maintenance_resources.finish(job):
                        audit_queue.put({**row, "command_seq": seq, "round_id": round_id})
                if mode == 'opening_flame_spear':
                    result['inputs_released'] = (not control.input.inputs_permitted
                        and not control.input.held_snapshot and not runtime.snapshot().get('held')
                        and not runtime.snapshot().get('pending'))
                if mode == 'relock':
                    result['recovery_id']=options.get('recovery_id')
                    result['range_recovery']=range_proof
                done_queue.put((seq, mode, result))
        thread = threading.Thread(target=work, name="game_worker_maintenance", daemon=True)
        with holder_lock:
            holder["thread"] = thread
        thread.start()

    def log(payload):
        events(payload)
    private_log = private_events
    core = WorkerCore(run_id=args.run_id, node_id=args.node_id, runtime=runtime,
                      launch_maintenance=launch_maintenance, cancel_maintenance=cancel_maintenance,
                      log=log, private_log=private_log, maintenance_timeout_s=args.maintenance_timeout,
                      reactive_frames=reactive_frames, frozen_model_resources=frozen_model_resources,
                      human_controlled=args.human_controlled)
    from pvpbot2.stage_timing import StageTiming
    main_timing = StageTiming("worker_main", max_events=64)
    core._diagnostic_timing = main_timing
    core.observation_failure = None
    core.execution_freshness_failure = None
    status_writer = LiveStatusWriter() if args.live_status_pair else StatusFileWriter()
    status_publisher = AsyncStatusPublisher(status_path, event=core.event, write=status_writer)
    def status_with_lease(held_keys, *, timing=None):
        if timing is not None:
            timing.enter("status_core")
        result = core.status(held_keys)
        if timing is not None:
            timing.enter("status_lease_diagnostics")
        result["control_lease"] = None if lease_guard is None else lease_guard.snapshot()
        if timing is not None:
            timing.enter("status_journal_diagnostics")
        result["event_writer"] = events.snapshot()
        result["input_event_writer"] = input_events.snapshot()
        return result
    keys = {"w":0x57,"a":0x41,"s":0x53,"d":0x44,"space":0x20,"light":1,"guard":2,"heavy":0x25,
            "skill":0x27,"e":0x45,"q":0x51,"f":0x46,"shift":0x10,"r":0x52,"1":0x31,"2":0x32,"3":0x33,"4":0x34}
    def os_keys():
        return [name for name, vk in keys.items() if win32api.GetAsyncKeyState(vk) & 0x8000]
    def input_quiet_evidence():
        with holder_lock:
            thread, controller = holder.get("thread"), holder.get("controller")
            joined = thread is None or (holder.get("joined_thread") is thread and not thread.is_alive())
        maintenance_quiet = (controller is None or (controller.input.inputs_permitted is False
                                                    and not controller.input.held_snapshot))
        keys_down = os_keys()
        return dict(maintenance_thread_joined=joined, maintenance_inputs_disabled=maintenance_quiet,
                    os_keys_verified=True, os_keys=keys_down, checked_at=time.perf_counter())
    core.input_quiet_evidence = input_quiet_evidence
    def flush_inputs():
        flush_input_audit(runtime, audit_queue, input_events)
    owned = False
    exit_error = None
    fault_diagnostics = None
    # Observe automatic GC without changing its enabled state or collecting.
    # Removal in the outer cleanup finally also covers failed device cleanup.
    gc_observer = GCBoundary(disable_automatic=False, max_events=512)
    original_switch = sys.getswitchinterval()
    # With competing Python threads the interpreter handoff itself may wait
    # for a coarse Windows timer tick. Human capture needs timely wakeups but
    # no extra CPU priority over the player's game.
    fast_sampler = full_peer or args.human_controlled
    worker_switch = min(original_switch, .001) if fast_sampler else original_switch
    frozen_timing = _FrozenTiming(fast_sampler, timer_only=args.human_controlled)
    gc_observer.__enter__()
    try:
        frozen_timing.start()
        if worker_switch != original_switch:
            sys.setswitchinterval(worker_switch)
        if human_journal is not None:
            human_journal.start()
        events.writer.start()
        input_events.writer.start()
        private_events.writer.start()
        if args.live_status_pair:
            status_writer.start(output)
        status_publisher.start()
        command_reader.start()
        # Cold Win32 reader initialization and first scan precede input ownership.
        # Do not consume the initial command here; Core still owns validation.
        with command_reader.condition:
            command_reader.condition.wait_for(
                lambda: command_reader.completed_at is not None or command_reader.stop_requested or command_reader.error,
                timeout=.5)
            command_reader._check_locked()
        maintenance_resources = MaintenanceResources(
            lambda: EldenRingMemoryReader(trusted_initial_full_slots=()),
            HardRuleController, MaintenanceInputAudit,
            event=lambda row: audit_queue.put({"source": "maintenance_resources",
                "run_id": args.run_id, "node_id": args.node_id, **row}))
        with holder_lock:
            holder["controller"] = maintenance_resources.controller
        flush_inputs()
        sampler.start()
        if video:
            video.start()  # GIL-heavy imports/capture initialization precede input ownership
        row = sampler.wait_next(sampler.latest["sequence"])
        if not pair_valid(row):
            raise RuntimeError("initial_pair_invalid")
        runtime.start()
        owned = True
        runtime.pause_policy("initial_idle")
        began = time.perf_counter()
        # Establish a new post-initialization timeline; no training is active.
        row = sampler.wait_next(row["sequence"])
        while True:
            if human_journal is not None:
                human_journal.check()
                human_journal.latest_sample = row['sequence']
            main_timing.begin_cycle(row["sequence"])
            main_timing.enter("loop_stop_checks")
            events.writer.check()
            input_events.writer.check()
            private_events.writer.check()
            status_publisher.check()
            if win32api.GetAsyncKeyState(0x79) & 0x8000:
                core.interrupt("stop_file_or_F10")
            if time.perf_counter() - began >= args.max_seconds:
                core.interrupt("worker_time_limit")
            main_timing.enter("command_poll")
            commands = []
            armed_command_read = core.phase == "armed" and not core.should_stop
            if not core.should_stop:
                try:
                    mailbox = command_reader.take(read_after=row["read_ended"] if armed_command_read else None,
                                                  wait_s=.025 if armed_command_read else 0.,
                                                  stop_predicate=lambda c: command_is_priority_stop(core, c))
                    commands = mailbox["commands"]
                    if mailbox["stop_requested"]:
                        core.interrupt("stop_file_or_F10")
                    else:
                        command_stop_priority(core, commands)
                except CommandReadError as exc:
                    core.interrupt(str(exc))
            main_timing.enter("sample_dispatch")
            if armed_command_read and not core.should_stop:
                # The completed read began after this original acquired row.
                # Commit before consuming it, with the existing 75ms/5s gates.
                handle_command_batch(core, commands)
            core.on_sample(row)
            main_timing.enter("maintenance_callbacks")
            while not done_queue.empty():
                completed = done_queue.get()
                required_sequence=completed[2].get('post_focus_sample_sequence')
                if (not core.should_stop and completed[2].get('success') is True
                        and required_sequence is not None
                        and (core.latest is None or core.latest['sequence']<required_sequence)):
                    # Worker saw this fresh row; the fixed-clock main loop must
                    # consume it too before any command can start a new script.
                    done_queue.put(completed)
                    break
                # done is published as the thread's last operation. Join before
                # accepting a command that may launch its successor.
                thread = holder["thread"]
                if thread is not None:
                    thread.join(timeout=.1)
                    if thread.is_alive():
                        raise RuntimeError("completed_maintenance_thread_did_not_exit")
                    holder["joined_thread"] = thread
                core.maintenance_finished(*completed)
            main_timing.enter("command_handle")
            if not core.should_stop and not armed_command_read:
                handle_command_batch(core, commands)
            sampler.mode = core.phase
            if args.human_controlled:
                new_phase = 'human_combat' if core.phase == 'opponent' else core.phase
                if new_phase != human_phase:
                    if new_phase == 'human_combat':
                        cue(True)
                    elif human_phase == 'human_combat':
                        cue(False)
                human_phase = new_phase
                if human_journal is not None:
                    human_journal.phase = new_phase
                    human_journal.round = core.round_id
            main_timing.enter("input_event_flush")
            flush_inputs()
            main_timing.enter("status_snapshot")
            status_payload = status_with_lease(os_keys(), timing=main_timing)
            main_timing.enter("status_publish")
            status_publisher.publish(status_payload)
            if core.should_stop:
                main_timing.end_cycle(error=core.error)
                break
            main_timing.enter("wait_next")
            row = sampler.wait_next(row["sequence"], timeout=.25)
            main_timing.end_cycle()
    except BaseException as exc:
        exit_error = repr(exc)
        # The faulted stage ends here. Closing logs and releasing control can
        # take longer and must not inflate the original stage duration.
        main_timing.end_cycle(error=exit_error)
        events.begin_shutdown()
        input_events.begin_shutdown()
        private_events.begin_shutdown()
        # No IO/locks here: active sampling stages remain readable even when a
        # writer is blocked. A foreign thread's live CPU delta stays unknown.
        try:
            fault_diagnostics = dict(at=time.perf_counter(), error=exit_error,
                samplers=sampler.diagnostics_snapshot(), gc=gc_observer.snapshot(),
                event_writer=events.snapshot(), input_event_writer=input_events.snapshot())
        except Exception as diagnostic_error:
            fault_diagnostics = dict(error=exit_error, diagnostic_error=repr(diagnostic_error))
        if owned:
            core.interrupt(exit_error)
        else:
            core.error, core.phase = exit_error, "startup_failed"
    finally:
        events.begin_shutdown()
        input_events.begin_shutdown()
        private_events.begin_shutdown()
        try:
            command_reader.stop_accepting()
            if owned:
                runtime.request_stop(core.error or "worker_stop")
                thread = holder["thread"]
                if thread is not None:
                    thread.join(timeout=6)
                if thread is not None and thread.is_alive():
                    core.error = "maintenance_thread_failed_to_stop_mutex_retained"
                    exit_error = core.error
                    # Do not release ownership while a legacy finally may still send key-up.
                else:
                    try:
                        with holder_lock:
                            final_controller = holder["controller"]
                        core.finalize_stopped_maintenance(thread=thread, controller=final_controller,
                                                          os_keys=os_keys())
                        maintenance_resources.close(thread=thread)
                    except Exception as exc:
                        core.error = "maintenance_shutdown_release_unproved:" + repr(exc)
                        exit_error = core.error
                        # Do not turn an unproved final state into a release claim.
                    else:
                        runtime.close(core.error or "worker_stop")
                flush_inputs()
            elif maintenance_resources is not None:
                # Startup failed before ownership: close read handles only. This
                # must never send key-up into another input owner's session.
                maintenance_resources.close(thread=holder["thread"])
                flush_inputs()
            reader_shutdown = command_reader.close(timeout=.1)
            if not reader_shutdown["closed"]:
                detail = "command_reader_shutdown_timeout_no_input_callbacks"
                core.error = detail if not core.error else core.error + ";" + detail
                exit_error = core.error
            if video:
                video.close()
            if human_journal is not None:
                human_journal.close()
                atomic_json(output / 'human_capture_result.json', dict(
                    human_side='partner', input_events=human_journal.count,
                    journal_error=human_journal.error, rounds=core.round_id,
                    sample_file='samples.jsonl', input_file='human_inputs.jsonl',
                    automated_combat_requests_allowed=False, PPO_updates=0,
                    raw_capture_is_not_imitation_labels=True))
            try:
                sampler.close()
            except Exception as exc:
                # Input cleanup above remains valid, but incomplete audit logs
                # must not suppress the final result or look like a clean run.
                detail = "sampler_shutdown_failed:" + repr(exc)
                core.error = detail if not core.error else core.error + ";" + detail
                exit_error = core.error
            if core.phase not in {"external_interrupt", "startup_failed"}:
                core.phase = "stopped"
            final = status_with_lease(os_keys() if owned else [])
            final.update(video_error=None if video is None else video.error, samples=sampler.rows,
                         worker_exit_error=exit_error, os_keys_verified=owned,
                         command_reader=command_reader.snapshot())
            # Seal/join the sole asynchronous IO owner before publishing a final
            # status. All inputs are already disabled; no stale in-flight write
            # may overwrite the final receipt or stopped/error snapshot.
            try:
                status_publisher.close(timeout=2.)
            except (OSError, StatusPublicationError) as exc:
                final["status_publication_error"] = repr(exc)
                core.event("final_status_publication_failed", error=repr(exc), path=str(status_path))
            final["status_publisher"] = status_publisher.snapshot()
            for name, log_writer in journals:
                try:
                    log_writer.writer.close(timeout=2.)
                except LineWriterError as exc:
                    detail = name + "_shutdown_failed:" + repr(exc)
                    core.error = detail if not core.error else core.error + ";" + detail
                    exit_error = core.error
                    final.update(error=core.error, worker_exit_error=exit_error)
                final[name] = log_writer.snapshot()
            # No callbacks after sealing the event stream. Publish the final
            # drain/error watermarks directly, then retain them in result.json.
            try:
                if not status_publisher.snapshot()["writer_alive"]:
                    if args.live_status_pair and status_writer.slots.serial:
                        # The sole writer has joined and inputs are disabled.
                        # Let the monitor observe shutdown on the same channel.
                        try:
                            status_writer(status_path, json.dumps(final, ensure_ascii=False, allow_nan=False))
                        except (OSError, ValueError) as exc:
                            final["status_publication_error"] = repr(exc)
                    atomic_json(status_path, final)
                else:
                    final["status_publication_error"] = "writer_not_joined;see_result_json"
            except OSError as exc:
                final["status_publication_error"] = repr(exc)
            atomic_json(output / "result.json", final)
        finally:
            # Also seal/drain if unrelated device cleanup or publication failed.
            # Already closed writers return immediately; sticky failures are in diagnostics.
            for name, log_writer in journals:
                try:
                    log_writer.writer.close(timeout=2.)
                except LineWriterError as exc:
                    exit_error = exit_error or name + "_shutdown_failed:" + repr(exc)
            if args.live_status_pair and not status_publisher.snapshot()["writer_alive"]:
                status_writer.slots.close()
            command_reader.close(timeout=.1)
            # Diagnostics never perform IO during a live loop. Restore/remove
            # only our GC callback, even if a device cleanup raised above.
            gc_observer.__exit__(None, None, None)
            if worker_switch != original_switch:
                sys.setswitchinterval(original_switch)
            frozen_timing.close()
            main_timing.end_cycle(error=exit_error)
            diagnostics = dict(schema="worker_sampling_diagnostics_v1",
                process_scheduling=frozen_timing.report,
                interpreter_switch_s=dict(original=original_switch,requested=worker_switch,
                                           restored=sys.getswitchinterval()),
                observation_failure=core.observation_failure,
                execution_freshness_failure=core.execution_freshness_failure,
                main_loop=main_timing.snapshot(),
                command_reader=command_reader.snapshot(),
                status_publisher=status_publisher.snapshot(),
                event_writer=events.snapshot(),
                input_event_writer=input_events.snapshot(),
                run_id=args.run_id, node_id=args.node_id,
                automatic_gc_changed=False, fault=fault_diagnostics,
                stopped=sampler.diagnostics_snapshot(), gc=gc_observer.snapshot(),
                phase=core.phase, worker_exit_error=exit_error)
            (output / "worker_diagnostics.json").write_text(
                json.dumps(diagnostics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if core.error or exit_error:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
