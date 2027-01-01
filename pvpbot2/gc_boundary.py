"""Opt-in cyclic-GC scheduling and bounded, in-memory timing evidence.

Import performs no GC operation. Enter on the main thread BEFORE device start;
leave only AFTER devices are stopped. This context cannot verify physical input
state: closed_collect requires the lifecycle owner to attest inputs_paused=True.
Reference counting is unaffected. GC timings are observations, not a diagnosis
of any previously observed game-sampling stall.
"""
from __future__ import annotations

from collections import deque
import gc
import threading
import time


class GCBoundary:
    def __init__(self, *, disable_automatic=True, max_events=512):
        if not isinstance(disable_automatic, bool):
            raise ValueError("disable_automatic must be boolean")
        if type(max_events) is not int or not 2 <= max_events <= 100000:
            raise ValueError("max_events must be an integer in [2, 100000]")
        self.disable_automatic = disable_automatic
        self.max_events = max_events
        self._events = deque(maxlen=max_events)
        self._manual_events = deque(maxlen=max_events)
        self._callback = self._on_gc  # Stable identity; remove only this callback.
        self._active = self._entered = False
        self.original_enabled = None
        self.entered_at = self.exited_at = None
        self.initial_count = self.initial_stats = self.initial_threshold = None
        self._inflight = [None, None, None]
        self._starts = [0, 0, 0]
        self._stops = [0, 0, 0]
        self._collected = [0, 0, 0]
        self._uncollectable = [0, 0, 0]
        self._event_count = self._events_dropped = self._events_flushed = 0
        self._manual_count = self._manual_dropped = self._manual_flushed = 0
        self._manual_seconds = 0.
        self._invalid_callback_events = 0

    @staticmethod
    def _main_thread():
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("GC lifecycle operations require the main thread")

    def __enter__(self):
        self._main_thread()
        if self._entered:
            raise RuntimeError("Use a new GC boundary context for each lifecycle")
        self.original_enabled = gc.isenabled()
        self.initial_count = list(gc.get_count())
        self.initial_stats = gc.get_stats()
        self.initial_threshold = list(gc.get_threshold())
        self.entered_at = time.perf_counter()
        # Install while disabled to avoid collecting halfway through setup.
        gc.disable()
        try:
            gc.callbacks.append(self._callback)
            self._active = self._entered = True
        except BaseException:
            if self.original_enabled:
                gc.enable()
            raise
        if not self.disable_automatic and self.original_enabled:
            gc.enable()
        return self

    def _on_gc(self, phase, info):
        """No I/O, collect, diagnostics formatting, locks, or GC introspection."""
        at = time.perf_counter()
        generation = info.get("generation")
        if type(generation) is not int or not 0 <= generation <= 2 or phase not in ("start", "stop"):
            self._invalid_callback_events += 1
            return
        duration = None
        collected = uncollectable = 0
        if phase == "start":
            self._starts[generation] += 1
            self._inflight[generation] = at
        else:
            self._stops[generation] += 1
            began = self._inflight[generation]
            if began is not None:
                duration = at - began
            self._inflight[generation] = None
            collected, uncollectable = info.get("collected", 0), info.get("uncollectable", 0)
            self._collected[generation] += collected
            self._uncollectable[generation] += uncollectable
        self._event_count += 1
        if len(self._events) == self.max_events:
            self._events_dropped += 1
        self._events.append((self._event_count, phase, generation, at, duration, collected, uncollectable))

    def closed_collect(self, reason, *, inputs_paused):
        self._main_thread()
        if inputs_paused is not True:
            raise RuntimeError("Manual GC requires explicit inputs_paused=True at a closed boundary")
        if not self._active:
            raise RuntimeError("Manual GC requires an active GC boundary context")
        if not isinstance(reason, str) or not reason.strip() or len(reason) > 256:
            raise ValueError("A nonempty, bounded collection reason is required")
        began = time.perf_counter()
        result = None
        error = None
        try:
            result = gc.collect(2)
            return_value = result
        except BaseException as exc:
            error = repr(exc)
            raise
        finally:
            ended = time.perf_counter()
            self._manual_count += 1
            self._manual_seconds += ended - began
            if len(self._manual_events) == self.max_events:
                self._manual_dropped += 1
            record = dict(sequence=self._manual_count, reason=reason, generation=2,
                inputs_paused=True, started_at=began, ended_at=ended, elapsed_s=ended-began,
                collect_returned_unreachable=result, error=error)
            self._manual_events.append(record)
        return {**record, "collect_returned_unreachable": return_value}

    @staticmethod
    def _format_events(events):
        return [dict(sequence=seq, phase=phase, generation=generation, at=at,
                     callback_observed_duration_s=duration, collected=collected, uncollectable=uncollectable)
                for seq, phase, generation, at, duration, collected, uncollectable in events]

    def _diagnostics(self, events, manual_events):
        return dict(schema="pvpbot2_gc_boundary_v1", active=self._active,
            automatic_disabled_requested=self.disable_automatic,
            original_enabled=self.original_enabled, enabled_now=gc.isenabled(),
            entered_at=self.entered_at, exited_at=self.exited_at,
            initial_count=self.initial_count, current_count=list(gc.get_count()),
            initial_stats=self.initial_stats, current_stats=gc.get_stats(),
            initial_threshold=self.initial_threshold, current_threshold=list(gc.get_threshold()),
            max_events=self.max_events, event_count=self._event_count,
            events_dropped=self._events_dropped, events_flushed=self._events_flushed,
            collection_starts_by_generation=self._starts[:], collection_stops_by_generation=self._stops[:],
            collected_by_generation=self._collected[:], uncollectable_by_generation=self._uncollectable[:],
            inflight_started_at_by_generation=self._inflight[:], invalid_callback_events=self._invalid_callback_events,
            manual_collection_count=self._manual_count, manual_collection_seconds=self._manual_seconds,
            manual_records_dropped=self._manual_dropped, manual_records_flushed=self._manual_flushed,
            events=self._format_events(events), manual_collections=list(manual_events),
            snapshot_is_global_atomic=False,
            timing_semantics="local perf_counter callback span; may include other callback overhead; not proof of stall causation")

    def snapshot(self):
        self._main_thread()
        # deque.copy is a bounded in-memory capture. With automatic GC enabled,
        # another callback can advance cumulative counters around this capture;
        # the snapshot deliberately does not claim a global atomic measurement.
        return self._diagnostics(self._events.copy(), self._manual_events.copy())

    def flush_diagnostics(self):
        """Return JSON-safe evidence and clear returned buffers, not totals.

        No files are touched. The lifecycle owner chooses a safe point to persist
        the result. New callbacks after the buffer swap remain for the next flush.
        """
        self._main_thread()
        new_events, new_manual = deque(maxlen=self.max_events), deque(maxlen=self.max_events)
        events, manual = self._events, self._manual_events
        self._events, self._manual_events = new_events, new_manual
        self._events_flushed += len(events)
        self._manual_flushed += len(manual)
        return self._diagnostics(events, manual)

    def __exit__(self, exc_type, exc, tb):
        self._main_thread()
        if not self._active:
            return False
        # No implicit manual collection on exit. Remove just our stable callback
        # and preserve callbacks added by other components while this was active.
        gc.disable()
        try:
            gc.callbacks[:] = [callback for callback in gc.callbacks if callback is not self._callback]
        finally:
            self._active = False
            self.exited_at = time.perf_counter()
            if self.original_enabled:
                gc.enable()
            else:
                gc.disable()
        return False
