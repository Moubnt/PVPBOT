"""Bounded asynchronous learner input-event journal.

The control thread supplies already encoded JSONL records.  Their payloads,
including device event timestamps, are never rewritten; the writer's separate
monotonic watermark exists only to preserve queue order and diagnose IO.
"""
from __future__ import annotations

import math
from pathlib import Path
import time

from .async_line_writer import BoundedLineWriter, LineWriterError


class InputEventJournal:
    """Explicitly started append-free JSONL journal for LocalGame input audit."""

    def __init__(self, path, *, on_error=None, clock=time.perf_counter, opener=None):
        self.path = Path(path)
        self.on_error = on_error
        self.clock = clock
        self.opener = opener
        self.writer = None
        self.sequence = 0
        self.last_enqueue_at = -math.inf
        self.last_enqueue_timing = None
        self.close_evidence = None

    def start(self, *, max_records=1024, max_bytes=8 * 1024 * 1024, flush_interval_s=.1):
        if self.writer is not None:
            raise RuntimeError("input event journal already started")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        writer = BoundedLineWriter(
            self.path,
            max_records=max_records,
            max_bytes=max_bytes,
            flush_interval_s=flush_interval_s,
            flush_each=False,
            on_error=self.on_error,
            opener=self.opener or (lambda: self.path.open("w", encoding="utf-8", newline="\n", buffering=65536)),
        )
        writer.start()
        self.writer = writer
        return writer.snapshot()

    def write(self, line):
        """Queue a complete encoded row without waiting for file IO or flush."""
        writer = self.writer
        if writer is None:
            raise RuntimeError("input event journal was not explicitly started")
        began = self.clock()
        writer.check()
        ordering_at = self.clock()
        if ordering_at <= self.last_enqueue_at:
            ordering_at = math.nextafter(self.last_enqueue_at, math.inf)
        writer.enqueue(line, sequence=self.sequence, observed_at=ordering_at)
        self.last_enqueue_at = ordering_at
        self.sequence += 1
        completed = self.clock()
        self.last_enqueue_timing = dict(
            mode="async_enqueue",
            enqueue_started_at=began,
            enqueue_completed_at=completed,
            enqueue_seconds=completed - began,
            sequence=self.sequence - 1,
            writer_ordering_at=ordering_at,
        )
        return len(line)

    def check(self):
        if self.writer is not None:
            self.writer.check()

    def flush(self, *, timeout=2.):
        if self.writer is None:
            return dict(started=False, complete=True, target_enqueued=0, flushed_through=0)
        return self.writer.flush_barrier(timeout=timeout)

    def snapshot(self):
        if self.writer is None:
            return dict(started=False, path=str(self.path), enqueued=0, written=0, flushed=0,
                        drain_complete=False, error=None)
        return self.writer.snapshot()

    def close(self, *, timeout=2.):
        if self.writer is None:
            self.close_evidence = dict(started=False, complete=True, enqueued=0, written=0, flushed=0)
            return self.close_evidence
        try:
            evidence = self.writer.close(timeout=timeout)
        except LineWriterError:
            self.close_evidence = self.writer.snapshot()
            raise
        self.close_evidence = evidence
        return evidence
