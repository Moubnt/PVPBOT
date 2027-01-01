"""Bounded read-only command mailbox. Import is inert; no input owner lives here.

File IO runs in one daemon reader. Complete scans advance liveness, but only
physical reads advance the command-read watermark. The consumer owns command
validation/execution. No lock is held across file IO.
"""
from collections import deque
from contextlib import ExitStack
from copy import deepcopy
import math
import os
from pathlib import Path
import threading
import time

from .atomic_files import read_json_shared

VERSION = "async-command-mailbox-v5-mailbox-changes"


class CommandReadError(RuntimeError):
    pass


def _prepare_windows_dependencies():
    """Resolve DLLs before ownership, outside the active reader's lifetime.

    No directory is read, no command cached, and no handle or input acquired.
    A failed import fails startup. The first real scan still has to subscribe,
    check both STOP locations and read the current mailbox within its deadline.
    """
    import pywintypes, win32con, win32event, win32file  # noqa: F401
    from .atomic_files import _windows_file_api
    _windows_file_api()


class _StopDirectory:
    """Worker-thread-only, overlapped Windows STOP name subscription.

    Subscribe before the first absence check. The kernel retains changes on
    the directory handle between reads. Never interpret overflow as absence.
    No extra input owner, polling thread or callback on the game thread.
    """

    def __init__(self, path):
        import pywintypes
        import win32con as con
        import win32event as event
        import win32file as file

        self.file, self.event = file, event
        self.path = path
        self.target = path.name.casefold()
        self.mailbox = None
        self.dirty = False
        self.flags = con.FILE_NOTIFY_CHANGE_FILE_NAME | con.FILE_NOTIFY_CHANGE_DIR_NAME
        self.pending = False
        self.batches = self.names = self.checks = 0
        self.buffer = file.AllocateReadBuffer(32768)
        self.overlapped = pywintypes.OVERLAPPED()
        self.signal = event.CreateEvent(None, True, False, None)
        self.overlapped.hEvent = self.signal
        # No share-delete on the directory itself while watching its children.
        # Replacing an individual command or status file must remain possible.
        self.handle = file.CreateFile(
            str(path.parent), 1,  # FILE_LIST_DIRECTORY
            con.FILE_SHARE_READ | con.FILE_SHARE_WRITE, None, con.OPEN_EXISTING,
            con.FILE_FLAG_BACKUP_SEMANTICS | con.FILE_FLAG_OVERLAPPED, None)

    def include_mailbox(self, path):
        """Co-monitor the worker's sibling command file on this same handle."""
        if self.pending or path.parent != self.path.parent or path == self.path:
            raise ValueError("invalid command subscription")
        import win32con as con
        self.mailbox = path.name.casefold()
        self.flags |= con.FILE_NOTIFY_CHANGE_SIZE | con.FILE_NOTIFY_CHANGE_LAST_WRITE
        self.dirty = True

    def subscribe(self):
        self.event.ResetEvent(self.signal)
        self.file.ReadDirectoryChangesW(
            self.handle, self.buffer, False, self.flags, self.overlapped)
        self.pending = True

    def present(self):
        self.checks += 1
        try:
            self.path.lstat()
        except FileNotFoundError:
            return False
        return True

    def changed(self):
        # A status rename can complete the first buffer while the STOP name
        # is already queued behind it. Drain ready buffers before publishing.
        for _ in range(32):
            state = self.event.WaitForSingleObject(self.signal, 0)
            if state == self.event.WAIT_TIMEOUT:
                return False
            if state != self.event.WAIT_OBJECT_0:
                raise CommandReadError("stop_notification_wait_failed")
            if self._consume():
                return True
        raise CommandReadError("stop_notification_backlog")

    def _consume(self):
        length = self.file.GetOverlappedResult(self.handle, self.overlapped, False)
        self.pending = False
        if not 0 < length <= len(self.buffer):
            raise CommandReadError("stop_notification_overflow")
        changes = self.file.FILE_NOTIFY_INFORMATION(self.buffer, length)
        if not changes:
            raise CommandReadError("stop_notification_empty")
        self.subscribe()
        self.batches += 1
        self.names += len(changes)
        if self.mailbox is not None:
            # Includes old and new names, atomic replacement, deletion, and
            # writes. An unrelated status publication never invalidates it.
            if any(name.casefold() == self.mailbox for _, name in changes):
                self.dirty = True
        # A transient STOP counts even if it has disappeared by this point.
        return any(name.casefold() == self.target for _, name in changes)

    def close(self):
        # Called on the same thread that submitted the only outstanding read.
        # Keep the buffer/OVERLAPPED alive until cancellation actually completes.
        import pywintypes
        try:
            if self.pending:
                try:
                    self.file.CancelIo(self.handle)
                finally:
                    try:
                        self.file.GetOverlappedResult(self.handle, self.overlapped, True)
                    except pywintypes.error as exc:
                        if exc.winerror != 995:  # ERROR_OPERATION_ABORTED
                            raise
                    self.pending = False
        finally:
            self.handle.Close()
            self.signal.Close()


class AsyncCommandReader:
    def __init__(self, path, *, stop_paths=(), poll_s=.020, health_timeout_s=.5,
                 max_pending=16, read=read_json_shared, exists=None, clock=time.perf_counter):
        if not all(math.isfinite(v) and v > 0 for v in (poll_s, health_timeout_s)):
            raise ValueError("positive finite reader intervals required")
        if type(max_pending) is not int or max_pending < 1:
            raise ValueError("positive command queue capacity required")
        self.path=Path(path);self.stop_paths=tuple(Path(p) for p in stop_paths)
        self.poll_s=poll_s;self.health_timeout_s=health_timeout_s;self.max_pending=max_pending
        self.read=read;self.exists=exists or Path.exists;self.clock=clock
        self._watch_stops=(os.name=="nt" and exists is None and bool(self.stop_paths)
                           and all(p.is_absolute() and p.name.casefold()=="stop"
                                   for p in self.stop_paths))
        self.prepare_s=0.
        if self._watch_stops:
            began=time.perf_counter()
            _prepare_windows_dependencies()
            self.prepare_s=time.perf_counter()-began
        self._stop_stats=[]
        self._stop_index=None
        self._watch_commands=(self._watch_stops and read is read_json_shared
                              and self.path.is_absolute() and self.path.name.casefold()=="command.json"
                              and any(p.parent==self.path.parent for p in self.stop_paths))
        self._force_read=False
        self.mailbox_reads=0
        self.unchanged_scans=0
        self.max_mailbox_s=0.
        self.condition=threading.Condition();self.stop_event=threading.Event()
        self.wake_event=threading.Event()
        self.thread=None;self.accepting=False;self.closed=False;self.error=None
        self.pending=deque();self.current=None;self.stop_requested=False
        self.started_at=None;self.completed_at=None;self.read_started_at=None
        self.active_read_started_at=None;self.max_read_s=0.;self.scans=0;self.published=0
        self.peak_pending=0;self.discarded_after_stop=0
        self.fresh_scan_requests=0
        # The reader is the only writer of this tuple. Never hold condition
        # across a filesystem operation, even just to update telemetry.
        self._scan_phase=('created',None)
        self.max_scan_gap_s=0.
        self.poll_wakeups=0
        self.timeout_snapshot=None

    def start(self):
        with self.condition:
            if self.thread is not None or self.closed:
                raise RuntimeError("command reader is single-use")
            self.started_at=self.clock();self.accepting=True
            self.thread=threading.Thread(target=self._run,name="command-file-reader",daemon=True)
            self.thread.start()

    def _run(self):
        try:
            with ExitStack() as resources:
                watchers = []
                if self._watch_stops:
                    for i, path in enumerate(self.stop_paths):
                        self._stop_index = i
                        self._scan_phase = ('subscribe_stop', self.clock())
                        watch = _StopDirectory(path)
                        resources.callback(watch.close)
                        if self._watch_commands and path.parent == self.path.parent:
                            watch.include_mailbox(self.path)
                        watch.subscribe()
                        watchers.append(watch)
                self._stop_index = None
                self._scan(watchers)
        except Exception as exc:
            with self.condition:
                if not self.error:
                    self.error="command_reader_failure:"+repr(exc)
                self.active_read_started_at=None
                self.condition.notify_all()

    def _stop_seen(self, watchers, initial=False):
        for i, path in enumerate(self.stop_paths):
            self._stop_index = i
            if watchers:
                watch = watchers[i]
                seen = (initial and watch.present()) or watch.changed()
                self._stop_stats[i] = (watch.checks, watch.batches, watch.names)
            else:
                seen = self.exists(path)
            if seen:
                with self.condition:
                    if self.accepting:
                        self.stop_requested=True
                    self.condition.notify_all()
                return True
        self._stop_index=None
        return False

    def _scan(self, watchers):
        self._stop_stats = [(0,0,0) for _ in watchers]
        mail = [w for w in watchers if w.mailbox is not None]
        while not self.stop_event.is_set():
            with self.condition:
                if not self.accepting:
                    return
                # Clear only before starting a scan. A request arriving during
                # file IO stays set and causes an immediate subsequent scan.
                self.wake_event.clear()
                force = self._force_read
                self._force_read = False
                self.active_read_started_at=self.clock()
                self._scan_phase=('check_stop',self.active_read_started_at)
            began=self.clock()
            try:
                if self._stop_seen(watchers, initial=self.scans==0):
                    return
                # This thread owns the overlapped subscription. Clear dirty
                # before reading, so a rename during IO triggers another read
                # in the post-scan check. An armed request always forces IO.
                refresh = not mail or force or not self.scans or any(w.dirty for w in mail)
                if refresh:
                    for w in mail:
                        w.dirty=False
                    command_read_started=self.clock()
                    self._scan_phase=('read_mailbox',command_read_started)
                    try:
                        command=self.read(self.path)
                    except FileNotFoundError:
                        command=None  # A mailbox not created yet is normal startup.
                    read_elapsed=self.clock()-command_read_started
                    if command is not None and not isinstance(command,dict):
                        raise ValueError("command JSON must be an object")
                    self._scan_phase=('copy_command',self.clock())
                    command=deepcopy(command)
                if watchers:
                    self._scan_phase=('recheck_stop',self.clock())
                    if self._stop_seen(watchers):
                        return
                    if any(w.dirty for w in mail):
                        self.wake_event.set()
                ended=self.clock()
                self._scan_phase=('publish',ended)
                if ended-began>self.health_timeout_s:
                    raise CommandReadError("command_reader_scan_timeout")
                with self.condition:
                    self.max_read_s=max(self.max_read_s,ended-began)
                    self.active_read_started_at=None
                    if not self.accepting or self.error:
                        self.discarded_after_stop+=1
                        self.condition.notify_all()
                        return
                    # A late completion cannot overwrite a stale watermark in
                    # the gap between consumer calls. Include the poll delay.
                    self._check_locked()
                    # Never overwrite an already observed distinct command.
                    if refresh and command is not None and command!=self.current:
                        if len(self.pending)>=self.max_pending:
                            raise CommandReadError("command_reader_queue_overflow")
                        self.pending.append(command);self.published+=1
                        self.peak_pending=max(self.peak_pending,len(self.pending))
                    if refresh:
                        self.current=command
                        self.read_started_at=command_read_started
                        self.mailbox_reads+=1
                        self.max_mailbox_s=max(self.max_mailbox_s,read_elapsed)
                    else:
                        self.unchanged_scans+=1
                    previous=self.started_at if self.completed_at is None else self.completed_at
                    self.max_scan_gap_s=max(self.max_scan_gap_s,ended-previous)
                    self.completed_at=ended;self.scans+=1
                    self._scan_phase=('poll',self.clock())
                    self.condition.notify_all()
            except Exception as exc:
                with self.condition:
                    if self.accepting and not self.error:
                        self.error="command_reader_failure:"+repr(exc)
                    self.active_read_started_at=None
                    self.condition.notify_all()
                return
            self.wake_event.wait(self.poll_s)

    def _check_locked(self):
        if self.error:
            raise CommandReadError(self.error)
        if not self.accepting:
            raise CommandReadError("command_reader_stopped")
        anchor=self.started_at if self.completed_at is None else self.completed_at
        now=self.clock()
        phase,since=self._scan_phase
        if anchor is None or now-anchor>self.health_timeout_s:
            # Capture at failure. A late read or shutdown can otherwise
            # erase the in-flight read before the final status is written.
            self.timeout_snapshot=dict(detected_at=now,phase=phase,phase_since=since,
                stop_path_index=self._stop_index,
                last_completed_at=self.completed_at,read_started_at=self.active_read_started_at,
                age_s=None if anchor is None else now-anchor,scans=self.scans)
            self.error="command_reader_health_timeout"
            raise CommandReadError(self.error)
        if (phase=='poll' and since is not None and now-since>3*self.poll_s
                and not self.wake_event.is_set()):
            # A delayed timer can be signalled without a second reader or
            # waiting on the control thread. This does NOT refresh health,
            # advance a watermark, execute a command or change a deadline.
            self.poll_wakeups+=1
            self.wake_event.set()

    def take(self, *, read_after=None, wait_s=0., stop_predicate=None):
        """Nonblocking in combat. Armed callers may wait on memory, never file IO.

        A fresh armed watermark must start reading AFTER the acquired game row.
        The caller retains its original observation freshness/deadline checks.
        Request that scan immediately, rather than assuming a nominal polling
        sleep will finish inside the caller's bounded wait on Windows.
        """
        if not math.isfinite(wait_s) or wait_s<0:
            raise ValueError("finite nonnegative wait required")
        deadline=time.perf_counter()+wait_s
        scan_requested=False
        with self.condition:
            while True:
                self._check_locked()
                ready=(self.completed_at is not None and
                       (read_after is None or self.read_started_at>=read_after))
                # STOP files and observed stop commands must not wait for a
                # later publication watermark. Core still validates run/seq.
                stop_command=stop_predicate is not None and any(stop_predicate(c) for c in self.pending)
                if ready or self.stop_requested or stop_command:
                    break
                remaining=deadline-time.perf_counter()
                if remaining<=0:
                    if read_after is not None:
                        raise CommandReadError("armed_command_read_watermark_timeout")
                    if self.completed_at is None:
                        raise CommandReadError("command_reader_not_ready")
                    break
                if read_after is not None and not scan_requested:
                    self.fresh_scan_requests+=1
                    self._force_read=True
                    self.wake_event.set()
                    scan_requested=True
                self.condition.wait(remaining)
            commands=list(self.pending);self.pending.clear()
            if not commands and self.current is not None:
                commands=[self.current]  # Preserve Core's same-seq arm retry.
            return dict(commands=deepcopy(commands),stop_requested=self.stop_requested,
                        read_started_at=self.read_started_at,completed_at=self.completed_at)

    def stop_accepting(self):
        with self.condition:
            self.accepting=False;self.stop_event.set();self.pending.clear();self.current=None
            self.wake_event.set()
            self.condition.notify_all()

    def close(self, *, timeout=.1):
        self.stop_accepting()
        if self.thread is not None:
            self.thread.join(timeout=timeout)
        with self.condition:
            self.closed=self.thread is None or not self.thread.is_alive()
        return self.snapshot()

    def snapshot(self):
        with self.condition:
            return dict(version=VERSION,poll_s=self.poll_s,health_timeout_s=self.health_timeout_s,
                prepare_s=self.prepare_s,
                started_at=self.started_at,completed_at=self.completed_at,read_started_at=self.read_started_at,
                active_read_started_at=self.active_read_started_at,scans=self.scans,published=self.published,
                pending=len(self.pending),peak_pending=self.peak_pending,max_read_s=self.max_read_s,
                stop_requested=self.stop_requested,accepting=self.accepting,closed=self.closed,
                thread_alive=self.thread is not None and self.thread.is_alive(),error=self.error,
                discarded_after_stop=self.discarded_after_stop,
                        fresh_scan_requests=self.fresh_scan_requests,
                        poll_wakeups=self.poll_wakeups,max_scan_gap_s=self.max_scan_gap_s,
                        stop_monitor='win32_directory' if self._watch_stops else 'direct',
                        mailbox_monitor='win32_directory' if self._watch_commands else 'direct',
                        mailbox_reads=self.mailbox_reads,unchanged_scans=self.unchanged_scans,
                        max_mailbox_s=self.max_mailbox_s,
                        stop_direct_checks_batches_names=list(self._stop_stats),
                        timeout_snapshot=deepcopy(self.timeout_snapshot))
