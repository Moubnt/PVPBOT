"""Cancellable maintenance focus. Importing this module performs no game IO.

The 2.0 path never injects keys or clicks. Explicit ``move_cursor=True`` puts
the pointer inside the focused client area before mouse-based game actions.
"""
from __future__ import annotations

import math
import time

VERSION = "key_free_cancellable_focus_v4_verify_activation"


class FocusCancelled(RuntimeError):
    pass


class WindowsFocusAPI:
    def __init__(self):
        import win32api
        import win32con
        import win32gui
        import win32process
        from pvpbot.input.action_executor import find_game_window
        self.find_window = find_game_window
        self.restore = lambda hwnd: win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        self.current_thread = win32api.GetCurrentThreadId
        self.foreground = win32gui.GetForegroundWindow
        self.window_thread = lambda hwnd: win32process.GetWindowThreadProcessId(hwnd)[0]
        self.attach = win32process.AttachThreadInput
        self.bring_to_top = win32gui.BringWindowToTop
        self.set_foreground = win32gui.SetForegroundWindow
        self.set_active = win32gui.SetActiveWindow
        self.set_focus = win32gui.SetFocus
        self.client_rect = win32gui.GetClientRect
        self.client_to_screen = win32gui.ClientToScreen
        self.cursor_position = win32api.GetCursorPos
        self.set_cursor_position = win32api.SetCursorPos
        self.window_from_point = win32gui.WindowFromPoint
        self.root_window = lambda hwnd: win32gui.GetAncestor(hwnd, win32con.GA_ROOT)


def focus_paused_window(runtime, *, cancelled=lambda: False, maintenance_input=None,
                        event=lambda _row: None, move_cursor=False, settle_s=.05,
                        api=None, clock=time.perf_counter, sleep=time.sleep):
    """Focus while retaining the paused owner, without holding its release lock.

    Each OS stage may be slow; cancellation is checked before and after it.
    No software can cancel an already-entered WinAPI call. On its return only
    AttachThreadInput cleanup is allowed after cancellation, never new focus,
    cursor or key operations. Caller must join this worker before releasing its
    cross-process mutex. ``move_cursor`` is an explicit maintenance request:
    no click or key is generated, and its actual client-area placement is proved.
    """
    if not isinstance(settle_s, (int, float)) or not math.isfinite(settle_s) or not 0 <= settle_s <= 1:
        raise ValueError("focus settle_s must be finite in [0, 1]")
    started = clock()
    cursor_proof = None
    cursor_moved = False

    def check():
        if cancelled():
            raise FocusCancelled("focus_cancelled")
        try:
            # ONLY the short validation is locked, never an OS callback/sleep.
            runtime.maintenance_call(lambda: None)
        except RuntimeError as exc:
            raise FocusCancelled("focus_input_owner_revoked") from exc
        if maintenance_input is not None and not maintenance_input.inputs_permitted:
            raise FocusCancelled("focus_maintenance_permission_revoked")
        if cancelled():
            raise FocusCancelled("focus_cancelled")

    def call(name, fn, *args, optional=False):
        check()
        at = clock()
        event(dict(event="focus_stage_begin", stage=name, at=at, focus_version=VERSION))
        try:
            result = fn(*args)
        except Exception as exc:
            event(dict(event="focus_stage_end", stage=name, at=clock(),
                       seconds=clock()-at, error_type=type(exc).__name__, focus_version=VERSION))
            check()
            if not optional:
                raise
            return None
        event(dict(event="focus_stage_end", stage=name, at=clock(), seconds=clock()-at,
                   error_type=None, focus_version=VERSION))
        check()
        return result

    check()
    event(dict(event="focus_begin", at=started, focus_version=VERSION,
               key_injection=False, cursor_requested=bool(move_cursor), cursor_moved=False))
    attached = []
    current_thread = None
    try:
        api = WindowsFocusAPI() if api is None else api
        hwnd = call("find_window", api.find_window)
        call("restore", api.restore, hwnd)
        current_thread = call("current_thread", api.current_thread)
        foreground = call("get_foreground", api.foreground)
        target_thread = call("target_thread", api.window_thread, hwnd)
        foreground_thread = call("foreground_thread", api.window_thread, foreground) if foreground else 0
        detach_failed = False
        try:
            for thread_id in sorted({target_thread, foreground_thread}):
                if thread_id and thread_id != current_thread:
                    # Register BEFORE the post-call cancellation check so an
                    # attachment completed during stop is always detached.
                    def attach(thread_id=thread_id):
                        result = api.attach(current_thread, thread_id, True)
                        attached.append(thread_id)
                        return result
                    call("attach", attach, optional=True)
            call("bring_to_top", api.bring_to_top, hwnd, optional=True)
            call("set_foreground", api.set_foreground, hwnd, optional=True)
            call("set_active", api.set_active, hwnd, optional=True)
            call("set_focus", api.set_focus, hwnd, optional=True)
        finally:
            # Cleanup is permitted after cancellation and holds no runtime lock.
            for thread_id in reversed(attached):
                at = clock()
                try:
                    api.attach(current_thread, thread_id, False)
                    error = None
                except Exception as exc:
                    error = type(exc).__name__
                    detach_failed = True
                event(dict(event="focus_detach", at=clock(), seconds=clock()-at,
                           error_type=error, focus_version=VERSION))
        if detach_failed:
            raise RuntimeError("key_free_focus_thread_detach_failed")
        # Windows can complete a cross-thread activation after the input
        # queues have detached. Observe only, with the owner still paused.
        # Never re-issue an activation, inject input or touch the cursor
        # while another window is in front.
        acquired = call("verify_foreground", api.foreground)
        until = clock() + min(.05, settle_s)
        for _ in range(10):
            if acquired == hwnd or clock() >= until:
                break
            check()
            sleep(min(.005, max(0., until - clock())))
            acquired = call("verify_pending_activation", api.foreground)
        if acquired != hwnd:
            raise RuntimeError("key_free_focus_foreground_not_acquired")
        if move_cursor:
            rect = call("client_rect", api.client_rect, hwnd)
            if (len(rect) != 4 or any(type(v) is not int for v in rect)
                    or rect[2] <= rect[0] or rect[3] <= rect[1]):
                raise RuntimeError("key_free_focus_invalid_client_rect")
            top_left = call("client_origin", api.client_to_screen, hwnd, (rect[0], rect[1]))
            bottom_right = call("client_extent", api.client_to_screen, hwnd, (rect[2], rect[3]))
            def uncovered_client_point(actual, pointed, pointed_root):
                # A desktop popup can cover the game centre without taking
                # foreground. Never click it or weaken the root-window proof.
                # Do not recover an outside cursor (possible human movement).
                if not (top_left[0] <= actual[0] < bottom_right[0]
                        and top_left[1] <= actual[1] < bottom_right[1]):
                    return None
                for nx, ny in ((1, 1), (3, 1), (1, 3), (3, 3)):
                    candidate = call("uncovered_client_candidate", api.client_to_screen, hwnd,
                                     (rect[0]+(rect[2]-rect[0])*nx//4,
                                      rect[1]+(rect[3]-rect[1])*ny//4))
                    covering = call("candidate_window", api.window_from_point, candidate)
                    if call("candidate_root", api.root_window, covering) != hwnd:
                        continue
                    call("place_cursor_in_uncovered_client", api.set_cursor_position, candidate)
                    placed = call("uncovered_cursor_position", api.cursor_position)
                    window = call("uncovered_cursor_window", api.window_from_point, placed)
                    root = call("uncovered_cursor_root", api.root_window, window)
                    if (top_left[0] <= placed[0] < bottom_right[0]
                            and top_left[1] <= placed[1] < bottom_right[1] and root == hwnd):
                        event(dict(event="focus_cursor_overlay_avoided", at=clock(), hwnd=hwnd,
                                   covered_point=actual, covered_root=pointed_root, requested=candidate,
                                   actual=placed, pointed_root=root, click_injection=False, focus_version=VERSION))
                        return candidate, placed, window, root
                return None
            target = call("client_center", api.client_to_screen, hwnd,
                          ((rect[0]+rect[2])//2, (rect[1]+rect[3])//2))
            before = call("cursor_before", api.cursor_position)
            call("place_cursor_in_client", api.set_cursor_position, target)
            cursor_moved = True
            actual = call("cursor_after", api.cursor_position)
            pointed = call("cursor_window", api.window_from_point, actual)
            pointed_root = call("cursor_root_window", api.root_window, pointed)
            if (not top_left[0] <= actual[0] < bottom_right[0]
                    or not top_left[1] <= actual[1] < bottom_right[1]
                    or pointed_root != hwnd):
                replacement = uncovered_client_point(actual, pointed, pointed_root)
                if replacement is None:
                    raise RuntimeError("key_free_focus_cursor_not_in_game_client")
                target, actual, pointed, pointed_root = replacement
            cursor_proof = dict(before=before, requested=target, actual=actual,
                                client_rect=rect, screen_bounds=[top_left, bottom_right],
                                pointed_window=pointed, pointed_root=pointed_root)
            event(dict(event="focus_cursor_positioned", at=clock(), hwnd=hwnd,
                       cursor=cursor_proof, key_injection=False, click_injection=False,
                       focus_version=VERSION))
        # Preserve requested settle duration, but poll cancellation; there is
        # no long lock, artificial combat wait, or lease heartbeat here.
        deadline = clock() + settle_s
        while clock() < deadline:
            check()
            sleep(min(.01, max(0., deadline-clock())))
        if call("verify_foreground_after_settle", api.foreground) != hwnd:
            raise RuntimeError("key_free_focus_foreground_lost")
        if move_cursor:
            actual = call("verify_cursor_after_settle", api.cursor_position)
            pointed = call("verify_cursor_window_after_settle", api.window_from_point, actual)
            pointed_root = call("verify_cursor_root_after_settle", api.root_window, pointed)
            if (not top_left[0] <= actual[0] < bottom_right[0]
                    or not top_left[1] <= actual[1] < bottom_right[1]
                    or pointed_root != hwnd):
                replacement = uncovered_client_point(actual, pointed, pointed_root)
                if replacement is None:
                    raise RuntimeError("key_free_focus_cursor_left_game_client")
                target, actual, pointed, pointed_root = replacement
                cursor_proof['final_reposition_requested'] = target
            cursor_proof.update(final=actual, final_pointed_window=pointed,
                                final_pointed_root=pointed_root)
        check()
        completed = clock()
        event(dict(event="focus_complete", at=completed, seconds=completed-started,
                   focus_version=VERSION, hwnd=hwnd, cursor_moved=cursor_moved,
                   cursor=cursor_proof))
        return dict(hwnd=hwnd, completed_at=completed, started_at=started,
                    seconds=completed-started, focus_version=VERSION,
                    cursor_moved=cursor_moved, cursor=cursor_proof)
    except BaseException as exc:
        if not isinstance(exc, FocusCancelled):
            # A failed OS focus/foreground proof cannot authorize any further
            # maintenance input while its result travels back to the main loop.
            runtime.request_stop("maintenance_focus_failed:"+type(exc).__name__)
        event(dict(event="focus_failed", at=clock(), seconds=clock()-started,
                   error_type=type(exc).__name__, reason=str(exc), focus_version=VERSION))
        raise


def post_focus_reasons(row, *, completed_at, now):
    """Accept only actual new, valid, continuous reads after focus completed."""
    reasons = []
    slots = row.get("slots", [])
    if len(slots) != 2 or any(s.get("valid") is not True for s in slots):
        reasons.append("invalid_pair")
    starts = [row.get("monotonic"), *(s.get("read_started") for s in slots)]
    if not all(isinstance(t, (int, float)) and math.isfinite(t) and t >= completed_at for t in starts):
        reasons.append("read_before_focus_complete_or_unknown")
    end = row.get("read_ended")
    if not isinstance(end, (int, float)) or not math.isfinite(end) or not 0 <= now-end <= .1:
        reasons.append("not_fresh")
    if row.get("external_gap") is not False:
        reasons.append("gap_or_unknown")
    return reasons
