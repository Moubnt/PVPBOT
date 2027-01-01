from __future__ import annotations

import ctypes
from dataclasses import dataclass
import re
import threading
import time
from pathlib import Path
from typing import Iterable

import bettercam
import cv2
import numpy as np
import win32gui
import win32ui

try:
    from windows_capture import Frame, WindowsCapture
except Exception:  # pragma: no cover - optional runtime dependency guard
    Frame = None  # type: ignore[assignment]
    WindowsCapture = None  # type: ignore[assignment]


@dataclass(frozen=True)
class WindowInfo:
    """A visible Windows top-level window we can use as a capture region."""

    hwnd: int
    title: str
    rect: tuple[int, int, int, int]

    @property
    def width(self) -> int:
        return self.rect[2] - self.rect[0]

    @property
    def height(self) -> int:
        return self.rect[3] - self.rect[1]


def iter_visible_windows() -> Iterable[WindowInfo]:
    """Yield visible top-level windows with a non-empty title.

    This is used to find the actual Elden Ring HWND.  Normal model input uses
    Windows Graphics Capture against that HWND, not a desktop rectangle.
    """

    windows: list[WindowInfo] = []

    def callback(hwnd: int, _: object) -> bool:
        if not win32gui.IsWindowVisible(hwnd):
            return True
        title = win32gui.GetWindowText(hwnd)
        if not title:
            return True
        rect = win32gui.GetWindowRect(hwnd)
        if rect[2] <= rect[0] or rect[3] <= rect[1]:
            return True
        windows.append(WindowInfo(hwnd=hwnd, title=title, rect=rect))
        return True

    win32gui.EnumWindows(callback, None)
    return windows


def find_window(title_pattern: str = r"ELDEN RING") -> WindowInfo:
    """Find the game window by title.

    Parameters
    ----------
    title_pattern:
        Regex matched against the window title.  The default finds
        ``ELDEN RING(TM)`` regardless of the trademark character.
    """

    pattern = re.compile(title_pattern, re.IGNORECASE)
    matches = [
        window for window in iter_visible_windows() if pattern.search(window.title)
    ]
    if not matches:
        titles = ", ".join(window.title for window in iter_visible_windows())
        raise RuntimeError(f"Game window not found. Visible windows: {titles}")
    return max(matches, key=lambda window: window.width * window.height)


class BetterCamWindowCapture:
    """Capture frames from the real game window, not the desktop region.

    Screen frames are a hard observation input.  The main training machine
    targets 20Hz / 50ms capture so visual state and direct-memory state can
    share one decision timeline.

    The class name is kept for compatibility with earlier scripts.  The default
    backend is Windows Graphics Capture targeting the Elden Ring HWND, because
    Desktop Duplication captures the composed desktop region; topmost helper
    overlays would otherwise leak into the model's screen input.

    Backends:
    - ``wgc_window``: true window capture, fast enough for the 20Hz sampler.
    - ``printwindow``: true window capture fallback, slower at 4K.
    - ``bettercam_region``: legacy desktop-region capture; includes overlays.
    """

    def __init__(
        self,
        window: WindowInfo | None = None,
        *,
        output_color: str = "BGR",
        backend: str = "wgc_window",
    ) -> None:
        self.window = window or find_window()
        self.output_color = output_color.upper()
        self.backend = backend
        self.camera = None
        self.wgc_capture = None
        self.wgc_control = None
        self.wgc_condition = threading.Condition()
        self.wgc_latest_frame: np.ndarray | None = None
        self.wgc_latest_arrived_at: float | None = None
        self.wgc_frame_sequence = 0
        self.wgc_closed = False
        if self.backend not in {"wgc_window", "printwindow", "bettercam_region"}:
            raise ValueError(f"unknown capture backend: {backend!r}")
        if self.backend == "wgc_window":
            self._start_wgc_window_capture()
        elif self.backend == "bettercam_region":
            left, top, right, bottom = self.window.rect
            # bettercam expects region=(left, top, right, bottom).  This is a
            # desktop-region capture and will include any topmost overlays.
            self.camera = bettercam.create(
                region=(left, top, right, bottom), output_color=output_color
            )

    def grab(self, *, retries: int = 3, retry_sleep_s: float = 0.01):
        """Return one frame as a numpy array, or raise if capture produced none."""

        if self.backend == "wgc_window":
            return self._grab_wgc()
        if self.backend == "printwindow":
            return self._grab_printwindow()
        if self.camera is None:
            raise RuntimeError("bettercam backend was not initialized")
        for _ in range(max(1, retries)):
            frame = self.camera.grab()
            if frame is not None:
                return frame
            time.sleep(retry_sleep_s)
        raise RuntimeError("bettercam returned no frame")

    def _start_wgc_window_capture(self) -> None:
        if WindowsCapture is None:
            raise RuntimeError(
                "windows-capture is not installed; cannot use wgc_window backend"
            )

        capture = WindowsCapture(
            cursor_capture=False,
            draw_border=False,
            minimum_update_interval=0,
            window_hwnd=self.window.hwnd,
        )

        @capture.event
        def on_frame_arrived(frame: Frame, _capture_control):  # type: ignore[valid-type]
            arrived_at = time.perf_counter()
            raw = frame.convert_to_bgr().frame_buffer.copy()
            if self.output_color == "RGB":
                raw = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
            elif self.output_color != "BGR":
                raise ValueError(
                    f"unsupported output_color for WGC backend: {self.output_color!r}"
                )
            with self.wgc_condition:
                self.wgc_latest_frame = raw
                self.wgc_latest_arrived_at = arrived_at
                self.wgc_frame_sequence += 1
                self.wgc_condition.notify_all()

        @capture.event
        def on_closed():
            with self.wgc_condition:
                self.wgc_closed = True
                self.wgc_condition.notify_all()

        self.wgc_capture = capture
        self.wgc_control = capture.start_free_threaded()

    def _grab_wgc(self, *, timeout_s: float = 0.25) -> np.ndarray:
        deadline = time.perf_counter() + timeout_s
        with self.wgc_condition:
            while self.wgc_latest_frame is None and not self.wgc_closed:
                remaining = deadline - time.perf_counter()
                if remaining <= 0.0:
                    break
                self.wgc_condition.wait(timeout=remaining)
            if self.wgc_latest_frame is None:
                if self.wgc_closed:
                    raise RuntimeError("Windows Graphics Capture session closed")
                raise RuntimeError(
                    "Windows Graphics Capture produced no frame before timeout"
                )
            return self.wgc_latest_frame.copy()

    def _grab_printwindow(self):
        left, top, right, bottom = win32gui.GetWindowRect(self.window.hwnd)
        width = right - left
        height = bottom - top
        if width <= 0 or height <= 0:
            raise RuntimeError(f"invalid game window size: {width}x{height}")

        hwnd_dc = win32gui.GetWindowDC(self.window.hwnd)
        mfc_dc = win32ui.CreateDCFromHandle(hwnd_dc)
        save_dc = mfc_dc.CreateCompatibleDC()
        bitmap = win32ui.CreateBitmap()
        try:
            bitmap.CreateCompatibleBitmap(mfc_dc, width, height)
            save_dc.SelectObject(bitmap)
            # 2 == PW_RENDERFULLCONTENT. It works for the Elden Ring DX window
            # in our validation and captures the window content without
            # topmost helper overlays.
            result = ctypes.windll.user32.PrintWindow(
                self.window.hwnd, save_dc.GetSafeHdc(), 2
            )
            if not result:
                raise RuntimeError("PrintWindow failed for game window")
            bits = bitmap.GetBitmapBits(True)
            frame = np.frombuffer(bits, dtype=np.uint8).reshape((height, width, 4))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
            if self.output_color == "RGB":
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            elif self.output_color != "BGR":
                raise ValueError(
                    f"unsupported output_color for PrintWindow backend: {self.output_color!r}"
                )
            return frame
        finally:
            win32gui.DeleteObject(bitmap.GetHandle())
            save_dc.DeleteDC()
            mfc_dc.DeleteDC()
            win32gui.ReleaseDC(self.window.hwnd, hwnd_dc)

    def save_frame(self, path: Path) -> None:
        """Capture one frame and write it as an image file."""

        path.parent.mkdir(parents=True, exist_ok=True)
        frame = self.grab()
        if not cv2.imwrite(str(path), frame):
            raise RuntimeError(f"Failed to write frame: {path}")

    def close(self) -> None:
        if self.camera is not None:
            self.camera.release()
            self.camera = None
        if self.wgc_control is not None:
            self.wgc_control.stop()
            self.wgc_control = None
        self.wgc_capture = None


def resize_for_model(frame, *, width: int = 640, height: int = 360):
    """Resize a raw game frame to a stable model/probe resolution.

    Window capture may return the game's physical render size.  Always resizing
    before model input keeps the observation space stable across DPI and monitor
    settings.
    """

    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def benchmark_capture(
    *,
    duration_s: float = 3.0,
    target_hz: float = 20.0,
    save_first_frame: Path | None = None,
) -> dict[str, float | int | str]:
    """Capture frames at a target rate and report timing statistics."""

    capture = BetterCamWindowCapture()
    interval_s = 1.0 / target_hz
    count = 0
    first_frame_shape = ""
    start = time.perf_counter()
    next_at = start
    try:
        while True:
            now = time.perf_counter()
            if now - start >= duration_s:
                break
            if now < next_at:
                time.sleep(min(next_at - now, 0.002))
                continue
            frame = capture.grab()
            if count == 0:
                first_frame_shape = "x".join(str(part) for part in frame.shape)
                if save_first_frame is not None:
                    save_first_frame.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(save_first_frame), frame)
            count += 1
            next_at += interval_s
        elapsed = time.perf_counter() - start
        return {
            "frames": count,
            "elapsed_s": round(elapsed, 4),
            "target_hz": target_hz,
            "actual_hz": round(count / elapsed, 3) if elapsed else 0.0,
            "window_title": capture.window.title,
            "window_width": capture.window.width,
            "window_height": capture.window.height,
            "backend": capture.backend,
            "first_frame_shape": first_frame_shape,
        }
    finally:
        capture.close()
