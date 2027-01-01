"""Exercise a withdrawn Tk window with a fake worker. No hotkeys or game access."""
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import pytest

tk = pytest.importorskip("tkinter")
from scripts import duel_panel as ui


@pytest.fixture
def root():
    try:
        window = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    window.withdraw()
    try:
        yield window
    finally:
        window.destroy()


def test_legacy_controller_still_gets_two_arguments(root):
    calls = []

    def worker(quit_event, report):
        calls.append(quit_event)
        report("stopped", "测试完成")

    panel = ui.DuelPanel(root, controller=worker)
    panel.worker.start()
    panel.worker.join(2)
    assert not panel.worker.is_alive()
    panel._poll()
    assert calls == [panel.quit_event]
    assert panel.last == ("stopped", "测试完成")
    assert panel.worker_error is None


def test_worker_samples_opt_in_at_each_start_and_ready_does_not_hide_result(root, monkeypatch):
    begin, finish = threading.Event(), threading.Event()
    active, waiting = threading.Event(), threading.Event()
    samples = []

    def worker(quit_event, report, *, record_enabled, record_report):
        assert threading.current_thread() is not threading.main_thread()
        assert isinstance(record_enabled, threading.Event)
        assert not record_enabled.is_set()
        report("ready", "已就绪")
        waiting.set()
        assert begin.wait(2)
        this_duel = record_enabled.is_set()
        samples.append(this_duel)
        if this_duel:
            record_report("本局正在记录")
        report("active", "已接管")
        active.set()
        assert finish.wait(2)
        if this_duel:
            record_report("已保存本局 · 315 KB")
        samples.append(record_enabled.is_set())
        report("ready", "已就绪")

    monkeypatch.setitem(sys.modules, "pvpbot2.duel_assist", SimpleNamespace(panel_loop=worker))
    panel = ui.DuelPanel(root)
    assert not root.winfo_ismapped()
    assert not panel.record_choice.get()
    assert not panel.record_enabled.is_set()
    # Poll manually to verify the worker never calls Tk on a non-UI thread.
    monkeypatch.setattr(root, "after", lambda *args: None)
    panel.worker.start()
    try:
        assert waiting.wait(2)
        panel.record_toggle.invoke()
        begin.set()
        assert active.wait(2)
        panel._poll()
        assert panel.last == ("active", "已接管")
        assert panel.record_status.cget("text") == "本局正在记录"
        panel.record_toggle.invoke()
        assert not panel.record_enabled.is_set()
        assert panel.record_status.cget("text") == "本局正在记录"
    finally:
        begin.set()
        finish.set()
        panel.worker.join(3)
    assert not panel.worker.is_alive()
    assert panel.worker_error is None
    assert samples == [True, False]
    panel._poll()
    panel._show("ready", "再次就绪")
    assert panel.record_status.cget("text") == "已保存本局 · 315 KB"
    assert panel.record_status.cget("fg") == ui.TEAL


@pytest.mark.parametrize("message", ["记录不完整 · 存储空间不足", "记录未保存 · 写入失败"])
def test_incomplete_receipt_survives_new_start_and_control_messages(root, message):
    panel = ui.DuelPanel(root, controller=lambda quit_event, report: None)
    panel.record_pending.append(message)
    panel.record_pending.append("本局正在记录")
    panel.pending.append(("ready", "已就绪"))
    panel._poll()
    assert panel.last_record == message
    assert message in panel.record_status.cget("text")
    assert panel.record_status.cget("fg") == ui.STATES["error"][1]
    panel.record_toggle.invoke()
    assert panel.record_enabled.is_set() and not panel.quit_event.is_set()
    assert panel.worker_error is None


def test_open_records_only_on_request_and_folder_error_is_nonfatal(root, tmp_path, monkeypatch):
    folder = tmp_path / "local_records"
    opened = []
    monkeypatch.setattr(ui, "RECORDS_DIR", folder)
    monkeypatch.setattr(ui.os, "startfile", lambda path: opened.append(Path(path)), raising=False)
    panel = ui.DuelPanel(root, controller=lambda quit_event, report: None)
    panel._show("ready", "已就绪")
    panel._show_record("已保存本局 · 315 KB")
    assert not folder.exists() and not opened
    panel.records_button.invoke()
    assert opened == [folder] and folder.is_dir()

    def fail(_):
        raise OSError("Explorer unavailable")

    monkeypatch.setattr(ui.os, "startfile", fail)
    panel.records_button.invoke()
    assert "无法打开" in panel.record_hint.cget("text")
    assert panel.record_status.cget("text") == "已保存本局 · 315 KB"
    assert panel.last == ("ready", "已就绪")
    assert panel.worker_error is None and not panel.quit_event.is_set()
    panel.record_toggle.invoke()
    assert panel.record_enabled.is_set()
    assert panel.record_hint.cget("text") == ui.RECORD_HINT
