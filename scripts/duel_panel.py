"""Local V2223 duel panel. The worker alone owns hotkeys and game control."""
from collections import deque
from functools import partial
import os
from pathlib import Path
import sys
import threading
import tkinter as tk


BG, CARD, LINE = "#10171f", "#192530", "#30404d"
TEXT, MUTED, TEAL = "#f1f6fa", "#b4c4d1", "#60e0cb"
RECORDS_DIR = Path(__file__).resolve().parents[1] / "runs/duel2223/local_records"
RECORD_HINT = "下次按 F11 时生效"
STATES = {
    "loading": ("加载中", "#ebbf71"),
    "ready": ("等待接管", TEAL),
    "active": ("接管中", "#91ed94"),
    "stopped": ("已停止", MUTED),
    "error": ("无法接管", "#ff9a8d"),
    "closing": ("正在退出", "#ebbf71"),
}


def _run_controller(quit_event, report, *, record_enabled, record_report):
    # Import and prepare the model off the UI thread. No game IO on import
    # of the panel itself, including when exercising it with a fake worker.
    from pvpbot2.duel_assist import panel_loop
    if not quit_event.is_set():
        panel_loop(quit_event, report, record_enabled=record_enabled,
                   record_report=record_report)


class DuelPanel:
    def __init__(self, root, controller=None):
        self.root = root
        self.quit_event = threading.Event()
        self.closing = False
        self.worker_error = None
        self.last = None
        # Only the latest status matters. Never call Tk from the worker or
        # let repeated per-frame messages accumulate in the event queue.
        self.pending = deque(maxlen=1)
        # A ready/active update must never replace a recorder receipt.
        # The worker samples this Event on F11 and never reads a Tk variable.
        self.record_enabled = threading.Event()
        # At most a start and a result per duel. Retain the previous result
        # if another start arrives in the same UI poll interval.
        self.record_pending = deque(maxlen=2)
        self.last_record = None
        if controller is None:
            controller = partial(_run_controller, record_enabled=self.record_enabled,
                                 record_report=self.record_pending.append)
        self.worker = threading.Thread(target=self._work, args=(controller,),
                                       name="duel_control", daemon=False)
        root.configure(bg=BG)
        root.protocol("WM_DELETE_WINDOW", self.close)
        scale = root.winfo_fpixels("1i") / 96
        px = lambda n: round(n * scale)
        font = "Microsoft YaHei UI"
        body = tk.Frame(root, bg=BG, padx=px(24), pady=px(20))
        body.pack(fill="both", expand=True)

        head = tk.Frame(body, bg=BG)
        head.pack(fill="x", pady=(0, px(16)))
        tk.Label(head, text="泳池陪练", font=(font, 16, "bold"), fg=TEXT,
                 bg=BG).pack(side="left")
        tk.Label(head, text="V2223", font=("Consolas", 11, "bold"),
                 padx=px(7), pady=px(2), fg=TEAL, bg="#163733").pack(side="left", padx=px(10))
        tk.Label(head, text="仅供双方同意的泳池私房使用", font=(font, 10),
                 fg=MUTED, bg=BG).pack(side="right")

        card = tk.Frame(body, bg=CARD, padx=px(18), pady=px(14))
        card.pack(fill="both", expand=True)
        row = tk.Frame(card, bg=CARD)
        row.pack(fill="x", pady=(0, px(6)))
        indicator = tk.Canvas(row, bg=CARD, width=px(16), height=px(16), highlightthickness=0)
        indicator.pack(side="left", padx=(0, px(7)))
        indicator.create_oval(px(1), px(1), px(15), px(15), tags="ring", width=px(1))
        indicator.create_oval(px(5), px(5), px(11), px(11), tags="dot", outline="")
        self.indicator = indicator
        self.status = tk.Label(row, font=(font, 15, "bold"), bg=CARD)
        self.status.pack(side="left")
        tk.Label(row, text="本机  /  冻结模型", font=(font, 10), fg=MUTED,
                 bg=CARD).pack(side="right")
        self.message = tk.Text(card, height=3, width=1, wrap="char", bg=CARD, fg=TEXT,
                               font=(font, 11), relief="flat", borderwidth=0, padx=px(2),
                               highlightthickness=0, spacing2=px(2), spacing3=px(2), takefocus=False)
        self.scroll = tk.Scrollbar(card, command=self.message.yview, width=px(10))
        self.message.configure(yscrollcommand=self._scroll)
        self.message.pack(side="left", fill="both", expand=True)

        keys = tk.Frame(body, bg=BG, pady=px(20))
        keys.pack(fill="x")
        keys.columnconfigure((0, 2), weight=1, uniform="keys")
        tk.Frame(keys, bg=LINE, width=px(1)).grid(row=0, column=1, sticky="ns")
        for index, key, title, hint, color in (
            (0, "F11", "接管这一局", "先切回游戏并锁定对手", TEAL),
            (2, "F10", "紧急停止", "立即松开模型按住的键", "#ffaf9c"),
        ):
            area = tk.Frame(keys, bg=BG)
            area.grid(row=0, column=index, sticky="w", padx=(px(22) if index else 0, 0))
            tk.Label(area, text=key, fg=color, bg=CARD, font=("Consolas", 15, "bold"),
                     highlightthickness=px(1), highlightbackground=LINE, padx=px(10),
                     pady=px(7)).pack(side="left", padx=(0, px(12)))
            tk.Label(area, text=title, font=(font, 11, "bold"), fg=TEXT,
                     bg=BG).pack(anchor="w")
            tk.Label(area, text=hint, font=(font, 10), fg=MUTED, bg=BG).pack(anchor="w")
        records = tk.Frame(body, bg=CARD, padx=px(14), pady=px(9))
        records.pack(fill="x")
        controls = tk.Frame(records, bg=CARD)
        controls.pack(fill="x")
        self.record_choice = tk.BooleanVar(master=root, value=False)
        self.record_toggle = tk.Checkbutton(
            controls, text="保存本机对战数据", variable=self.record_choice,
            command=self._toggle_recording, font=(font, 10, "bold"),
            bg=CARD, fg=TEXT, selectcolor=LINE, activebackground=CARD,
            activeforeground=TEAL, highlightthickness=0, borderwidth=0)
        self.record_toggle.pack(side="left")
        self.record_hint = tk.Label(controls, text=RECORD_HINT, font=(font, 10),
                                    bg=CARD, fg=MUTED)
        self.record_hint.pack(side="left", padx=px(10))
        self.records_button = tk.Button(
            controls, text="打开记录文件夹", command=self._open_records, relief="flat",
            font=(font, 10), bg=LINE, fg=TEXT, activebackground="#42596b",
            activeforeground=TEXT, borderwidth=0, padx=px(10), pady=px(4))
        self.records_button.pack(side="right")
        self.record_status = tk.Label(
            records, text="本次启动尚无记录", font=(font, 10), bg=CARD, fg=MUTED,
            wraplength=px(500), anchor="w", justify="left")
        self.record_status.pack(fill="x", padx=px(3), pady=(px(4), 0))
        footer = tk.Frame(body, bg=BG)
        footer.pack(fill="x", pady=(px(16), 0))
        tk.Label(footer, text="失锁、换人或切出游戏会停止。局间由你手动刷新。\n"
                 "每局重新锁定后按 F11。关闭窗口也会停止并松键。",
                 bg=BG, fg=MUTED, justify="left", font=(font, 10)).pack(side="left")
        self.exit_button = tk.Button(
            footer, text="关闭陪练", command=self.close, relief="flat", borderwidth=0,
            font=(font, 10, "bold"), bg=LINE, fg=TEXT, activebackground="#42596b",
            activeforeground=TEXT, disabledforeground=MUTED, padx=px(15), pady=px(8))
        self.exit_button.pack(side="right", padx=(px(12), 0))

        self._show("loading", "正在准备 V2223。加载完成后，按 F11 才会接管。")
        root.update_idletasks()
        root.minsize(max(px(590), root.winfo_reqwidth()), root.winfo_reqheight())

    def _toggle_recording(self):
        if self.record_choice.get():
            self.record_enabled.set()
        else:
            self.record_enabled.clear()
        self.record_hint.configure(text=RECORD_HINT, fg=MUTED)

    def _open_records(self):
        try:
            RECORDS_DIR.mkdir(parents=True, exist_ok=True)
            os.startfile(str(RECORDS_DIR))
        except (OSError, AttributeError):
            self.record_hint.configure(text="无法打开记录文件夹", fg=STATES["error"][1])
        else:
            self.record_hint.configure(text=RECORD_HINT, fg=MUTED)

    def _show_record(self, text):
        if text == "本局正在记录":
            if self.last_record:
                text += "    上次" + self.last_record.replace("已保存本局", "已保存")
        else:
            self.last_record = text
        warning = any(word in text for word in ("失败", "不完整", "未保存", "异常"))
        self.record_status.configure(text=text, fg=STATES["error"][1] if warning else TEAL)

    def _scroll(self, first, last):
        self.scroll.set(first, last)
        if float(first) <= 0 and float(last) >= 1:
            self.scroll.pack_forget()
        elif not self.scroll.winfo_manager():
            self.scroll.pack(side="right", fill="y")

    def _show(self, state, message):
        if self.last == (state, message):
            return
        if state not in STATES:
            state = "error"
        title, color = STATES[state]
        if not self.last or self.last[0] != state:
            self.root.title(f"泳池陪练  V2223  ·  {title}")
            self.indicator.itemconfigure("ring", outline=color)
            self.indicator.itemconfigure("dot", fill=color)
            self.status.configure(text=title, fg=color)
        self.message.configure(state="normal")
        self.message.delete("1.0", "end")
        self.message.insert("1.0", message)
        self.message.configure(state="disabled")
        self.last = (state, message)

    def _work(self, controller):
        def report(state, message):
            self.pending.append((state, str(message)))

        try:
            controller(self.quit_event, report)
        except Exception as exc:
            self.worker_error = f"控制程序异常退出，请检查按键和设备后重启。\n{exc}"
            report("error", self.worker_error)

    def start(self):
        self.worker.start()
        self.root.after(60, self._poll)

    def _poll(self):
        alive = self.worker.is_alive()
        while self.record_pending:
            self._show_record(self.record_pending.popleft())
        if not self.closing and self.pending:
            self._show(*self.pending.pop())
        if alive:
            self.root.after(60, self._poll)
        elif self.closing and self.worker_error:
            self.closing = False
            self._show("error", self.worker_error)
            self.exit_button.configure(state="normal", text="确认并关闭")
        elif self.closing:
            self.root.destroy()
        elif self.last[0] not in ("error", "stopped"):
            self._show("stopped", "控制程序已退出。需要再次陪练时，请重新启动面板。")

    def close(self):
        if self.closing:
            return
        self.closing = True
        self.quit_event.set()
        if self.worker.is_alive():
            self.exit_button.configure(state="disabled", text="正在关闭")
            self._show("closing", "正在等待控制程序停止并释放按键。")
        else:
            self.root.destroy()


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    root = tk.Tk()
    root.withdraw()
    panel = DuelPanel(root)
    root.deiconify()
    panel.start()
    try:
        root.mainloop()
    finally:
        panel.quit_event.set()
        panel.worker.join()


if __name__ == "__main__":
    main()
