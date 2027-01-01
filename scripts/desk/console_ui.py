"""Small, detachable Tk client for the two local training modes."""

import argparse
import json
import os
import queue
import shutil
import threading
import time
import tkinter as tk
from functools import lru_cache
from pathlib import Path
from tkinter import messagebox, simpledialog

from pvpbot2 import desk_control as c
from pvpbot2.input_runtime import WindowsControlMutex

d, s, h = c.d, c.s, c.h

BG = "#101319"
PANEL = "#1a2029"
LINE = "#303844"
INK = "#f6f5f1"
SUB = "#aeb9c9"
ORANGE = "#ff975b"
MINT = "#6bd7ba"
RED = "#ff8785"
BLUE = "#88bafa"
FONT = "Microsoft YaHei UI"
NUM = "Segoe UI"


def font(size=14, b=False, face=FONT):
    return (face, -size, "bold" if b else "normal")


def rect(parent, bg=PANEL, **kwargs):
    return tk.Frame(parent, bg=bg, bd=0, highlightthickness=0, **kwargs)


def label(p, text="", size=14, color=INK, b=False, **kw):
    return tk.Label(p, text=text, bg=p["bg"], fg=color, font=font(size, b), bd=0, anchor="w", **kw)


def button(p, title, cmd, *, bg=LINE, fg=INK, primary=False):
    hover = "#ffad78" if primary else "#404b5b"
    obj = tk.Button(
        p,
        text=title,
        command=cmd,
        bg=bg,
        fg=fg,
        relief="flat",
        bd=0,
        font=font(14, True),
        activebackground=hover,
        activeforeground=fg,
        disabledforeground="#7f8c9f",
        highlightthickness=0,
        cursor="hand2",
        padx=10,
        pady=6,
    )
    obj.bind("<Enter>", lambda e: obj.config(bg=hover) if obj["state"] != "disabled" else None)
    obj.bind("<Leave>", lambda e: obj.config(bg=bg))
    return obj


def modal(root, title, wh):
    w = tk.Toplevel(root, bg=BG)
    w.title(title)
    w.transient(root)
    w.geometry(wh + "+%d+%d" % (root.winfo_rootx() + 70, root.winfo_rooty() + 55))
    w.grab_set()
    return w


def seconds(n):
    mm = int(max(0, n)) // 60
    return f"{mm // 60:02d} 时 {mm % 60:02d} 分"


def shortened(text, n):
    return text if len(text) <= n else text[: n - 1] + "…"


def roster_rows(cfg):
    return [[m["version"] for m in group] for group in [cfg["seeds"][:4], *cfg["archive_groups"]]]


@lru_cache(maxsize=4)
def scorecard(path):
    rows = d.read(Path(path))["results"][0]["rows"]
    return [row["actual_metrics"] for row in rows]


def live_count(state):
    if not state.get("live_run"):
        return 0
    run = Path(state["live_run"])
    try:
        with (run / "episodes.jsonl").open("rb") as stream:
            rows = [json.loads(row) for row in stream if row.endswith(b"\n")]
        n = state.get("games", 0)
        return sum(int(r["steps"])+int((r.get("peer_rollout") or {}).get("count",0))
                   for r in rows[-n:]) if n else 0
    except (OSError, ValueError, KeyError):
        return 0


def line(canvas, x, y, txt, color=INK, sz=14, b=False, face=FONT, anchor="w"):
    canvas.create_text(x, y, text=txt, fill=color, font=font(sz, b, face), anchor=anchor)


def box(cv, left, t, r, b, color, radius=10):
    z = min(radius, max(0, (r - left) // 2), max(0, (b - t) // 2))
    cv.create_polygon(
        left + z,
        t,
        r - z,
        t,
        r,
        t,
        r,
        t + z,
        r,
        b - z,
        r,
        b,
        r - z,
        b,
        left + z,
        b,
        left,
        b,
        left,
        b - z,
        left,
        t + z,
        left,
        t,
        smooth=True,
        splinesteps=24,
        fill=color,
        outline="",
    )


def emblem(canvas):
    canvas.create_polygon(
        22, 1, 20, 15, 30, 10, 25, 23, 33, 18, 26, 32, 17, 37, 7, 32, 3, 23, 9, 12, 10, 22, fill=ORANGE
    )
    canvas.create_polygon(9, 35, 22, 18, 18, 29, 31, 23, 17, 40, fill="#ffce84")
    canvas.create_line(3, 39, 27, 10, fill=BG, width=3)


class App:
    def __init__(self, root):
        self.root = root
        root.title("PVPBOT   /   火焰枪小刺内战")
        root.configure(bg=BG)
        root.geometry(
            f"{min(1180, root.winfo_screenwidth() - 32)}x{min(786, root.winfo_screenheight() - 72)}"
        )
        root.minsize(980, 670)
        self.mode = "mirror"
        self.queue = queue.Queue()
        self.pending = None
        self.busy = False
        self.seen = ""
        self.note = ""
        self.message = ""
        self.job = {}
        self.active = False
        self.state = {}
        self.cfg = c.read(c.SETTINGS)
        self.course = c.read(c.m.SELFPLAY)
        self.latest = c.read(s.LATEST)
        self.hit = []
        self.flags = {k: tk.BooleanVar() for k in ("ds_round", "ds_fault", "push_done", "push_fault")}
        self.rounds = tk.StringVar()
        self.minutes = tk.StringVar()
        self.cold = tk.BooleanVar()
        self.choice = tk.StringVar()
        self._closed_job = None
        self.choices = {"latest": "自训主线", "approved": "认可版本  v1700", "practice": "上次人工分支"}
        self.choices["recorded"] = "录制陪练  v" + str(c.read(h.RECORDED).get("version","—"))
        self.header()
        self.footer()
        body = rect(root, BG)
        body.pack(fill="both", expand=True, padx=24)
        self.right = rect(body, width=330)
        self.right.pack(side="right", fill="y", padx=(16, 0))
        self.right.pack_propagate(False)
        left = rect(body, BG)
        left.pack(side="left", fill="both", expand=True)
        self.canvas = tk.Canvas(left, bg=BG, highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda e: self.paint())
        self.canvas.bind("<Button-1>", self.click_canvas)
        self.canvas.bind("<Motion>", self.cursor)
        self.form()
        j = c.read(c.JOB)
        self.switch(j.get("mode", "mirror") if c.running(j) else "mirror", init=True)
        self.poll()

    def header(self):
        head = rect(self.root, BG, height=76)
        head.pack(fill="x", padx=24)
        head.pack_propagate(False)
        mark = tk.Canvas(head, bg=BG, width=40, height=44, highlightthickness=0)
        mark.pack(side="left")
        emblem(mark)
        title = rect(head, BG)
        title.pack(side="left", padx=(6, 32))
        label(title, "PVPBOT", 21, INK, True).pack(anchor="w")
        label(title, "火焰枪小刺内战", 12, SUB).pack(anchor="w")
        self.tabs = {}
        for k, name in c.MODES.items():
            tab = tk.Button(
                head,
                text=name,
                padx=20,
                pady=8,
                font=font(16, True),
                cursor="hand2",
                relief="flat",
                bd=0,
                highlightthickness=0,
                activebackground=LINE,
                activeforeground=INK,
                command=lambda key=k: self.switch(key),
            )
            tab.pack(side="left", padx=3)
            self.tabs[k] = tab
        for txt, fn in [("使用说明", self.help), ("工具", self.tools),
                        ("核验双机", self.probe), ("自训趋势", self.history)]:
            button(head, txt, fn, bg=BG, fg=SUB).pack(side="right", padx=3)

    def footer(self):
        foot = rect(self.root, BG, height=46)
        foot.pack(side="bottom", fill="x", padx=25)
        foot.pack_propagate(False)
        self.disk = label(foot, "", 13, SUB)
        self.disk.pack(side="right", padx=(14, 0))
        self.status = label(foot, "", 13, SUB)
        self.status.pack(side="left", fill="x", expand=True)
        self.status.bind("<Button-1>", lambda e: self.detail())
        self.status["cursor"] = "hand2"

    def form(self):
        self.title = label(self.right, "训练计划", 18, INK, True)
        self.title.place(x=21, y=17)
        self.badge = label(self.right, "", 13, ORANGE, True)
        self.badge.place(relx=1, x=-21, y=22, anchor="ne")
        self.fields = []
        for i, (txt, var) in enumerate([("最多轮数", self.rounds), ("限时 / 分钟", self.minutes)]):
            x = 22 + 150 * i
            label(self.right, txt, 13, SUB).place(x=x, y=60)
            ent = tk.Spinbox(
                self.right,
                from_=0 if i else 1,
                to=10080 if i else 999,
                increment=15 if i else 1,
                textvariable=var,
                font=font(20, True, NUM),
                fg=INK,
                bg=BG,
                disabledbackground=BG,
                disabledforeground=SUB,
                insertbackground=INK,
                relief="flat",
                bd=8,
                buttonbackground=LINE,
                highlightthickness=0,
            )
            ent.place(x=x, y=85, width=136, height=44)
            self.fields.append(ent)
        self.time_note = label(self.right, "0 分钟不限时，先到上限时结算当前轮", 13, SUB)
        self.time_note.place(x=22, y=138)
        self.origin = label(self.right, "", 14, INK, True)
        self.origin.place(x=22, y=175)
        self.source_button = button(self.right, "切换", self.choose, bg=LINE)
        self.source_button.place(x=240, y=168, width=68, height=32)
        divider = rect(self.right, LINE)
        divider.place(x=22, y=214, width=286, height=1)
        for i, (txt, var) in enumerate(
            [
                ("重开双机并自动入房", self.cold),
                ("每轮由 DeepSeek 复盘", self.flags["ds_round"]),
                ("异常唤醒 DeepSeek", self.flags["ds_fault"]),
                ("训练完成发送 PushPlus", self.flags["push_done"]),
                ("异常发送 PushPlus", self.flags["push_fault"]),
            ]
        ):
            check = tk.Checkbutton(
                self.right,
                text=txt,
                variable=var,
                font=font(14),
                anchor="w",
                bd=0,
                bg=PANEL,
                fg=INK,
                activebackground=PANEL,
                activeforeground=ORANGE,
                selectcolor=BG,
                highlightthickness=0,
                cursor="hand2",
                disabledforeground=SUB,
            )
            check.place(x=18, y=227 + 35 * i, width=290, height=32)
            self.fields.append(check)
        self.hint = label(self.right, "", 13, SUB, justify="left", wraplength=286)
        self.hint.place(x=22, y=402, width=286)
        self.action = button(self.right, "开始训练", self.action_click, bg=ORANGE, fg=BG, primary=True)
        self.action.place(x=22, rely=1, y=-113, width=286, height=46)
        self.secondary = button(self.right, "查看训练记录", self.secondary_click, bg=LINE)
        self.secondary.place(x=22, rely=1, y=-56, width=286, height=37)

    def store_form(self):
        self.cfg[self.mode] = dict(
            rounds=self.rounds.get(),
            minutes=self.minutes.get(),
            cold=self.cold.get(),
            choice=self.choice.get(),
            flags={k: v.get() for k, v in self.flags.items()},
        )

    def switch(self, mode, init=False):
        if not init and mode == self.mode:
            return
        if not init and not self.active:
            self.store_form()
        self.note = ""
        self.mode = mode
        for k, tab in self.tabs.items():
            tab.configure(bg="#382a25" if mode == k else BG, fg=ORANGE if mode == k else SUB)
        human = mode == "human"
        row = self.cfg.get(mode, {})
        self.rounds.set(row.get("rounds", 12 if human else 8))
        self.minutes.set(row.get("minutes", 60 if human else 0))
        self.cold.set(row.get("cold", False))
        self.choice.set(row.get("choice", "latest"))
        saved = c.read(s.OPTIONS)
        for k, v in self.flags.items():
            v.set(row.get("flags", saved).get(k, k.startswith("ds_")))
        self.seen = ""
        self.refresh_form()
        self.paint()

    def choose(self):
        if self.mode == "mirror":
            self.edit()
            return
        values = ["latest", "approved"] + (["practice"] if h.LAST.is_file() else [])
        if h.RECORDED.is_file():
            values.append("recorded")
        self.choice.set(
            values[(values.index(self.choice.get()) + 1) % len(values)]
            if self.choice.get() in values
            else "latest"
        )
        self.refresh_form()
        self.paint()

    def refresh_form(self):
        idle = not self.active and not self.pending and not self.busy
        for f in self.fields:
            f.config(state="normal" if idle else "disabled")
        own = self.job.get("mode") == self.mode and self.active
        if own and self.seen != self.job["key"]:
            opts = self.job["options"]
            self.rounds.set(opts["rounds"])
            self.minutes.set(self.job["minutes"])
            self.cold.set(self.job["cold"])
            self.choice.set(self.job["choice"])
            for k, var in self.flags.items():
                var.set(opts[k])
            self.seen = self.job["key"]
        if self.right.winfo_height() < 570:
            self.hint.place_forget()
        else:
            self.hint.place(x=22, y=410, width=286)
        self.title.config(text="本次计划" if own else "训练计划")
        self.badge.config(
            text="执行中" if own else ("已锁定" if not idle else "可编辑"), fg=MINT if own else SUB
        )
        self.action.config(
            text=("本轮后停止" if own else "返回运行任务")
            if self.active
            else (
                "正在启动…"
                if self.pending
                else ("开始人工陪练" if self.mode == "human" else "开始双机自训")
            ),
            state="normal" if (idle or self.active) else "disabled",
        )
        self.secondary.config(
            text="立即停止    F10" if self.active else "打开训练记录", fg=RED if self.active else INK
        )
        if self.mode == "human":
            self.origin.config(text="起点   " + self.choices[self.choice.get()])
            self.source_button.config(text="切换")
            self.hint.config(text=("高音开打，低音松键。记录游戏操作和双端画面，单独保存人工分支。"
                if self.choice.get()=="recorded" else "听高音开打，低音松键。主机实战与真人操作一起学习，单独存档。"))
        else:
            self.origin.config(text="续训主线    v" + str(self.latest.get("version", "—")))
            self.source_button.config(text="对手池")
            self.hint.config(text="默认沿用当前房间。每轮结算后保存模型，关闭窗口可继续训练。")
        self.source_button.config(state="normal" if idle else "disabled")

    def paint(self):
        cv = self.canvas
        W, H = cv.winfo_width(), cv.winfo_height()
        if W < 200 or H < 200:
            return
        cv.delete("all")
        s0 = self.state
        human = self.mode == "human"
        own = self.active and self.job.get("mode") == self.mode
        valid = own and s0.get("desk_job") == self.job.get("key")
        live = s0 if valid else {}
        last = self.latest
        tall = H > 604
        h1 = 238 if tall else 208
        h2 = h1 + 14
        h3 = h2 + (174 if tall else 147)
        y4 = h3 + 14
        box(cv, 0, 0, W, h1, PANEL, 16)
        box(cv, 0, h2, W, h3, PANEL, 16)
        box(cv, 0, y4, W, H, PANEL, 16)
        phase = live.get("phase", "准备启动" if own else "待机")
        if phase == "冻结测试" and live.get("model") and last.get("version"):
            phase = "冻结后测" if live["model"] > last["version"] else "冻结前测"
            if "_fixed_" in live.get("live_run", ""):
                phase = "冻结补测"
        if not self.active and self.job.get("mode") == self.mode:
            phase = self.job.get("phase", phase) if self.job.get("ended") else "进程已中断"
        if valid and time.time() - live.get("updated", time.time()) > 180:
            phase = "等待心跳"
        if own and (c.HOME / self.job["key"] / "finish").is_file():
            phase = "本轮后停止"
        if own and (d.ROOT / "runs/STOP").exists():
            phase = "停止中"
        tint = (MINT if own else SUB) if phase != "训练异常" else RED
        cv.create_oval(25, 24, 33, 32, fill=tint, outline="")
        line(cv, 43, 28, shortened(phase, 17), tint, 15, True)
        if own:
            end = self.job.get("deadline")
            msg = (
                "剩余 " + seconds(end - time.time())
                if end
                else "已运行 " + seconds(time.time() - self.job["started"])
            )
            if end and end < time.time():
                msg = "到时结算中"
        else:
            msg = "认可版本   v1700"
        line(cv, W - 24, 28, msg, SUB, 14, False, FONT, "e")
        model = last.get("version", "—")
        if human:
            if self.choice.get() == "approved":
                model = c.PIN
            if self.choice.get() == "practice":
                model = c.read(h.LAST).get("version", "—")
            if self.choice.get() == "recorded":
                model = c.read(h.RECORDED).get("version", "—")
        model = live.get("model") or model
        recent = (live.get("opponent_binding") or {}).get("frozen_pool")
        if not recent:
            try:
                recent = c.pool_view(last, self.course)
            except (KeyError, ValueError, TypeError):
                recent = last.get("frozen_pool", {})
        seat = recent.get("slot", 0)
        roster = recent.get("members", [])
        peer = live.get("opponent_version") or (roster[seat]["version"] if roster else "—")
        mid = W // 2
        y = 103 if tall else 87
        for sign, color, title, subtitle in [
            (-1, ORANGE, f"v{model}", "主机  /  学习方" if not human else "主机  /  人工训练分支"),
            (
                1,
                BLUE,
                "真人" if human else f"v{peer}",
                "陪练机  /  玩家操作"
                if human
                else ("陪练机  /  同版采样" if live.get('opponent_binding',{}).get('paired_training')
                      and live.get('phase')=='正在训练' else
                      "陪练机  /  冻结对手" if valid else "陪练机  /  下轮对手"),
            ),
        ]:
            x = mid + sign * W // 4
            line(
                cv,
                x,
                y,
                title,
                color,
                40 if not human or sign < 0 else 34,
                True,
                NUM if not human or sign < 0 else FONT,
                "center",
            )
            line(cv, x, y + 39 if tall else y + 33, subtitle, SUB, 13, False, FONT, "center")
        for off, col in [(-5, "#8c5b42"), (5, "#5c7292")]:
            cv.create_line(mid + off - 11, y + 21, mid + off + 12, y - 25, fill=col, width=2)
        box(cv, mid - 23, y - 12, mid + 23, y + 12, PANEL)
        line(cv, mid, y, "VS", INK, 16, True, NUM, "center")
        complete = live.get("completed", 0)
        total = self.job["options"]["rounds"] if own else 0
        done = live.get("games", 0)
        if own:
            desc = f"第 {live.get('round') or 1} / {total} 轮"
            if human:
                desc += f"    ·    已打 {done} 场    ·    {live.get('steps', 0)} 步"
            elif live.get("phase") == "冻结测试":
                desc += f"    ·    冻结已完成 {done} / 6 场"
            elif live.get("phase") == "正在训练":
                desc += f"    ·    训练已打 {done} 场    ·    {live_count(live):,} 步"
            else:
                desc += f"    ·    本轮已打 {done} 场"
            ratio = complete / max(total, 1)
            endmsg = f"已结算 {complete} 轮"
            if human and live.get("recording"):
                endmsg = f"录制开启  ·  已结算 {complete} 轮"
        else:
            desc = "双端复位后听提示音开打" if human else f"主线累计 {last.get('mirror_round', 0)} 轮"
            endmsg = ("录制游戏操作与画面" if self.choice.get()=="recorded" else "记录游戏操作，不录视频") if human else "每轮前后各测 6 场"
            ratio = 0
        line(cv, 25, h1 - 57, desc, INK, 14, True)
        line(cv, W - 25, h1 - 57, endmsg, SUB, 13, False, FONT, "e")
        box(cv, 25, h1 - 31, W - 25, h1 - 24, LINE, 4)
        if ratio or own:
            box(cv, 25, h1 - 31, 25 + max(8, (W - 50) * ratio), h1 - 24, ORANGE, 4)
        self.hit = []

        def link(y, txt, callback):
            line(cv, W - 23, y, txt, ORANGE, 13, True, FONT, "e")
            self.hit.append((W - 140, y - 16, W, y + 16, callback))

        if human:
            line(cv, 24, h2 + 27, "陪练机操作交接", INK, 17, True)
            line(cv, W - 23, h2 + 27, "仅主机学习", MINT, 13, True, FONT, "e")
            for i, (step, content) in enumerate(
                [
                    ("01", "松开按键，等待双机自动完成 E + 1 / 2 / 3 和锁定。"),
                    ("02", "高音响起后你来打，陪练机在交战期间不发招。"),
                    ("03", "低音响起即松键，等待下一局。按 F10 可随时结束。"),
                ]
            ):
                line(cv, 25, h2 + 62 + i * (35 if tall else 30), step, ORANGE, 15, True, NUM)
                line(cv, 58, h2 + 62 + i * (35 if tall else 30), content, SUB, 14)
        else:
            line(cv, 24, h2 + 27, "冻结对手池", INK, 17, True)
            line(cv, 136, h2 + 28, f"第 {seat + 1} / 8 席  ·  每八轮换池", SUB, 13)
            link(h2 + 27, "查看全部  ›" if self.active else "编辑轮换  ›", self.edit)
            tw = (W - 43) / 8
            for i, it in enumerate(roster):
                x = 22 + i * tw
                v = it["version"]
                active = v == peer
                color = ORANGE if active else INK
                cy = h2 + 53
                box(cv, x, cy, x + tw - 5, cy + (66 if tall else 54), "#402e24" if active else "#242d39", 8)
                line(
                    cv,
                    x + (tw - 5) / 2,
                    cy + (21 if tall else 17),
                    f"v{v}",
                    color,
                    16 if W >= 680 else 14,
                    True,
                    NUM,
                    "center",
                )
                tag = (
                    "当前"
                    if active and own
                    else "下轮"
                    if active
                    else "对照"
                    if i < 4
                    else "轮换"
                    if i < 6
                    else "快照"
                )
                line(
                    cv,
                    x + (tw - 5) / 2,
                    cy + (46 if tall else 38),
                    tag,
                    ORANGE if active else SUB,
                    12,
                    False,
                    FONT,
                    "center",
                )
            b = live.get("opponent_binding", {})
            alt = (b.get("training_alternate") or {}).get("version")
            extra = (
                f"训练逐局交替   v{b.get('opponent_version')}  /  v{alt}       冻结测试   v{b.get('opponent_version')}"
                if alt
                else "4 名固定对照     2 名历史轮换     2 名近期快照"
            )
            if b.get('paired_training'):
                extra = (f"双侧 PPO  v{b['paired_training']['version']}    主机 {live.get('host_steps',0)} 步"
                         f"   陪练 {live.get('peer_steps',0)} 步    考卷 v{b['opponent_version']}")
            line(cv, 24, h3 - 24, extra, SUB, 13)
        if human:
            rec = c.read(h.LAST)
            title = "人工分支记录"
            content = f"最近更新  v{rec.get('version', '—')}     主机 {rec.get('wins', 0)} 胜  {rec.get('losses', 0)} 负     {rec.get('games', 0)} 局"
            detail = (f"真人示范 {rec['demo_rows']} 步 · 已分开保留主机 PPO 和联合学习存档"
                      if rec.get('demo_rows') and rec.get('ppo_checkpoint')
                      else "人工陪练独立存档    ·    不会自动覆盖机械训练主线")
            score = f"{sum(row['games'] for row in live.get('results', [])) + (0 if complete == live.get('round') else done)} 局"
            scorelabel = "本次累计"
        else:
            title = "最近冻结成绩"
            score = f"{last.get('outcomes', {}).get('win', 0)} / {last.get('games', 6)}"
            scorelabel = "主机胜局"
            content = f"v{last.get('version', '—')}   对   v{last.get('opponent_version', '—')}      场均净伤害   {last.get('mean_raw_hp', 0):+.0f}"
            detail = "上一轮已结算    ·    训练场次不计入冻结成绩"
            advice = s0.get("last_advice")
            if isinstance(advice, dict) and advice.get("summary"):
                detail = "DS    " + advice["summary"]
        line(cv, 24, y4 + 27, title, INK, 17, True)
        link(y4 + 27, "逐轮详情  ›" if human else "逐场详情  ›", self.results)
        show_games = not human and H - y4 >= 148
        y5 = y4 + (H - y4 + 39 - (50 if show_games else 0)) // 2
        line(cv, 25, y5 - 11, score, MINT, 29, True, NUM)
        line(cv, 26, y5 + 20, scorelabel, SUB, 12)
        cv.create_line(132, y5 - 29, 132, y5 + 30, fill=LINE)
        line(cv, 153, y5 - 16, content, INK, 15, True)
        line(cv, 153, y5 + 16, shortened(detail, max(24, (W - 177) // 13)), SUB, 13)
        if show_games and last.get("exam"):
            try:
                games = scorecard(last["exam"])
            except (OSError, ValueError, KeyError, IndexError):
                return
            step = (W - 42) / 6
            for idx, g in enumerate(games[:6]):
                color, word = {
                    "win": (MINT, "胜"),
                    "loss": (RED, "负"),
                    "simultaneous_death": (SUB, "同归"),
                    "timeout": (SUB, "超时"),
                }.get(g["outcome"], (SUB, "平"))
                x = 24 + idx * step
                box(cv, x, H - 48, x + step - 7, H - 16, "#242d39", 7)
                line(cv, x + 10, H - 32, f"{idx + 1:02}", SUB, 12, True, NUM)
                line(cv, x + step - 18, H - 32, word, color, 14, True, FONT, "e")

    def cursor(self, e):
        self.canvas["cursor"] = (
            "hand2" if any(a <= e.x <= x and b <= e.y <= y for a, b, x, y, _ in self.hit) else ""
        )

    def click_canvas(self, e):
        for a, b, x, y, fn in self.hit:
            if a <= e.x <= x and b <= e.y <= y:
                fn()
                return

    def action_click(self):
        if self.active:
            if self.mode != self.job.get("mode"):
                self.switch(self.job["mode"])
                return
            c.finish(self.job)
            self.note = "已安排本轮结算后停止"
            return
        self.start()

    def secondary_click(self):
        if self.active:
            c.stop()
            self.note = "停止信号已发送，等待两端松键"
        else:
            os.startfile(d.STATE)

    def start(self, manual=True, cold=None):
        if self.active or self.pending or self.busy:
            return
        try:
            self.store_form()
            row = self.cfg[self.mode]
            req = c.request(
                self.mode,
                int(row["rounds"]),
                int(row["minutes"]),
                row["flags"],
                cold=row["cold"] if cold is None else cold,
                choice=row["choice"],
                manual=manual,
            )
            d.save(c.SETTINGS, self.cfg)
            proc = c.launch(req)
            self.pending = (req["key"], proc)
            self.note = "任务已提交，正在核验双机"
            self.refresh_form()
        except Exception as exc:
            messagebox.showerror("训练计划", str(exc), parent=self.root)

    def poll(self):
        try:
            self.job = c.read(c.JOB)
            self.active = c.running(self.job)
            if self.job.get("ended") and self._closed_job != self.job["key"]:
                self._closed_job = self.job["key"]
                self.note = ""
                self.seen = ""
            if self.pending:
                key, proc = self.pending
                if self.job.get("key") == key or proc.poll() is not None:
                    self.pending = None
                    err = c.read(c.HOME / key / "failure.json")
                    self.note = err.get("error", "")
                    if not self.note and self.job.get("key") != key:
                        self.note = "未启动，查看任务目录中的 runner.log"
            self.latest = c.read(s.LATEST) or self.latest
            self.state = c.read(h.CURRENT if self.mode == "human" else s.CURRENT)
            self.course = c.read(c.m.SELFPLAY) or self.course
            while not self.queue.empty():
                msg = self.queue.get()
                self.note = msg
                self.busy = False
            self.refresh_form()
            free = shutil.disk_usage(d.ROOT).free / 2**30
            self.disk.config(
                text=f"D 盘   {free:.1f} GiB 可用     /     预留 24 GiB", fg=SUB if free > 40 else RED
            )
            note = self.note or self.job.get("error") or self.job.get("reason")
            if not note:
                if self.active:
                    when = self.job["deadline"]
                    note = (
                        "任务运行中    ·    "
                        + (
                            "截止 " + time.strftime("%m 月 %d 日 %H:%M", time.localtime(when))
                            if when
                            else "按目标轮数结算"
                        )
                        + "    ·    关闭窗口继续训练"
                    )
                else:
                    note = "F10 紧急停止     ·     " + (
                        "DeepSeek 已配置" if d.KEY.exists() else "DeepSeek 未配置"
                    )
            self.message = str(note)
            self.status.config(
                text=shortened(str(note).replace("\n", " "), 62), fg=RED if self.job.get("error") else SUB
            )
            self.paint()
        except Exception as exc:
            self.status.config(text=str(exc)[:72], fg=RED)
        self.root.after(1500, self.poll)

    def detail(self):
        messagebox.showinfo(
            "任务状态", self.message + "\n\n" + str(c.HOME / self.job.get("key", "")), parent=self.root
        )

    def probe(self):
        if self.active or self.pending or self.busy:
            self.note = "已有任务，核验会在空闲时开放"
            return
        self.busy = True
        self.note = "正在验证主机与已配对陪练节点"

        def work():
            try:
                co = d.Coordinator(lambda e: None)
                co.probe()
                self.queue.put("双机节点、桌面与控制权核验通过。房间及角色在开训时检查。")
            except Exception as error:
                self.queue.put(str(error))

        threading.Thread(target=work, daemon=True).start()
        self.refresh_form()

    def edit(self):
        latest = c.read(s.LATEST)
        course = c.read(c.m.SELFPLAY)
        spec = course["frozen_pool"]
        ro = self.active or self.busy or self.pending
        w = modal(self.root, "冻结对手池", "680x490")
        title = ("同版双侧训练，每轮抽一名冻结对手做前后测试" if course.get("paired_sampling")
                 else "轮换冻结陪练，每轮用同一名对手做前后测试")
        label(w, title, 20, INK, True).pack(anchor="w", padx=25, pady=(21, 7))
        label(w, "四名固定对照每期出场。两组历史版本各取一名，八轮后顺次轮换。", 14, SUB).pack(
            anchor="w", padx=25
        )
        inputs = []
        for title, vers in zip(
            ["固定对照  /  4 名", "历史轮换 A  /  至少 2 名", "历史轮换 B  /  至少 2 名"], roster_rows(spec)
        ):
            label(w, title, 13, BLUE, True).pack(anchor="w", padx=25, pady=(15, 5))
            entry = tk.Entry(
                w,
                font=font(17, True, NUM),
                bg=PANEL,
                fg=INK,
                relief="flat",
                bd=8,
                insertbackground=ORANGE,
                readonlybackground=PANEL,
            )
            entry.insert(0, "   ".join(str(v) for v in vers))
            entry.pack(fill="x", padx=25)
            inputs.append(entry)
            if ro:
                entry["state"] = "readonly"
        label(
            w,
            "运行中只读。可停训后修改。"
            if ro
            else "输入版本号，用空格分隔。保存后下一轮开始新周期，自动保留两个快照席位。",
            13,
            SUB,
        ).pack(anchor="w", padx=25, pady=(16, 4))
        bar = rect(w, BG)
        bar.pack(fill="x", padx=25, pady=12)

        def available():
            z = modal(w, "可用冻结编号", "530x335")
            text = tk.Text(
                z, bg=PANEL, fg=INK, bd=14, relief="flat", wrap="word", font=font(16), spacing3=6
            )
            text.pack(fill="both", expand=True)
            past = latest["frozen_pool"]["members"][7]["version"]
            text.insert(
                "1.0",
                "  ".join(
                    map(
                        str,
                        sorted(
                            [v for v in c.catalog(self.course) if v < latest["version"] and v != past],
                            reverse=True,
                        ),
                    )
                ),
            )
            text["state"] = "disabled"

        def commit():
            try:
                rows = [
                    [
                        int(v.removeprefix("v"))
                        for v in field.get().replace(",", " ").replace("，", " ").split()
                    ]
                    for field in inputs
                ]
                if rows != roster_rows(spec):
                    c.save_pool(rows, latest["mirror_round"])
                    self.note = "已核验并保存，新轮换从下一轮开始"
                w.destroy()
            except Exception as exc:
                messagebox.showerror("对手池未修改", str(exc), parent=w)

        button(bar, "查看可用版本", available).pack(side="left")
        button(
            bar, "关闭" if ro else "保存并核验", w.destroy if ro else commit, bg=ORANGE, fg=BG, primary=True
        ).pack(side="right")

    def results(self):
        try:
            if self.mode == "human":
                results = self.state.get("results", [])
                msg = "\n".join(
                    f"人工 v{r['version']}     {r['games']} 场    主机 {r['wins']} 胜  {r['losses']} 负    {r['steps']} 步"
                    for r in results[-12:]
                )
                messagebox.showinfo("人工分支近 12 轮", msg or "尚未结算完整一轮。", parent=self.root)
                return
            row = self.latest
            text = [f"v{row['version']}  对  v{row['opponent_version']}      胜率 {row['win_rate']:.0%}\n"]
            for i, game in enumerate(scorecard(row["exam"]), 1):
                result = {
                    "win": "胜",
                    "loss": "负",
                    "timeout": "超时",
                    "simultaneous_death": "同归",
                    "draw": "平",
                }.get(game["outcome"], game["outcome"])
                text.append(
                    f"第 {i} 场   {result}     造成 {game['damage_dealt']:.0f}     承受 {game['damage_taken']:.0f}"
                )
            rate = (row.get("throughput") or {}).get("ppo_steps_per_hour")
            if rate:
                text.append(f"\n含测试及重试，每小时约 {rate:.0f} 个训练步。")
            messagebox.showinfo("最近冻结后测", "\n".join(text), parent=self.root)
        except Exception as exc:
            messagebox.showerror("读取战绩", str(exc), parent=self.root)

    def history(self):
        rows = c.fixed_history(self.latest, self.course)
        seeds = self.course["frozen_pool"]["seeds"][:4]
        w = modal(self.root, "自训趋势", f"792x{222 + max(1, len(rows)) * 32}")
        label(w, "固定对照  /  最近完整周期", 20, INK, True).pack(anchor="w", padx=24, pady=(18, 6))
        label(w, "每轮后测 6 场，按同一组对手与血量筛选。每行汇总四个相邻主机版本。",
              14, SUB).pack(anchor="w", padx=24)
        chart = tk.Canvas(w, bg=PANEL, highlightthickness=0, height=62 + max(1, len(rows)) * 32)
        chart.pack(fill="x", padx=24, pady=16)
        cols = [22, 201, 275, 349, 423, 513, 632]
        titles = ["主机版本", *[f"v{x['version']}" for x in seeds], "合计胜场", "净削血比例"]
        for x, name in zip(cols, titles):
            line(chart, x, 25, name, SUB, 13, True)
        for n, row in enumerate(rows):
            y = 58 + n * 32
            line(chart, cols[0], y, f"v{row['first']} – v{row['last']}", INK, 15, True, NUM)
            for x, score in zip(cols[1:5], row["wins"]):
                line(chart, x, y, f"{score} / 6", BLUE, 14, True, NUM)
            line(chart, cols[5], y, f"{sum(row['wins'])} / 24", ORANGE, 15, True, NUM)
            line(chart, cols[6], y, f"{row['net']:+.1%}", MINT if row["net"] >= 0 else RED, 15, True, NUM)
        if not rows:
            line(chart, 22, 58, "等待同一周期的四名固定对手完成测试。", SUB)
        label(w, "净削血比例按双方各自的开局血量折算。此表反映自训走势，真人对局另计。",
              13, SUB).pack(anchor="w", padx=24)

    def tools(self):
        w = modal(self.root, "训练工具", "440x336")
        label(w, "训练工具", 20, INK, True).pack(anchor="w", padx=22, pady=(20, 8))

        def key():
            value = simpledialog.askstring("DeepSeek", "更换本机保存的 API 密钥", parent=w, show="*")
            if value:
                try:
                    d.desk_assistant.save_key(d.KEY, value.strip())
                    self.note = "DeepSeek 密钥已保存"
                except Exception as exc:
                    messagebox.showerror("未保存", str(exc), parent=w)

        def records():
            path = c.HOME / self.job.get("key", "")
            os.startfile(path if path.exists() else d.STATE)

        def evidence():
            os.startfile(d.ROOT / "runs/live/mirror1700_human01")

        for txt, cmd in [
            ("本次任务日志", records),
            ("v1700  真人六场记录", evidence),
            ("当前模型目录", lambda: os.startfile(self.latest["checkpoint"])),
            ("设置 DeepSeek 密钥", key),
        ]:
            button(w, txt, cmd).pack(fill="x", padx=22, pady=5)
        label(w, "密钥保存在本机。复盘只发送精简统计。", 13, SUB).pack(anchor="w", padx=22, pady=12)

    def help(self):
        os.startfile(d.STATE / "火焰枪小刺训练台.txt")


def main():
    parser = argparse.ArgumentParser()
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--start-saved", action="store_true")
    flags.add_argument("--prepare-and-start", action="store_true")
    args = parser.parse_args()
    lock = WindowsControlMutex("Global\\PVPBOT2_DESK_UI_V1")
    root = tk.Tk()
    try:
        try:
            lock.acquire()
        except RuntimeError:
            root.withdraw()
            messagebox.showinfo("PVPBOT", "训练台已经打开。")
            return
        app = App(root)
        if args.start_saved or args.prepare_and_start:
            root.after(500, lambda: app.start(manual=False, cold=args.prepare_and_start))
        root.mainloop()
    finally:
        lock.close()
