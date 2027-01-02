"""A single-player-side, opt-in collector panel with no hidden recording mode."""
from __future__ import annotations

import os
from pathlib import Path
import queue
import sys
import threading
import time

HERE=Path(__file__).resolve().parent
BASE=HERE.parent if HERE.name=="app" else HERE
if HERE.name=="app":
    for k,d in [("TCL_LIBRARY","tcl8.6"),("TK_LIBRARY","tk8.6")]:
        os.environ[k]=str(BASE/"runtime"/"tcl"/d)
else:
    sys.path.insert(0,str(HERE.parents[1]))

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from duel_data import LOCAL, REASONS, export_session, read_local, encoded, summary, preview_stats
from duel_session import Game, capture, duel_keys
import ui_language as ui
from ui_language import T,caption
ui.init(BASE)

INK="#172940"
GREEN="#087764"
MUTED="#50637A"
LIGHT="#F2F6F9"
RED="#B03932"
FONT="Microsoft YaHei UI"

def button(parent,text,call,primary=False,**kw):
    return tk.Button(parent,text=text,command=call,font=(FONT,10,"bold" if primary else "normal"),
                     bg=GREEN if primary else "#E8EEF4",fg="white" if primary else INK,
                     activebackground="#D3E8E6",activeforeground=INK,relief="flat",
                     cursor="hand2",bd=0,padx=13,pady=7,**kw)

def text(parent,label,size=10,color=INK,bold=False,**kw):
    return tk.Label(parent,text=label,bg=parent.cget("bg"),fg=color,anchor="w",justify="left",
                    font=(FONT,size,"bold" if bold else "normal"),**kw)

def paths(directory):
    if not directory.exists():return []
    if directory.is_symlink() or directory.is_junction():raise ValueError
    return sorted((p for p in directory.iterdir() if LOCAL.fullmatch(p.name) and
                   p.is_file() and not p.is_symlink()),key=lambda p:p.stat().st_mtime,reverse=True)

DATA_FOLDER="真人对战数据"

class Panel:
    def __init__(self,root,directory,*,listen=False):
        self.root=root
        self.directory=directory
        scale=float(root.tk.call("tk","scaling"))
        root.tk.call("tk","scaling",min(scale,max(1.0,(root.winfo_screenheight()-315)/260),
                                             max(1.0,(root.winfo_screenwidth()-130)/425)))
        root.title("PVPBOT   ·   玩家对战采集器")
        root.configure(bg=LIGHT)
        self.closed=False
        self.busy=False
        self.events=queue.Queue()
        self.worker=None
        self.listen=listen
        self.configuring=False
        try:self.layout=duel_keys.read_layout(BASE,"player")
        except (ValueError,OSError):self.layout=None
        self.records={}
        self.last_message=""
        self.stop_requested=False
        header=tk.Frame(root,bg=INK,padx=24,pady=14)
        header.pack(fill="x")
        text(header,"玩家对战采集器",17,"white",True).pack(side="left")
        text(header,"PVPBOT   /   仅本地保存   ·   1.1",10,"#A5E4CF",True).pack(side="right")
        card=tk.Frame(root,bg="white",padx=18,pady=12)
        card.pack(fill="x",padx=18,pady=(14,8))
        self.head=text(card,"仅在双方同意时按 F11 开始   ·   F10 停止并保存",13,GREEN,True)
        self.head.pack(anchor="w")
        text(card,"仅限双方同意的私房对战。游戏在前台即可开始会话，锁定玩家后自动采集。失锁或切出时暂停。",10).pack(anchor="w",pady=(9,2))
        text(card,"只保存游戏战斗操作、双方血量、动画和相对位置等。打开聊天或菜单前请先停录。",10).pack(anchor="w")
        text(card,"不录桌面或账号，不接管角色。数据仅存本机，是否分享由你决定。",10).pack(anchor="w",pady=(2,8))
        row=tk.Frame(card,bg="white")
        row.pack(fill="x")
        self.stopbtn=button(row,"停止并保存",self.stop,state="disabled")
        self.stopbtn.pack(side="left")
        self.keybtn=button(row,"键位设置",self.configure_keys)
        self.keybtn.pack(side="left",padx=8)
        text(row,"先核对本机游戏键位，录制中不可改。",10,MUTED).pack(side="right")
        self.status=text(root,"尚未录制   ·   等待游戏",10,GREEN,True,wraplength=640)
        self.status.pack(fill="x",padx=26,pady=(0,8))
        archive=tk.Frame(root,bg="white",padx=18,pady=12)
        archive.pack(fill="both",expand=True,padx=18,pady=(0,10))
        sub=tk.Frame(archive,bg="white")
        sub.pack(fill="x",pady=(0,7))
        text(sub,"真人对战数据",12,INK,True).pack(side="left")
        text(sub,"每行一次会话，导出一个压缩包",9,MUTED).pack(side="right")
        body=tk.Frame(archive,bg="white")
        body.pack(expand=True,fill="both")
        cols=["date","code","segments","size"]
        tree=self.tree=ttk.Treeview(body,columns=cols,show="headings",height=5,selectmode="extended")
        style=ttk.Style()
        if "clam" in style.theme_names():style.theme_use("clam")
        style.configure("Treeview",rowheight=max(25,round(17*float(root.tk.call("tk","scaling")))),font=(FONT,10),foreground=INK,background="white")
        style.configure("Treeview.Heading",padding=5,font=(FONT,9),foreground=MUTED,background=LIGHT)
        style.map("Treeview",background=[("selected",GREEN)],foreground=[("selected","white")])
        for key,title,width in zip(cols,["本机保存时间","会话编号","片段数","大小"],[180,150,90,100]):
            tree.heading(key,text=title)
            tree.column(key,width=width,anchor="center")
        bar=ttk.Scrollbar(body,orient="vertical",command=tree.yview)
        tree.configure(yscrollcommand=bar.set)
        bar.pack(side="right",fill="y")
        tree.pack(fill="both",expand=True)
        tree.bind("<Double-1>",lambda _:self.preview())
        row=tk.Frame(archive,bg="white")
        row.pack(fill="x",pady=(9,0))
        self.previewbtn=button(row,"预览",self.preview)
        self.previewbtn.pack(side="left")
        self.deletebtn=button(row,"删除本机记录",self.remove)
        self.deletebtn.pack(side="left",padx=8)
        self.exportbtn=button(row,"导出会话",self.export,True)
        self.exportbtn.pack(side="right")
        def refresh():
            for key,title in zip(cols,["本机保存时间","会话编号","片段数","大小"]):
                tree.heading(key,text=T(title))
        text(root,"自愿提交三期数据  ·  请手动发送导出的 ZIP 到 2206053069@qq.com  ·  不自动上传",9,MUTED).pack(anchor="w",padx=22,pady=(0,11))
        self.lang=ui.switch(header,root,BASE,refresh)
        ui.translate(root)
        refresh()
        self.controls=(self.lang,self.previewbtn,self.deletebtn,self.exportbtn,self.keybtn)
        self.overlay=tk.Toplevel(root)
        self.overlay.withdraw()
        self.overlay.overrideredirect(True)
        self.overlay.attributes("-topmost",True)
        self.overlay.attributes("-alpha",0.0)
        self.overlay.geometry("+18+20")
        self.banner=tk.Label(self.overlay,bg=GREEN,fg="white",font=(FONT,11,"bold"),padx=14,pady=8)
        self.banner.pack(fill="both")
        if self.listen:
            # Map the banner once while opening the panel. Mapping a new window
            # after an in-game F11 can steal focus from the foreground game.
            self.overlay.attributes("-disabled",True)
            self.overlay.deiconify()
        self.reload()
        root.update_idletasks()
        for height in (4,3,2,1):
            if root.winfo_reqheight()+95<=root.winfo_screenheight():
                break
            tree.configure(height=height)
            root.update_idletasks()
        root.minsize(root.winfo_reqwidth(),root.winfo_reqheight())
        root.protocol("WM_DELETE_WINDOW",self.close)
        self.refresh_keys()
        if self.listen:self.wait()
        root.after(50,self.poll)

    def refresh_keys(self):
        if not self.layout:
            self.notice("键位配置无效。请打开「键位设置」重新保存。",True)
            return
        caption(self.head,self.layout.describe("仅在双方同意时按 F11 开始   ·   F10 停止并保存"))
        self.root.bind("<"+self.layout.values["stop"]+">",lambda _:self.stop())

    def configure_keys(self):
        if self.busy or self.closed or self.configuring:return
        self.configuring=True
        if self.worker:self.flag.set()
        try:
            if self.layout:self.root.unbind("<"+self.layout.values["stop"]+">")
            self.layout=duel_keys.editor(self.root,BASE,"player",self.layout)
            self.last_message=""
            self.refresh_keys()
        finally:
            self.configuring=False
        if self.listen:self.wait()

    def notice(self,msg,bad=False):
        caption(self.status,msg,fg=RED if bad else GREEN)

    def directories(self):
        if self.directory.name==DATA_FOLDER:
            return self.directory,self.directory.parent/"recordings"
        return self.directory,

    def reload(self):
        self.tree.delete(*self.tree.get_children())
        self.records.clear()
        grouped={}
        for directory in self.directories():
            try:
                for path in paths(directory):
                    try:code=summary(path)["session_code"]
                    except Exception:code=None
                    key=(directory,code or path)
                    grouped.setdefault(key,[]).append(path)
            except Exception:self.notice(REASONS["storage"],True)
        for (_,code),files in grouped.items():
            try:
                stamp=time.strftime("%Y-%m-%d  %H:%M:%S",time.localtime(files[0].stat().st_mtime))
                size=sum(p.stat().st_size for p in files)
                name=code if isinstance(code,str) else T("无法读取")
                item=self.tree.insert("","end",values=(stamp,name,len(files),f"{size/1024:.1f} KB"))
                self.records[item]=files
            except OSError:self.notice(REASONS["storage"],True)
        if self.records:self.tree.selection_set(next(iter(self.records)))

    def set_busy(self,value):
        self.busy=value
        for control in self.controls:control.configure(state="disabled" if value else "normal")
        self.stopbtn.configure(state="normal" if value else "disabled")

    def wait(self):
        if self.closed or self.worker is not None or self.configuring or not self.layout:return
        self.flag=threading.Event()
        self.stop_requested=False
        def send(status,value):self.events.put((status,value))
        layout=self.layout
        def work():
            try:result=capture(self.directory,self.flag,send,factory=lambda:Game(layout))
            except Exception:result="error",0
            send("end",result)
        self.worker=threading.Thread(target=work,name="player_session",daemon=False)
        self.worker.start()

    def poll(self):
        while not self.events.empty():
            key,value=self.events.get_nowait()
            if key=="end":
                self.worker.join()
                self.worker=None
                self.overlay.attributes("-alpha",0.0)
                self.set_busy(False)
                reason,saved=value
                if self.closed:
                    self.root.destroy()
                    return
                self.reload()
                if self.configuring or not self.layout:continue
                self.last_message=f"{REASONS[reason]}   ·   已保存 {saved} 段   ·   "
                self.notice(self.last_message+self.layout.describe("等待 F11"),reason not in ("manual","cancel"))
                if self.listen:self.root.after(150,self.wait)
                continue
            if self.stop_requested or self.configuring or not self.layout:continue
            if key=="armed":
                self.notice(self.last_message+self.layout.describe("已就绪   ·   在游戏内按 F11 开始会话"))
                continue
            if key=="waiting":
                self.notice(self.last_message+"等待《艾尔登法环》   ·   请只开启一个游戏进程")
                continue
            if key=="start":
                self.last_message=""
                self.set_busy(True)
                self.overlay.attributes("-alpha",1.0)
                msg="会话已开启   ·   等待锁定对手   ·   F10 停止"
            elif key=="live":
                number,seconds=value
                msg=f"正在采集   ·   片段 {number}   {seconds//60:02d}:{seconds%60:02d}   ·   F10 停止"
            elif key=="pause":
                reason,saved=value
                if saved:
                    hint="请解除后重新锁定" if reason=="menu" else "等待回到游戏并锁定原对手"
                    msg=f"已暂停   ·   {hint}   ·   已存 {saved} 段   ·   F10 停止"
                else:
                    msg="会话已开启   ·   回到游戏并锁定对手后自动采集   ·   F10 停止"
            else:msg=f"正在保存片段 {value}   ·   F10 停止"
            msg=self.layout.describe(msg)
            caption(self.banner,msg,bg="#A72927" if key=="live" else INK)
            self.notice(msg)
        self.root.after(50,self.poll)

    def stop(self):
        if self.worker and self.busy:
            self.stop_requested=True
            self.flag.set()
            self.notice("正在停止并保存本次会话。")
            caption(self.banner,"停止中",bg=INK)

    def close(self):
        self.closed=True
        if self.worker:
            self.stop_requested=True
            self.flag.set()
        else:self.root.destroy()

    def selected(self):
        selection=self.tree.selection()
        if not selection or self.busy:return None
        if len(selection)>1:
            self.notice("预览或删除时请只选一次会话。",True)
            return None
        return self.records[selection[0]]

    def preview(self):
        files=self.selected()
        if not files:return
        try:files=sorted(files,key=lambda p:summary(p)["round"])
        except Exception:return self.notice("会话格式异常，无法预览。",True)
        modal=tk.Toplevel(self.root)
        modal.title("本机会话预览")
        modal.geometry("780x460")
        modal.configure(bg=LIGHT)
        row=tk.Frame(modal,bg=LIGHT)
        row.pack(fill="x",padx=12,pady=8)
        selector=ttk.Combobox(row,state="readonly",width=13,values=[T(f"片段 {i+1}") for i in range(len(files))])
        selector.current(0)
        selector.pack(side="left")
        title=text(row,"",11,INK,True)
        title.pack(side="left",padx=10)
        stats=text(modal,"",9,GREEN,wraplength=742)
        stats.pack(anchor="w",padx=14,pady=(0,4))
        text(modal,"显示每段的开头和结尾。按键代表操作意图，实际招式由动画判定。",9,MUTED).pack(anchor="w",padx=14)
        view=tk.Text(modal,wrap="char",font=("Consolas",10),padx=10,pady=10,bg="white",fg=INK)
        view.pack(fill="both",expand=True,padx=12,pady=12)
        def show(event=None):
            view.configure(state="normal")
            view.delete("1.0","end")
            caption(stats,"")
            try:
                rows=read_local(files[selector.current()])
                h,end=rows[0],rows[-1]
                caption(title,f"{h['session_code']}   ·   {end['frames']} 帧   ·   {end['t_us']/1e6:.2f} 秒   ·   {REASONS[end['reason']]}")
                details=preview_stats(rows)
                def hp(pair):return f"{pair[0]} / {pair[1]}" if pair else "未判定"
                counts="   ".join(f"{label} {details['presses'][key]}" for key,label in
                                  duel_keys.LABELS.items() if key in details["presses"])
                caption(stats,f"血量（本机 / 对手）   {hp(details['first'])} → {hp(details['last'])}"
                              f"   ·   终局读数 {hp(details['terminal'])}"
                              f"   ·   双方动画时钟 {details['timed']} / {end['frames']}\n"
                              f"动作意图计数   {counts or '0'}")
                lines=rows if len(rows)<=24 else [*rows[:18],None,*rows[-6:]]
                view.insert("1.0","\n\n".join(encoded(r).decode("ascii").strip() if r else "…" for r in lines))
            except Exception:caption(title,"该片段数据异常，无法预览。")
            view.configure(state="disabled")
        selector.bind("<<ComboboxSelected>>",show)
        modal.transient(self.root)
        ui.translate(modal)
        show()

    def remove(self):
        files=self.selected()
        if not files:return
        if not messagebox.askyesno(T("删除本机会话"),T(f"永久删除该会话的 {len(files)} 个本机片段？已导出的文件不受影响。"),default="no"):return
        try:
            for path in files:
                if (path.parent not in self.directories() or not LOCAL.fullmatch(path.name)
                        or path.is_symlink() or path.parent.is_junction() or path.parent.is_symlink()):
                    raise ValueError
            for path in files:path.unlink()
        except Exception:
            self.reload()
            return self.notice("删除未完成，请检查本机文件。",True)
        self.reload()
        self.notice("本机会话已删除。")

    def export(self):
        if self.busy:return
        selected=[self.records[i] for i in self.tree.selection()]
        if not selected:return
        target=filedialog.askdirectory(title=T("选择会话压缩包的保存文件夹"))
        if not target:return
        try:
            if any(Path(target).resolve()==p.resolve() for p in self.directories()):
                return self.notice("请另选目录，避免混淆本机记录和已导出的副本。",True)
            saved=skipped=failed=0
            for files in selected:
                try:export_session(files,target)
                except FileExistsError:skipped+=1
                except Exception:failed+=1
                else:saved+=1
        except Exception:return self.notice("无法访问该目录。",True)
        self.notice(f"已导出 {saved} 个会话   ·   同名跳过 {skipped} 个   ·   失败 {failed} 个   ·   未上传",bool(skipped or failed))

def main():
    import ctypes as c
    from ctypes import wintypes as w
    if os.name!="nt":raise SystemExit("Windows x64 only")
    kernel=c.WinDLL("kernel32",use_last_error=True)
    kernel.CreateMutexW.argtypes=(c.c_void_p,w.BOOL,w.LPCWSTR)
    kernel.CreateMutexW.restype=w.HANDLE
    token=kernel.CreateMutexW(None,False,r"Local\PVPBOT_DuelHotkeys_2254")
    if not token or c.get_last_error()==183:
        messagebox.showinfo(T("玩家采集器"),T("请先关闭本机的代打面板或其他采集器。两个软件不能在同一台电脑上同时运行。"))
        return
    root=tk.Tk()
    Panel(root,BASE/DATA_FOLDER,listen=True)
    root.mainloop()

if __name__=="__main__":
    main()
