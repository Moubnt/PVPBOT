"""Private duels. Hotkeys stay dormant until the model and game reader are ready."""
import ctypes
from ctypes import wintypes
import os
import queue
import secrets
import sys
import threading
import tkinter as tk
from tkinter import ttk, messagebox
import portable_binding as binding
import duel_keys
import ui_language as ui
from ui_language import T,caption
ui.init(binding.ROOT)
from pvpbot2 import duel_assist as duel

BG='#101921'
CARD='#1c2935'
INK='#ebf1f7'
DIM='#afbfcd'
ACCENT='#5bdec0'
DANGER='#ff7474'
OFF='#8292a0'
RECORDS=duel.OUTPUT/'模型对战数据'


class Panel:
    def __init__(self,root):
        self.root=root
        try:self.layout=duel_keys.read_layout(binding.ROOT,"runner")
        except (ValueError,OSError):self.layout=None
        self.worker=None
        self.closing=False
        self.events=queue.Queue()
        root.title('PVPBOT  ·  私人对练')
        root.configure(bg=BG)
        root.protocol('WM_DELETE_WINDOW',self.close)
        root.resizable(True,False)
        root.option_add('*Font',('Microsoft YaHei UI',10))
        self.version=tk.StringVar()
        self.share=tk.BooleanVar(value=True)
        self.status=ui.DisplayVar(value='选择版本后点「载入模型」。换版本请先卸载当前模型。')
        self.frame_note=ui.DisplayVar(value=self.local_frames())
        self.message=ui.DisplayVar()
        self.score=ui.DisplayVar(value='模型  0   ·   玩家  0   ·   同归  0')
        self.record_enabled=threading.Event()
        def block(col=BG):
            w=tk.Frame(root,bg=col,padx=18,pady=11)
            w.pack(fill='x',padx=18,pady=5)
            return w
        def label(w,t='',color=INK,size=10,**kw):
            return tk.Label(w,bg=w['bg'],fg=color,text=t,anchor='w',justify='left',
                            font=('Microsoft YaHei UI',size),**kw)
        def button(w,t,fn,shade=CARD,fg=INK):
            return tk.Button(w,text=t,command=fn,bg=shade,fg=fg,activebackground='#c4ebdf',
                             activeforeground=BG,relief='flat',padx=13,pady=6,cursor='hand2')
        top=block()
        label(top,'PVPBOT    /    私人对练',ACCENT,16).pack(side='left')
        self.lang=ui.switch(top,root,binding.ROOT,self.refresh_language)
        self.badge=label(top,'未载入',DIM,11)
        self.badge.pack(side='right')
        bar=block(CARD)
        self.styles=styles={2254:'进攻版',2255:'保守版'}
        offered=sorted(binding.VERSIONS,key=lambda v:(v!=2254,v))
        self.models={f'V{v}  {T(styles.get(v, "自定义版"))}':v for v in offered}
        self.picker=ttk.Combobox(bar,width=21,textvariable=self.version,state='readonly',
                                 values=list(self.models))
        self.picker.grid(row=0,column=0,padx=(0,14))
        if offered:self.picker.current(0)
        self.start_btn=button(bar,'载入模型',self.start,ACCENT,BG)
        self.start_btn.grid(row=0,column=1)
        self.stop_btn=button(bar,'卸载模型',self.stop,'#35475a')
        self.stop_btn.grid(row=0,column=2,padx=10)
        self.stop_btn.configure(state='disabled')
        self.key_btn=button(bar,'键位设置',self.configure_keys,'#35475a')
        self.key_btn.grid(row=0,column=3,sticky='e')
        hot=block()
        self.begin=label(hot,'',ACCENT,13,disabledforeground=OFF)
        self.begin.pack(side='left')
        self.end=label(hot,'F10   停控并停录',DANGER,13,disabledforeground=OFF)
        self.end.pack(side='right')
        if not (binding.ROOT/'data/frame_data/1.17').exists():
            notice=block(CARD)
            label(notice,'首次点击「载入模型」将从 Emilia 的原站下载帧数据并在本地转换。',INK,10,wraplength=495).pack(anchor='w')
            link=label(notice,'查看原站条款   ·   仅限非商业，不得用于营销分析',ACCENT,10,cursor='hand2')
            link.pack(anchor='w')
            def terms(_event):
                import webbrowser
                webbrowser.open('https://er-frame-data.nyasu.business/tos')
            link.bind('<Button-1>',terms)
        info=block(CARD)
        self.frame_label=label(info,'',ACCENT,10,textvariable=self.frame_note,wraplength=495)
        self.perf=ui.DisplayVar(value="载入时自动检测 CPU 性能")
        self.perf_label=label(info,'',ACCENT,10,textvariable=self.perf,wraplength=495)
        self.perf_label.pack(fill="x",pady=(0,3))
        self.frame_label.pack(fill='x',pady=(0,3))
        label(info,'',INK,11,textvariable=self.status,wraplength=500,height=3).pack(fill='x')
        label(info,'',ACCENT,11,textvariable=self.score).pack(fill='x',pady=(3,2))
        settings=block()
        self.opt=tk.Checkbutton(settings,text='对战时在本机保存模型数据',variable=self.share,bg=BG,
                     fg=INK,activebackground=BG,activeforeground=INK,selectcolor=CARD,command=self.toggle)
        self.opt.pack(anchor='w')
        label(settings,'仅限双方同意的私房。键位按本机游戏设置。',DIM).pack(anchor='w')
        label(settings,'模型仅限非商业使用。进房、刷新、喝药和锁定由玩家操作。',DIM).pack(anchor='w')
        foot=block()
        button(foot,'打开记录文件夹',self.open_data).pack(side='right')
        label(foot,'',INK,10,textvariable=self.message,wraplength=355,height=2).pack(side='left')
        ui.translate(root)
        self.state('idle')
        self.toggle()
        self.check_layout()
        root.after(60,self.poll)

    def refresh_language(self):
        selected=self.picker.current()
        self.models={f'V{v}  {T(self.styles.get(v, "自定义版"))}':v for v in self.models.values()}
        self.picker.configure(values=list(self.models))
        if selected>=0:self.picker.current(selected)
        for var in (self.status,self.message,self.score,self.frame_note,self.perf):var.set(var.original)

    @staticmethod
    def local_frames():
        root=binding.ROOT/'data/frame_data/1.17'
        if not root.exists():return '帧表 1.17   ·   首次载入时联网准备'
        if not all((root/n).is_file() for n in ('manifest.json','catalog.json.gz','events.json')):
            return '帧表 1.17   ·   本地文件不完整，请检查安装目录'
        return '帧表 1.17   ·   本地文件已找到，待载入校验'

    def state(self,phase):
        ready=phase=='ready'
        active=phase=='active'
        self.phase=phase
        self.lang.configure(state="normal" if phase=="idle" else "disabled")
        self.key_btn.configure(state="normal" if phase=="idle" else "disabled")
        self.begin.configure(state='normal' if ready else 'disabled')
        self.end.configure(state='normal' if active else 'disabled')
        self.opt.configure(state='normal' if phase in ('idle','ready') else 'disabled')
        caption(self.badge,{'idle':'未载入','loading':'准备中','ready':'就绪',
                                   'active':'对战中','stopping':'卸载中'}[phase],
                             fg=ACCENT if ready or active else DIM)

    def check_layout(self):
        self.start_btn.configure(state="normal" if self.layout else "disabled")
        self.status.set("请先核对本机键位，再载入模型。修改键位前请先卸载模型。" if self.layout else "键位文件无效。请打开「键位设置」重新保存。")
        self.toggle()

    def configure_keys(self):
        if self.worker or self.closing:return
        self.layout=duel_keys.editor(self.root,binding.ROOT,"runner",self.layout)
        self.check_layout()

    def toggle(self):
        layout=self.layout or duel.DEFAULT_KEYS
        caption(self.end,layout.describe("F10   停控并停录"))
        if self.share.get():
            self.record_enabled.set()
            caption(self.begin,layout.describe('F11   开打并记录'))
            self.message.set(layout.describe('按 F10 停止接管并保存记录。'))
        else:
            self.record_enabled.clear()
            caption(self.begin,layout.describe('F11   开打'))
            self.message.set('不记录战斗过程，仅保留本机摘要。')

    def open_data(self):
        try:
            RECORDS.mkdir(parents=True,exist_ok=True)
            os.startfile(RECORDS)
        except OSError:
            self.message.set('无法打开记录文件夹，请确认解压位置可写。')

    def start(self):
        if self.worker or self.closing:return
        if not self.layout:return
        if self.version.get() not in self.models:
            self.status.set('请先选择模型。')
            return
        session=binding.Session(self.models[self.version.get()],secrets.token_hex(6).upper(),1)
        self.stop_event=threading.Event()
        session.layout=self.layout
        duel.session_config=session
        self.count={'模型胜':0,'玩家胜':0,'同归':0,'未判定':0}
        self.start_btn.configure(state='disabled')
        self.picker.configure(state='disabled')
        self.stop_btn.configure(state='normal')
        self.state('loading')
        self.score.set('模型  0   ·   玩家  0   ·   同归  0')
        self.status.set('正在准备帧表和模型，请稍候。')
        self.perf.set("帧表校验后检测 CPU 性能")
        self.perf_label.configure(fg=ACCENT)
        self.frame_label.configure(fg=ACCENT)
        self.frame_note.set('帧表 1.17   ·   正在检查本地文件')
        self.frame_failed=False
        def report(kind,text):
            self.events.put((kind,session.layout.describe(text) if isinstance(text,str) else text))
        def work():
            try:
                try:
                    from import_frames import fetch_install,verify
                    if not (binding.ROOT/'data/frame_data/1.17').exists():
                        fetch_install(progress=lambda msg:report('frames',msg),cancelled=self.stop_event.is_set)
                    if self.stop_event.is_set():return
                    verify()
                except Exception as exc:
                    if not self.stop_event.is_set():
                        report('frame_error','帧表 1.17   ·   准备失败')
                        report('error',str(exc)[:135])
                    return
                report('frames','帧表 1.17   ·   文件校验通过，正在载入')
                report('performance',(False,"正在检测 CPU 性能"))
                report('loading','正在载入模型，请稍候。')
                duel.panel_loop(self.stop_event,report,record_enabled=self.record_enabled,
                                record_report=lambda x:report('record',x))
            except duel.ReleaseFailure as ex:report('fatal',str(ex))
            except Exception as ex:report('error',f'载入中止 · {str(ex)[:130]}')
            finally:report('exit',None)
        self.worker=threading.Thread(target=work,name='duel_runner',daemon=False)
        self.worker.start()

    def stop(self):
        if self.worker:
            self.stop_event.set()
            self.state('stopping')
            self.status.set('正在停控并卸载，等待释放按键与保存收尾。')
            self.stop_btn.configure(state='disabled')

    def close(self):
        self.closing=True
        if self.worker:self.stop()
        else:self.root.destroy()

    def poll(self):
        while not self.events.empty():
            kind,data=self.events.get_nowait()
            if kind in ('frames','frame_error'):
                self.frame_failed=kind=='frame_error'
                self.frame_label.configure(fg=DANGER if self.frame_failed else ACCENT)
                self.frame_note.set(data)
            elif kind=='performance':
                warning,msg=data
                self.perf_label.configure(fg=DANGER if warning else ACCENT)
                self.perf.set(msg)
            elif kind=='record':self.message.set(data)
            elif kind=='result':
                n,result,hp,record=data
                self.count[result]+=1
                self.score.set(f'模型  {self.count["模型胜"]}   ·   玩家  {self.count["玩家胜"]}   ·   同归  {self.count["同归"]}')
                if record:
                    self.message.set(f'记录已保存   ·   {record["frames"]} 帧' if record['status']=='saved'
                                     else '记录未完整保存，请检查磁盘。')
            elif kind=='fatal':
                self.closing=True
                messagebox.showerror(T('请检查按键状态'),T(data))
            elif kind=='exit':
                self.worker.join()
                self.worker=None
                duel.session_config=None
                if self.closing:
                    self.root.destroy()
                    return
                self.state('idle')
                self.perf.set("载入时自动检测 CPU 性能")
                self.perf_label.configure(fg=ACCENT)
                if not self.frame_failed:self.frame_note.set(self.local_frames())
                self.stop_btn.configure(state='disabled')
                self.start_btn.configure(state='normal')
                self.picker.configure(state='readonly')
                if self.stop_event.is_set():self.status.set('模型已卸载，接管已停用。可切换版本后重新载入。')
            elif not self.stop_event.is_set():
                self.state('ready' if kind in ('stopped','ready') else 'active' if kind=='active' else 'loading')
                self.status.set(data)
        self.root.after(60,self.poll)


def main():
    check='--check-ui' in sys.argv
    token=None
    if not check:
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.CreateMutexW.argtypes=(ctypes.c_void_p,wintypes.BOOL,wintypes.LPCWSTR)
        kernel.CreateMutexW.restype=wintypes.HANDLE
        kernel.CloseHandle.argtypes=(wintypes.HANDLE,)
        ctypes.set_last_error(0)
        token=kernel.CreateMutexW(None,False,r'Local\PVPBOT_DuelHotkeys_2254')
        if not token or ctypes.get_last_error()==183:
            if token:kernel.CloseHandle(token)
            messagebox.showinfo(T('私人对练'),T('无法独占快捷键，请先关闭本机另一份代打面板或玩家采集器。'))
            return
    try:
        root=tk.Tk()
        if check:root.withdraw()
        app=Panel(root)
        if check:
            for phase in ('idle','loading','ready','active','stopping','idle'):
                app.state(phase)
                assert (app.begin.cget('state')=='normal')==(phase=='ready')
                assert (app.end.cget('state')=='normal')==(phase=='active')
            assert not app.worker and app.record_enabled.is_set()
            assert list(app.models.values())==sorted(binding.VERSIONS,key=lambda v:(v!=2254,v))
            assert app.picker.current()==0 and app.models[app.version.get()]==next(iter(app.models.values()))
            for i,version in enumerate(app.models.values()):
                app.picker.current(i)
                assert app.models[app.version.get()]==version
            app.picker.current(0)
            assert T('帧表') in app.frame_note.get() and T('已载入') not in app.frame_note.get()
            app.opt.invoke()
            assert not app.record_enabled.is_set()
            root.update_idletasks()
            print('UI_OK',root.winfo_reqwidth(),root.winfo_reqheight())
            root.destroy()
        else:root.mainloop()
    finally:
        if token:kernel.CloseHandle(token)

if __name__=='__main__':main()

