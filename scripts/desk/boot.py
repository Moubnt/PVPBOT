"""Launch only the recorded Elden Ring mod on this node with its existing room password."""
import argparse
import hmac
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.desk_worker import desktop_launcher,write,dismiss_known_mod_warning


def main():
    import psutil
    from pvpbot2.input_runtime import WindowsControlMutex,ControlBusyError
    from pvpbot.control.control_lease import ControlLease
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('inspect','launch'))
    p.add_argument('task')
    p.add_argument('game')
    a=p.parse_args()
    if not re.fullmatch('[0-9a-f]{32}',a.task):raise ValueError('任务编号无效')
    folder=ROOT/'runs/training_desk/launch'/a.task
    folder.mkdir(parents=True,exist_ok=True)
    launcher=desktop_launcher().resolve(strict=True)
    from pvpbot2.practice_pool import base_launcher
    base=base_launcher()
    game=Path(a.game).resolve(strict=True)
    if game.name.lower()!='eldenring.exe' or game.parent.parent.name.lower()!='elden ring':
        raise ValueError('游戏文件与录像不匹配')
    settings=(base.parent/'settings.ini').read_text(encoding='utf-8-sig')
    if not re.search(r'(?im)^\s*PasswordBehavior\s*=\s*1\s*$',settings):
        raise ValueError('启动器口令询问模式已变化')
    ini=base.parent/'ModFiles/SeamlessCoop/v2.0.3/SeamlessCoop/ersc_settings.ini'
    match=re.search(r'(?im)^\s*cooppassword\s*=\s*([^\r\n]+)',ini.read_text(encoding='utf-8-sig'))
    if not match or not match[1].strip():raise ValueError('缺少既有房间口令')
    password=match[1].strip()
    if not password.isascii() or any(ord(c)<32 for c in password):raise ValueError('现有口令字符编码需校准')
    if a.mode=='inspect':
        # Challenge is per launch; neither passwords nor reusable digests enter reports.
        proof=hmac.digest(password.encode(),a.task.encode(),'sha256').hex()
        write(folder/'inspect.json',dict(match=proof,launcher=True))
        return
    (folder/'inspect.json').unlink(missing_ok=True)
    lease=ControlLease.from_environment()
    def guard():
        if (ROOT/'runs/STOP').exists() or (ROOT/'runs/PAUSE').exists() or (lease and not lease.read_status().valid):
            raise InterruptedError('启动任务停止')
    lock=WindowsControlMutex()
    deadline=time.monotonic()+12
    while True:
        guard()
        try:
            lock.acquire()
            break
        except ControlBusyError:
            if time.monotonic()>=deadline:raise
            time.sleep(.25)
    try:
        guard()
        targets=[p for p in psutil.process_iter(['name']) if (p.info['name'] or '').lower()==game.name.lower() and p.num_threads()>0]
        if any(Path(p.exe()).resolve()!=game for p in targets):
            raise ValueError('有另一路径的同名游戏')
        for proc in targets:
            guard();proc.kill();proc.wait(15)
        guard()
        with subprocess.Popen([os.environ['COMSPEC'],'/d','/c','call','Play Mod.bat'],
                cwd=launcher.parent,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW) as child:
            if launcher==base:child.stdin.write((password+'\r\n').encode('ascii'))
            child.stdin.close()
            until=time.monotonic()+90
            while child.poll() is None:
                guard()
                dismiss_known_mod_warning(guard)
                if time.monotonic()>=until:
                    child.kill();child.wait();raise TimeoutError('启动器超时')
                time.sleep(.25)
            if child.returncode:raise RuntimeError('Play Mod 启动失败')
        import win32gui,win32process
        until=time.monotonic()+80
        visible_since=None
        while time.monotonic()<until:
            guard()
            dismiss_known_mod_warning(guard)
            hwnd=win32gui.FindWindow(None,'ELDEN RING™') or win32gui.FindWindow(None,'ELDEN RING')
            active=False
            if hwnd and win32gui.IsWindowVisible(hwnd):
                try:
                    pid=win32process.GetWindowThreadProcessId(hwnd)[1]
                    process=psutil.Process(pid)
                    active=process.num_threads()>0 and Path(process.exe()).resolve()==game
                except psutil.NoSuchProcess:pass
            if active:
                if visible_since is None:visible_since=time.monotonic()
                if time.monotonic()-visible_since>=2:break
            else:visible_since=None
            time.sleep(.25)
        else:raise TimeoutError('启动后未出现游戏主窗口')
        write(folder/'launch.json',dict(launched=True))
    finally:lock.close()


if __name__=='__main__':main()
