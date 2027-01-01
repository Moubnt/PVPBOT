"""Read-only cold launch diagnostics for the two game processes and their dialogs."""
import json
from pathlib import Path
import sys
import psutil
import win32gui
import win32process

root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
def main():
    rows=[]
    for p in psutil.process_iter(['name']):
        if (p.info['name'] or '').lower()=='eldenring.exe':
            rows.append(dict(pid=p.pid,threads=p.num_threads(),resident=p.memory_info().rss))
    windows=[]
    def take(hwnd,_):
        title=win32gui.GetWindowText(hwnd)
        if not win32gui.IsWindowVisible(hwnd) or not any(k in title.lower() for k in ('eldenring','elden ring','modengine')):
            return
        windows.append(dict(title=title,pid=win32process.GetWindowThreadProcessId(hwnd)[1],kind=win32gui.GetClassName(hwnd)))
    win32gui.EnumWindows(take,None)
    import time
    import subprocess
    command=("[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false); "
             "Get-WinEvent -FilterHashtable @{LogName='Application';Id=1000;StartTime=(Get-Date).AddMinutes(-15)} "
             "-ErrorAction SilentlyContinue | Where-Object {$_.Properties[0].Value -eq 'eldenring.exe'} | "
             "ForEach-Object { @($_.TimeCreated.ToString('HH:mm:ss'),$_.Properties[3].Value,$_.Properties[6].Value) -join ' ' }")
    errors=subprocess.run(['powershell','-NoProfile','-Command',command],capture_output=True,
                          timeout=10,creationflags=subprocess.CREATE_NO_WINDOW).stdout.decode('utf8',errors='replace').splitlines()
    path=root/'runs/training_desk/launch_status.json'
    from pvpbot2.game_semantics import verify_game_semantics
    try:
        proof=verify_game_semantics(root)
        profile=dict(verified=proof['verified'],sha256=proof.get('profile_sha256'))
    except RuntimeError as e:
        profile=dict(verified=False,reason=str(e))
    path.write_text(json.dumps(dict(time=time.time(),games=rows,windows=windows,recent_crashes=errors,profile=profile),ensure_ascii=False),encoding='utf8')
if __name__=='__main__':main()
