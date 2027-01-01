"""Finite local desktop worker. Installed on the paired node by the training desk."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pvpbot.control.control_lease import ControlLease

def desktop_launcher():
    from pvpbot2.practice_pool import launcher
    return launcher(ROOT)

def read_preparation_effects(guard):
    from pvpbot.memory.elden_ring import EldenRingMemoryReader
    from pvpbot2.game_semantics import _running_game_modules
    import psutil
    game=_running_game_modules()
    process=psutil.Process(game['pid'])
    identity={'pid':process.pid,'started':process.create_time()}
    from pvpbot2 import practice_pool as pool
    mod=pool.base_launcher().parent/'ModFiles/DenMaps/1.7.0-beta19/mod_files'
    loaded={Path(path).resolve() for path in game['module_paths']}
    extensions={dll:(mod/dll).resolve() in loaded for dll in ('DEN-Maps.dll','EldenRingScriptExtender.dll')}
    table=mod/'file_modding/regulation.bin'
    with table.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
    edition={'edition':'original','table_sha256':digest}
    if (ROOT/pool.SELECTOR).is_file():
        edition=pool.verify(ROOT,identity['started'])
    reader=EldenRingMemoryReader(trusted_initial_full_slots=())
    ids=(46000000,46000200)
    samples=[]
    try:
        for _ in range(3):
            guard()
            row=reader.read_slot_special_effects(0,ids)
            samples.append({str(i):{'valid':row[i][0],'present':row[i][1]} for i in ids})
            time.sleep(.1)
        import shutil
        if not process.is_running():raise RuntimeError('读取道具状态时游戏已退出')
        return {'own':reader.read_slot(0).to_dict()['name'],'samples':samples,'table_sha256':edition['table_sha256'],
                'pool_edition':edition,
                'game_instance':identity,'extensions':extensions,
                'free_gib':round(shutil.disk_usage(ROOT).free/2**30,2)}
    finally:reader.close()

def bind_measured_mod(role,guard):
    """Install a separate, measured Dec 2026 profile, preserving the prior profile bytes."""
    from pvpbot2.game_semantics import _running_game_modules, verify_game_semantics, PROFILE_SCHEMA
    from pvpbot2.trajectory import PREVIOUS_WINDOW_FLOOR_REFILL_MECHANISM
    import shutil
    base=desktop_launcher().parent.resolve(strict=True)
    effects=read_preparation_effects(guard)
    if effects['own']!={'host':'ExampleHost','peer':'ExampleGuest'}[role] or effects['table_sha256']!='9b677f613a88a345ec988ad14baff1b8ad938347ed80773a8a747dd73d7bb348':
        raise ValueError('新版机械实测身份或参数表不匹配')
    mod=base/'ModFiles/DenMaps/1.7.0-beta19'
    table=mod/'mod_files/file_modding'
    modules=sorted(p for p in map(Path,_running_game_modules()['module_paths']) if p.is_relative_to(base))
    if not {'modengine2.dll','ersc.dll','ermerchant.dll'} <= {p.name.lower() for p in modules}:
        raise ValueError('预期的泳池联机模块未加载')
    static=[mod/'config_DenMaps_1.7.0-beta19.toml', table/'regulation.bin',*sorted((table/'event').glob('*.emevd.dcx'))]
    if len(static)<4:raise ValueError('缺少泳池事件文件')
    def digest(p):
        with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
    files=[dict(path=str(p),sha256=digest(p),require_loaded=p in modules) for p in modules+static]
    profile=dict(schema=PROFILE_SCHEMA,enabled=True,mechanism_id=PREVIOUS_WINDOW_FLOOR_REFILL_MECHANISM,
                 evidence=['runs/desk_mod203_death_001/summary.json'],files=files)
    path=ROOT/'configs/local/game_semantics.json'
    if path.exists():
        backup=path.with_name('game_semantics_'+digest(path)[:16]+'.backup')
        if not backup.exists():shutil.copyfile(path,backup)
    write(path,profile)
    result=verify_game_semantics(ROOT)
    return dict(profile_sha256=result['profile_sha256'], files={str(Path(row['path']).relative_to(base)):row['sha256'] for row in files},
                verified=result['verified'])

def write(path, value):
    temp = path.with_suffix('.writing')
    temp.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')
    os.replace(temp, path)

def check_live(out, lease):
    if ctypes.windll.user32.GetAsyncKeyState(0x79) & 0x8001:
        (ROOT/'runs/STOP').touch()
    if any(p.exists() for p in [out/'cancel', ROOT/'runs/STOP', ROOT/'runs/PAUSE']):
        raise InterruptedError('用户停止')
    if lease and not lease.read_status().valid:
        raise InterruptedError('控制租约已过期')

def screen_image():
    from PIL import ImageGrab
    image=ImageGrab.grab().convert('RGB')
    native=image.size
    image.thumbnail((1600,900))
    return image,native

def check_recording_codec():
    import cv2
    import numpy as np
    import tempfile
    image,_=screen_image()
    frame=cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2BGR)
    with tempfile.TemporaryDirectory() as directory:
        filename=str(Path(directory)/'probe.mp4')
        writer=cv2.VideoWriter(filename,cv2.VideoWriter_fourcc(*'mp4v'),8,image.size)
        try:
            if not writer.isOpened():raise RuntimeError('桌面录像编码器无法打开')
            writer.write(frame)
        finally:writer.release()
        reader=cv2.VideoCapture(filename)
        try:
            ok,decoded=reader.read()
            expected=(image.height//2*2,image.width//2*2)
            if not ok or decoded.shape[:2]!=expected:raise RuntimeError('桌面录像试帧无法解码')
        finally:reader.release()
    return list(image.size)

def desktop_video(out, guard, seconds):
    import cv2
    import numpy as np
    cv2.setNumThreads(1)
    started=time.monotonic()
    chunks=[]
    while time.monotonic()-started < seconds:
        name=f'clip_{len(chunks):04d}.mp4'
        writer=None
        frames=0
        begin=time.monotonic()
        try:
            with (out/'frames.jsonl').open('a',encoding='utf8') as index:
              while time.monotonic()-begin < 20 and time.monotonic()-started < seconds:
                guard()
                if (out/'finish').exists():
                    return
                stamp=time.monotonic()
                image,native=screen_image()
                frame=cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2BGR)
                if writer is None:
                    h,w=frame.shape[:2]
                    writer=cv2.VideoWriter(str(out/name),cv2.VideoWriter_fourcc(*'mp4v'),8,(w,h))
                    if not writer.isOpened():raise RuntimeError('录制编码器无法打开')
                writer.write(frame)
                index.write(json.dumps([name,frames,round(stamp-started,3)])+'\n')
                frames+=1
                if frames==1:write(out/'recording.json',dict(started=True,active_clip=name,
                                    native_size=native,template_size=image.size,nominal_fps=8))
                time.sleep(max(0, .125-(time.monotonic()-stamp)))
        finally:
            if writer:writer.release()
            if frames:
                chunks.append(dict(file=name,frames=frames,elapsed=round(time.monotonic()-begin,3),
                                   start_offset=round(begin-started,3)))
                write(out/'clips.json',chunks)

def exact_game(recipe):
    path=Path(recipe['game_exe'])
    if not path.is_absolute() or path.name.lower()!='eldenring.exe' or not path.is_file():
        raise ValueError('游戏程序实际路径未校准')
    return path.resolve()

def restart_game(recipe, guard):
    import psutil
    game=exact_game(recipe)
    launcher=desktop_launcher() if recipe.get('launcher','desktop_play_mod')=='desktop_play_mod' else Path(recipe['launcher'])
    if not launcher.is_absolute() or not launcher.is_file() or launcher.suffix.lower() not in {'.exe','.cmd','.bat','.lnk'}:
        raise ValueError('缺少本机已校准的启动入口')
    targets=[]
    for proc in psutil.process_iter(['name']):
        if (proc.info['name'] or '').lower()!=game.name.lower():continue
        try:
            if Path(proc.exe()).resolve()!=game:raise RuntimeError('同名游戏来自另一路径')
            targets.append(proc)
        except psutil.NoSuchProcess:pass
    for proc in targets:
        guard()
        try:
            proc.kill()
            proc.wait(10)
        except psutil.NoSuchProcess:pass
    guard()
    os.startfile(str(launcher),cwd=str(launcher.parent))

def game_foreground(game):
    import psutil
    import win32gui
    import win32process
    hwnd=win32gui.GetForegroundWindow()
    if not hwnd:return False
    try:
        pid=win32process.GetWindowThreadProcessId(hwnd)[1]
        return Path(psutil.Process(pid).exe()).resolve()==game
    except psutil.NoSuchProcess:return False

def focus_game(game,guard):
    import psutil
    import win32con
    import win32gui
    import win32process
    windows=[]
    def visit(hwnd,_):
        if win32gui.IsWindowVisible(hwnd):
            pid=win32process.GetWindowThreadProcessId(hwnd)[1]
            try:
                if psutil.Process(pid).name().lower()=='eldenring.exe' and Path(psutil.Process(pid).exe()).resolve()==game:
                    windows.append(hwnd)
            except psutil.NoSuchProcess:pass
        return True
    win32gui.EnumWindows(visit,None)
    if len(windows)!=1:raise RuntimeError('未发现唯一目标游戏窗口')
    guard()
    if game_foreground(game):return
    import win32api
    import pywintypes
    hwnd=windows[0]
    win32gui.ShowWindow(hwnd,win32con.SW_RESTORE)
    for attempt in range(3):
        guard()
        foreground=win32gui.GetForegroundWindow()
        current=win32api.GetCurrentThreadId()
        threads={win32process.GetWindowThreadProcessId(h)[0] for h in (foreground,hwnd) if h}
        attached=[]
        try:
            for thread in threads-{current}:
                try:win32process.AttachThreadInput(current,thread,True)
                except pywintypes.error:continue
                attached.append(thread)
            for activate in (win32gui.BringWindowToTop,win32gui.SetForegroundWindow):
                guard()
                try:activate(hwnd)
                except pywintypes.error:pass
        finally:
            for thread in reversed(attached):win32process.AttachThreadInput(current,thread,False)
        if game_foreground(game):return
        time.sleep(.1)
    raise RuntimeError('游戏未取得焦点')

def visible(box, folder):
    """Match only a calibrated on-screen rectangle at the recorded resolution."""
    import numpy as np
    from PIL import Image
    ref=(folder/box['template']).resolve(strict=True)
    if not ref.is_relative_to(folder) or ref.suffix.lower()!='.png':raise ValueError('模板路径错误')
    bbox=box['rect']
    if len(bbox)!=4 or not all(type(x) is int for x in bbox):raise ValueError('识别区域错误')
    with Image.open(ref) as template:
        expected=np.array(template.convert('RGB'),dtype=np.int16)
    screen,_=screen_image()
    actual=np.array(screen.crop(tuple(bbox)),dtype=np.int16)
    if actual.shape!=expected.shape:return False
    return float(np.abs(actual-expected).mean())<=float(min(10,box.get('tolerance',4)))

def execute_step(step, folder, game, guard):
    from pynput.keyboard import Controller,Key
    from pynput.mouse import Button,Controller as Mouse
    keyboard=Controller()
    deadline=time.monotonic()+min(120,max(1,step.get('timeout',30)))
    pressed=False
    while time.monotonic()<deadline:
        guard()
        if game_foreground(game):
            if visible(step['after'],folder):return
            if not pressed and ('key' in step or 'click' in step) and visible(step['before'],folder):
                guard()
                if not game_foreground(game):continue
                if 'click' in step:
                    x,y=step['click']
                    left,top,right,bottom=step['before']['rect']
                    if not left<=x<right or not top<=y<bottom:raise ValueError('点击位置超出已识别按钮')
                    mouse=Mouse()
                    screen,native=screen_image()
                    mouse.position=(round(x*native[0]/screen.width),round(y*native[1]/screen.height))
                    guard()
                    if not game_foreground(game):continue
                    mouse.click(Button.left)
                else:
                    key=step['key']
                    if key not in ('up','down','left','right','enter','esc','e','q','r','f','1','2','3','4','space','tab'):
                        raise ValueError('菜单按键未登记')
                    value=getattr(Key,key,key)
                    keyboard.press(value)
                    try:time.sleep(.05)
                    finally:keyboard.release(value)
                pressed=True
        time.sleep(.15)
    error=TimeoutError('未看到该步骤的目标界面：'+step['label'])
    error.observation={'game_foreground':game_foreground(game),'input_sent':pressed,'target_seen':False}
    raise error

def dismiss_known_mod_warning(guard):
    import win32gui
    import win32con
    from pvpbot2.practice_pool import base_launcher
    folder=base_launcher().parent/'ModFiles/DenMaps/1.7.0-beta19/mod_files'
    paths=[str(folder/file).casefold() for file in ('EldenRingScriptExtender.dll','DEN-Maps.dll')]
    def check(hwnd,_):
        if (not win32gui.IsWindowVisible(hwnd) or win32gui.GetClassName(hwnd)!='#32770'
                or win32gui.GetWindowText(hwnd) not in ('eldenring.exe - 损坏的映像','eldenring.exe - Bad Image')):
            return
        controls=[]
        win32gui.EnumChildWindows(hwnd,lambda c,_:controls.append((c,win32gui.GetClassName(c),win32gui.GetWindowText(c))),None)
        buttons=[c for c,kind,title in controls if kind=='Button' and title in ('确定','OK')]
        if len(buttons)==1 and any(kind=='Static' and any(p in title.casefold() for p in paths) for _,kind,title in controls):
            guard()
            win32gui.PostMessage(buttons[0],win32con.BM_CLICK,0,0)
    win32gui.EnumWindows(check,None)


def inspect_game_menu(out, commands, guard):
    """Take one bounded operator step in the unique running game, then capture its screen."""
    import psutil, win32api, win32gui, win32process
    from pynput import keyboard, mouse
    from pvpbot2.input_runtime import WindowsControlMutex
    dismiss_known_mod_warning(guard)
    games=[p for p in psutil.process_iter(['name','num_threads'])
           if (p.info['name'] or '').lower()=='eldenring.exe' and (p.info['num_threads'] or 0)>0]
    pids={p.pid for p in games}
    windows=[]
    game_windows={p.pid:[] for p in games}
    def collect(hwnd,_):
        pid=win32process.GetWindowThreadProcessId(hwnd)[1]
        if pid in pids and win32gui.IsWindowVisible(hwnd):
            title=win32gui.GetWindowText(hwnd).strip()
            game_windows[pid].append(title)
            if title in ('ELDEN RING','ELDEN RING™'):windows.append((hwnd,pid))
        return True
    win32gui.EnumWindows(collect,None)
    if len(windows)!=1:raise RuntimeError(f'发现 {len(games)} 个游戏进程、{len(windows)} 个游戏主窗口')
    hwnd,pid=windows[0]
    game=Path(psutil.Process(pid).exe()).resolve()
    if game.parent.name.lower()!='game' or game.parent.parent.name.lower()!='elden ring':
        raise ValueError('游戏安装目录未确认')
    def foreground():return win32gui.GetForegroundWindow()==hwnd
    mutex=WindowsControlMutex();mutex.acquire()
    try:
        guard()
        if win32gui.IsIconic(hwnd):
            import win32con
            win32gui.ShowWindow(hwnd,win32con.SW_RESTORE)
            time.sleep(.35)
        if not foreground():
            import win32com.client
            win32com.client.Dispatch('WScript.Shell').AppActivate(pid)
            time.sleep(.35)
            if not foreground():focus_game(game,guard)
            if not foreground():raise RuntimeError('目标游戏窗口未取得焦点')
        kb,ms=keyboard.Controller(),mouse.Controller()
        reset_animation=[]
        tokens=commands.split() if commands else []
        if len(tokens)>14:raise ValueError('单次菜单操作过长')
        for token in tokens:
            guard()
            if not foreground():raise RuntimeError('游戏失去焦点')
            if token=='testcrab':
                from pvpbot.memory.elden_ring import EldenRingMemoryReader
                reader=EldenRingMemoryReader(trusted_initial_full_slots=())
                try:
                    initial=reader.read_slot(0)
                    if not initial.valid or initial.animation_a in (50180,50050):
                        raise RuntimeError('螃蟹试用前观察无效')
                    with kb.pressed('e'):
                        time.sleep(.12);guard()
                        if not foreground():raise RuntimeError('游戏失去焦点')
                        with kb.pressed('3'):time.sleep(.08)
                        time.sleep(.18)
                    until=time.monotonic()+6
                    while time.monotonic()<until:
                        guard()
                        row=reader.read_slot(0)
                        if row.valid and (not reset_animation or reset_animation[-1]!=row.animation_a):
                            reset_animation.append(row.animation_a)
                        if 50180 in reset_animation and row.valid and row.animation_a!=50180:break
                        time.sleep(.035)
                    else:raise RuntimeError('螃蟹试用未确认 50180 完整动画 '+str(reset_animation))
                finally:reader.close()
            elif token.startswith('wait'):
                time.sleep(min(2,max(.05,float(token[4:]))))
            elif re.fullmatch(r'arena_jump_[wasd]',token):
                # One maintenance jump after an observed arena exit. This path
                # has the desk's exclusive lease and never runs in a rollout.
                def hold_for(seconds):
                    end=time.monotonic()+seconds
                    while True:
                        guard()
                        if not foreground():raise RuntimeError('游戏失去焦点')
                        left=end-time.monotonic()
                        if left<=0:return
                        time.sleep(min(.02,left))
                if sum(s.startswith('arena_jump_') for s in tokens)!=1:
                    raise ValueError('单次回场只允许跳跃一次')
                with kb.pressed(token[-1]):
                    hold_for(.11)
                    with kb.pressed('f'):
                        hold_for(.085)
                    hold_for(.80)
                hold_for(.40)
            elif re.fullmatch(r'walk[wasd](?:0\.\d{1,2}|1(?:\.\d{1,2})?|2)',token):
                end=time.monotonic()+float(token[5:])
                with kb.pressed(token[4]):
                    while time.monotonic()<end:
                        guard()
                        if not foreground():raise RuntimeError('游戏失去焦点')
                        time.sleep(.025)
            elif re.fullmatch(r'[cm]\d{1,4},\d{1,4}',token):
                x,y=map(int,token[1:].split(','))
                if x>=1600 or y>=900:raise ValueError('菜单坐标无效')
                w,h=[ctypes.windll.user32.GetSystemMetrics(i) for i in (0,1)]
                ms.position=(round(x*w/1600),round(y*h/900));time.sleep(.12)
                if token[0]=='c':
                    guard()
                    if not foreground():raise RuntimeError('游戏失去焦点')
                    ms.press(mouse.Button.left)
                    try:time.sleep(.09)
                    finally:ms.release(mouse.Button.left)
            else:
                special={k:getattr(keyboard.Key,k) for k in ('up','down','left','right','enter','esc','space','backspace')}
                if token not in special and token not in ('g','q','e','f','z','x','r','y','s','w','a','d'):raise ValueError(token)
                key=special.get(token,token)
                kb.press(key)
                try:time.sleep(.09)
                finally:kb.release(key)
            time.sleep(.20)
        time.sleep(.28)
        guard()
        if not foreground():raise RuntimeError('游戏失去焦点')
        im,native=screen_image()
        im.resize((1600,900)).save(out/'game.jpg',quality=88)
        return {'native':native,'game':str(game),'game_pid':pid,'commands':tokens,'reset_animation':reset_animation,
                'game_processes':[{'pid':p.pid,'path':p.exe(),'started':p.create_time(),
                                   'parent_pid':p.ppid(),'windows':game_windows[p.pid],
                                   'threads':p.num_threads(),'resident':p.memory_info().rss} for p in games]}
    finally:mutex.close()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['probe','verify_idle','record','restart','focus','step','menu','effects','bind_mod203','install_pool'])
    p.add_argument('task')
    p.add_argument('--role',choices=['host','peer'],required=True)
    p.add_argument('--seconds',type=int,default=900)
    p.add_argument('--step',default='')
    p.add_argument('--profile',default='')
    p.add_argument('--parent',type=int)
    a=p.parse_args()
    if not re.fullmatch('[a-f0-9]{32}',a.task) or not 1<=a.seconds<=1800:raise ValueError('无效任务')
    ctypes.windll.user32.SetProcessDPIAware()
    out=ROOT/'runs/training_desk/work'/a.task
    out.mkdir(parents=True,exist_ok=True)
    lease=ControlLease.from_environment()
    import psutil
    parent=psutil.Process(a.parent) if a.parent else None
    def guard():
        check_live(out,lease)
        if parent and not parent.is_running():raise InterruptedError('主机协调器已结束')
    result={'ok':False,'role':a.role,'action':a.action}
    try:
        guard()
        if a.role=='peer' and not lease:raise RuntimeError('陪练任务缺少租约')
        if a.action=='verify_idle':
            from pvpbot2.input_runtime import WindowsControlMutex
            import win32api
            mutex=WindowsControlMutex()
            mutex.acquire()
            try:
                keys=(1,2,0x10,0x20,0x25,0x26,0x27,0x28,*map(ord,'WASDEQFR1234'))
                for _ in range(2):
                    guard()
                    if any(win32api.GetAsyncKeyState(vk)&0x8000 for vk in keys):
                        raise RuntimeError('节点仍有游戏控制键处于按下状态')
                    time.sleep(.08)
                result.update(verified_idle=True,os_keys=[],input_mutex_available=True,
                              inspected_run=a.step,task=a.task,checked_at=time.time())
            finally:mutex.close()
        elif a.action=='probe':
            import cv2, PIL, psutil, pynput, win32gui
            from pvpbot2.input_runtime import WindowsControlMutex
            mutex=WindowsControlMutex()
            mutex.acquire()
            mutex.close()
            result.update(screen=[ctypes.windll.user32.GetSystemMetrics(i) for i in (0,1)],
                          capture_backend=cv2.__version__,desktop=bool(win32gui.GetForegroundWindow()),input_mutex_available=True)
            result['desktop_play_mod_found']=desktop_launcher().is_file()
            if not result['desktop']:raise RuntimeError('桌面未就绪')
            result['verified_mp4_frame_size']=check_recording_codec()
        elif a.action=='record':desktop_video(out,guard,a.seconds)
        elif a.action=='menu':result.update(inspect_game_menu(out,a.step,guard))
        elif a.action=='effects':result.update(read_preparation_effects(guard))
        elif a.action=='install_pool':
            from pvpbot2.practice_pool import install
            result.update(install(ROOT))
        elif a.action=='bind_mod203':result.update(bind_measured_mod(a.role,guard))
        else:
            from pvpbot2.input_runtime import WindowsControlMutex
            if not re.fullmatch('[a-f0-9]{32}',a.profile):raise ValueError('未登记的准备脚本版本')
            folder=(ROOT/'configs/local/training_desk/recipes'/a.profile/a.role).resolve()
            recipe=json.loads((folder/'recipe.json').read_text(encoding='utf-8-sig'))
            if recipe.get('calibrated') is not True:raise ValueError('尚待双机录像校准')
            mutex=WindowsControlMutex()
            mutex.acquire()
            try:
                guard()
                if a.action=='restart':restart_game(recipe,guard)
                elif a.action=='focus':focus_game(exact_game(recipe),guard)
                else:execute_step(recipe['steps'][a.step],folder,exact_game(recipe),guard)
            finally:mutex.close()
        result['ok']=True
    except Exception as error:
        result.update(error=str(error),stopped=isinstance(error,InterruptedError),observation=getattr(error,'observation',{}))
    write(out/'result.json',result)
    return 0 if result['ok'] else 1

if __name__=='__main__':raise SystemExit(main())
