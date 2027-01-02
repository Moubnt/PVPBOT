"""Whitelisted duel intent and observed game state. No Windows or network dependencies."""
from __future__ import annotations

import gzip
import io
import json
import math
import os
import re
import shutil
import uuid
import zipfile
from contextlib import contextmanager
from pathlib import Path

VERSION = "1.1"
SCHEMA = "duel_local_v2"
CODE = re.compile(r"[A-Z0-9]{6,12}",re.ASCII)
LOCAL = re.compile(r"[A-F0-9]{16}\.jsonl\.gz")
MAX_SECONDS = 300
MAX_BYTES = 32 * 1024 * 1024
MAX_PACKED = 12 * 1024 * 1024
MAX_ROWS = 60000
MAX_GAP = 250_000
RESERVE = 128 * 1024 * 1024
LOCAL_LIMIT = 1_000_000_000
ACTIONS = ("forward","back","left","right","sprint_roll","jump","crouch",
           "light","guard","heavy","skill","modifier")
INTS = ("hp","max_hp","fp","max_fp","stamina","stamina_raw","max_stamina",
        "animation_internal_id","animation_a","animation_b","action_modifier_flags")
BOOLS = ("animation_clock_observed","roll_iframe_effect_observed",
         "roll_iframe_effect_present","dodging_action_flag","valid",
         "action_modifier_flags_observed","jump_lower_body_iframe_action_flag",
         "fire_spear_buff_observed","endure_effect_observed","endure_effect_present")
FLOATS = ("facing_x","facing_z","animation_elapsed_seconds","animation_duration_seconds",
          "animation_speed","current_poise","animation_play_time2_seconds",
          "roll_iframe_effect_duration","roll_iframe_effect_remaining",
          "fire_spear_buff_remaining","fire_spear_buff_duration",
          "endure_effect_remaining","endure_effect_duration")
REASONS = {
    "manual": "已手动停止", "focus": "已切出游戏", "menu": "菜单或切换快捷键",
    "timeout": "达到五分钟上限", "unlock": "脱锁或角色改变", "ended": "已确认角色倒下",
    "gap": "采样间断", "error": "游戏状态不可用", "limit": "达到本局数据上限",
    "closed": "面板已关闭", "cancel": "准备已取消", "not_ready": "请先锁定私房中的另一名玩家",
    "game": "请只打开一个游戏进程，并确认游戏允许读取对战状态",
    "pool": "旧版游戏环境检查未通过", "arm_timeout": "准备超时",
    "storage": "无法保存，请检查目录权限和可用空间", "busy": "另一个采集器正在运行",
}

def require(ok):
    if not ok:
        raise ValueError("对局数据不完整或不符合导出格式")

def identify(code,number):
    require(isinstance(code,str) and CODE.fullmatch(code) and
            type(number) is int and 1 <= number <= 9999)
    return code,number

def header(code,number,version=VERSION):
    require(version in ("1.0",VERSION))
    identify(code,number)
    return dict(kind="start",schema=SCHEMA,side="player",session_code=code,round=number,
                collector=version,hz=30,input_hz=125,local_only=True,
                clock="relative_monotonic_us",coordinates="relative_to_player_at_first_frame",
                bindings="duel_keyboard_mouse_v1" if version=="1.0" else "logical_actions_v1")

def number(x):
    return type(x) in (int,float) and math.isfinite(x) and abs(x)<=10_000_000

def coordinates(slot):
    x,z=slot.get("position_x"),slot.get("position_z")
    require(number(x) and number(z))
    return x,z

def project(slot,origin):
    """The original slot dictionaries are never passed to the serializer."""
    x,z=coordinates(slot)
    unavailable=slot.get("read_errors") or {}
    require(not any(k in unavailable for k in ("position_x","position_z","position","hp","max_hp")))
    row={k:slot[k] for k in INTS if k not in unavailable and type(slot.get(k)) is int and abs(slot[k])<2**32}
    row.update((k,slot[k]) for k in BOOLS if k not in unavailable and type(slot.get(k)) is bool)
    row.update((k,round(slot[k],6)) for k in FLOATS if k not in unavailable and number(slot.get(k)))
    row.update(rel_x=round(x-origin[0],5),rel_z=round(z-origin[1],5))
    validate_actor(row)
    return row

def validate_actor(a):
    require(type(a) is dict and a.keys() <= set(INTS+BOOLS+FLOATS+("rel_x","rel_z")))
    require(a.get("valid") is True and "hp" in a and "max_hp" in a and
            0 < a["hp"] <= a["max_hp"] and "rel_x" in a and "rel_z" in a)
    for k,v in a.items():
        if k in INTS:require(type(v) is int and abs(v)<2**32)
        elif k in BOOLS:require(type(v) is bool)
        else:require(number(v))

def validate_intent(held):
    require(isinstance(held,list) and held==[k for k in ACTIONS if k in held])

def encoded(row):
    return (json.dumps(row,ensure_ascii=True,allow_nan=False,separators=(",",":"))+"\n").encode("ascii")

def footer(t_us,reason,frames,intents,samples,max_gap_us,terminal_hp):
    require(reason in REASONS)
    require(terminal_hp is None or (type(terminal_hp) is list and len(terminal_hp)==2 and
            all(type(v) is int and 0<=v<=1_000_000 for v in terminal_hp) and 0 in terminal_hp))
    require((reason=="ended")==bool(terminal_hp))
    return dict(kind="end",t_us=t_us,reason=reason,frames=frames,intents=intents,
                input_polls=samples,max_poll_gap_us=max_gap_us,terminal_confirmed=bool(terminal_hp),
                terminal_hp=terminal_hp)

class SizeLimit(Exception):
    pass

class Record:
    """One explicit opt-in covers exactly one segment. No raw state retained."""
    def __init__(self,code,number):
        self.rows=[header(code,number)]
        self.frames=self.intents=self.samples=self.gap=self.last=self.last_intent=0
        self.held=None
        self.origin=None
        self.complete=False

    def append(self,row):
        require(not self.complete and self.last<=row["t_us"]<=(MAX_SECONDS+1)*1_000_000)
        if len(self.rows)>=MAX_ROWS-1:
            raise SizeLimit
        self.last=row["t_us"]
        self.rows.append(row)

    def frame(self,t,latency,slots):
        require(type(latency) is int and 0<=latency<=MAX_GAP and len(slots)==2)
        if self.origin is None:
            require(t==0)
            self.origin=coordinates(slots[0])
        a,b=[project(x,self.origin) for x in slots]
        self.append(dict(kind="frame",seq=self.frames,t_us=t,read_us=latency,self=a,target=b,
                         distance=round(math.hypot(a["rel_x"]-b["rel_x"],a["rel_z"]-b["rel_z"]),5)))
        self.frames+=1

    def poll(self,t,held):
        validate_intent(held)
        require(self.frames and t>=self.last)
        if self.samples:self.gap=max(self.gap,t-self.prev_poll)
        self.samples+=1
        self.prev_poll=t
        if held==self.held and t-self.last_intent<100_000:return
        self.held=list(held)
        self.last_intent=t
        self.append(dict(kind="intent",seq=self.intents,t_us=t,held=self.held))
        self.intents+=1

    def finish(self,t,reason,hp=None):
        require(self.frames and self.intents and not self.complete)
        self.rows.append(footer(max(t,self.last),reason,self.frames,self.intents,self.samples,self.gap,hp))
        self.complete=True
        return self.rows

def validate(rows):
    require(4<=len(rows)<=MAX_ROWS)
    start=rows[0]
    require(start==header(start["session_code"],start["round"],start.get("collector")))
    last=frames=intents=0
    for r in rows[1:-1]:
        require(type(r) is dict and type(r["t_us"]) is int and
                last<=r["t_us"]<=(MAX_SECONDS+1)*1_000_000 and type(r["seq"]) is int)
        last=r["t_us"]
        if r["kind"]=="frame":
            require(r.keys()=={"kind","seq","t_us","read_us","self","target","distance"})
            require(frames==r["seq"] and type(r["read_us"]) is int and 0<=r["read_us"]<=MAX_GAP)
            validate_actor(r["self"])
            validate_actor(r["target"])
            if not frames:require(last==0 and r["self"]["rel_x"]==r["self"]["rel_z"]==0)
            d=math.hypot(*(r["self"][k]-r["target"][k] for k in ("rel_x","rel_z")))
            require(number(r["distance"]) and abs(d-r["distance"])<=.00001)
            frames+=1
        else:
            require(frames and r.keys()=={"kind","seq","t_us","held"} and
                    r["kind"]=="intent" and r["seq"]==intents)
            validate_intent(r["held"])
            intents+=1
    end=rows[-1]
    require(frames and intents and type(end["t_us"]) is int and last<=end["t_us"]<=(MAX_SECONDS+2)*1_000_000)
    require(type(end["input_polls"]) is int and intents<=end["input_polls"]<=100_000 and
            type(end["max_poll_gap_us"]) is int and 0<=end["max_poll_gap_us"]<=MAX_GAP)
    require(end==footer(end["t_us"],end["reason"],frames,intents,end["input_polls"],end["max_poll_gap_us"],end["terminal_hp"]))
    return rows

def read_local(path):
    require(LOCAL.fullmatch(path.name) and not path.is_symlink() and path.stat().st_size<=MAX_PACKED)
    rows=[]
    with gzip.open(path,"rb") as stream:
        budget=MAX_BYTES
        while raw:=stream.readline(8192):
            require(raw.endswith(b"\n") and len(rows)<MAX_ROWS)
            budget-=len(raw)
            require(budget>=0)
            rows.append(json.loads(raw))
    return validate(rows)

def preview_stats(rows):
    """Summarize a validated clip. Intent heartbeats and modifier edges are not attacks."""
    frames=[r for r in rows if r["kind"]=="frame"]
    actors=("self","target")
    def health(frame):return [frame[side]["hp"] for side in actors]
    def timed(actor):
        return (actor.get("animation_clock_observed") is True and
                "animation_internal_id" in actor and "animation_elapsed_seconds" in actor)
    presses={}
    held=set()
    for r in rows:
        if r["kind"]!="intent":continue
        active=set(r["held"])-{"modifier"}
        for name in active-held:
            presses[name]=presses.get(name,0)+1
        held=active
    return dict(first=health(frames[0]),last=health(frames[-1]),
                terminal=rows[-1]["terminal_hp"],
                timed=sum(all(timed(f[s]) for s in actors) for f in frames),
                presses=presses)

@contextmanager
def _new_output(path):
    """Expose a completed local file only if its name is still available."""
    if path.exists() or path.is_symlink():raise FileExistsError(path)
    tmp=path.parent/("."+uuid.uuid4().hex+".part")
    raw=tmp.open("xb")
    try:
        with raw:
            yield raw
        if os.name=="nt":
            tmp.rename(path)  # Windows refuses to replace an existing destination.
        else:
            os.link(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)

def _write_gzip(rows,raw):
    budget=MAX_BYTES
    with gzip.GzipFile(filename="",fileobj=raw,mode="wb",compresslevel=2,mtime=0) as z:
        for row in rows:
            line=encoded(row)
            budget-=len(line)
            require(budget>=0)
            z.write(line)
    require(raw.tell()<=MAX_PACKED)

def save_gzip(rows,path):
    validate(rows)
    with _new_output(path) as raw:
        _write_gzip(rows,raw)

def folder_ok(directory):
    directory.mkdir(parents=True,exist_ok=True)
    require(not directory.is_symlink() and not directory.is_junction())
    if shutil.disk_usage(directory).free<RESERVE+MAX_PACKED:
        raise OSError("storage")
    used=sum(p.stat().st_size for p in directory.iterdir() if LOCAL.fullmatch(p.name))
    if used+MAX_PACKED>LOCAL_LIMIT:raise OSError("quota")

def save_local(rows,directory):
    folder_ok(directory)
    path=directory/(uuid.uuid4().hex[:16].upper()+".jsonl.gz")
    save_gzip(rows,path)
    return path

def export_local(source,directory):
    rows=read_local(source)
    h=rows[0]
    name=f"{h['session_code']}_R{h['round']:04d}_player.jsonl.gz"
    path=Path(directory)/name
    save_gzip(rows,path)
    return path

def export_session(sources,directory):
    """Export one validated session, retaining only one decoded segment at a time."""
    segments={}
    code=None
    for source in sources:
        source=Path(source)
        require(not source.parent.is_symlink() and not source.parent.is_junction())
        h=summary(source)
        if code is None:code=h["session_code"]
        require(h["session_code"]==code and h["round"] not in segments)
        segments[h["round"]]=source
    require(segments)
    directory=Path(directory)
    require(directory.is_dir() and not directory.is_symlink() and not directory.is_junction())
    path=directory/f"{code}_player.zip"
    with _new_output(path) as raw:
        with zipfile.ZipFile(raw,"w",compression=zipfile.ZIP_STORED,allowZip64=False) as archive:
            for number,source in sorted(segments.items()):
                rows=read_local(source)
                require(rows[0]==header(code,number,rows[0].get("collector")))
                with io.BytesIO() as buf:
                    _write_gzip(rows,buf)
                    # Fixed ZIP metadata and fresh gzip headers keep local paths and times private.
                    info=zipfile.ZipInfo(f"{code}_R{number:04d}_player.jsonl.gz")
                    archive.writestr(info,buf.getvalue())
                del rows
                require(raw.tell()<=LOCAL_LIMIT)
        require(raw.tell()<=LOCAL_LIMIT)
    return path

def summary(path):
    require(LOCAL.fullmatch(path.name) and path.is_file() and not path.is_symlink() and path.stat().st_size<=MAX_PACKED)
    with gzip.open(path,"rb") as z:
        h=json.loads(z.readline(1024))
    require(h==header(h["session_code"],h["round"],h.get("collector")))
    return h
