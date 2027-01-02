"""Per-install bindings. Only semantic actions enter a recording, never these settings."""
import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

LABELS = dict(forward="前进", back="后退", left="左移", right="右移",
              sprint_roll="冲刺 / 翻滚", jump="跳跃", crouch="蹲伏", light="轻攻击",
              guard="防御", heavy="重攻击", skill="战技")
EXTRA = dict(e="互动 / 随身包", item4="随身包方向（原 4）")
SYSTEM = dict(map="地图（暂停）", start="开始", stop="停止")
LOGICAL = dict(zip(("w","s","a","d","space","jump","crouch","light","guard","heavy","skill"), LABELS))
LOGICAL.update(e="e", item4="item4")
GENERIC_MODS = ("Shift","Ctrl","Alt")
SIDES = {side+mod:mod for mod in GENERIC_MODS for side in ("L","R")}
MODS = (*GENERIC_MODS,*SIDES)
MOUSE = {"鼠标左键":1,"鼠标右键":2,"鼠标中键":4,"鼠标侧键1":5,"鼠标侧键2":6}
FUNCTION = {f"F{i}":111+i for i in range(1,25)}
VK = {**MOUSE, "Space":32, **{k:ord(k) for k in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"},
      "Shift":16, "Ctrl":17, "Alt":18, **dict(zip(SIDES,range(160,166))),
      "↑":38,"↓":40,"←":37,"→":39,
      "Tab":9,"Backspace":8,"CapsLock":20,"Insert":45,"Delete":46,
      "Home":36,"End":35,"PageUp":33,"PageDown":34,
      **{f"Num{i}":96+i for i in range(10)},
      "Num*":106,"NumAdd":107,"Num-":109,"Num.":110,"Num/":111,
      **dict(zip(";=,-./" + chr(96) + "[\\]'",[186,187,188,189,190,191,192,219,220,221,222])),
      **FUNCTION}
NAMES = {s.casefold():s for s in VK}
NAMES.update({"空格":"Space","左键":"鼠标左键","右键":"鼠标右键","中键":"鼠标中键",
              "mmb":"鼠标中键","x1":"鼠标侧键1","x2":"鼠标侧键2","lmb":"鼠标左键","rmb":"鼠标右键",
              "up":"↑","down":"↓","left":"←","right":"→","control":"Ctrl",
              "mouse4":"鼠标侧键1","mouse5":"鼠标侧键2"})
for key,mod in SIDES.items():
    for side in (("Left ","左") if key[0]=="L" else ("Right ","右")):
        NAMES[(side+mod).casefold()]=key

def defaults(role):
    assert role in ("runner","player")
    keys = dict(zip(LABELS, ("W","S","A","D","Space","F","Shift","鼠标左键","鼠标右键","←","→")))
    if role == "runner":
        keys.update(e="E",item4="4")
    return dict(keys,map="G",start="F11",stop="F10")

def chord(text):
    text=re.sub(r"num\+$","NumAdd",text.strip().replace("＋","+"),flags=re.I)
    parts = tuple(NAMES.get(p.strip().casefold()) for p in text.split("+"))
    if None in parts or len(parts)>2 or len(parts)==2 and (parts[0] not in MODS or parts[1] in MODS):
        raise ValueError("请选择有效按键，组合键可填 Shift+J 或 Ctrl+鼠标左键。")
    if (SIDES.get(parts[0],parts[0]),*parts[1:]) in (
            ("Alt","Tab"),("Alt","F4"),("Alt","Space"),("Ctrl","Tab"),("Ctrl","F4")):
        raise ValueError("请避开系统快捷键。")
    return parts

class Layout:
    def __init__(self, role, settings=None):
        self.role=role
        self.labels={**LABELS, **(EXTRA if role=="runner" else {}), **SYSTEM}
        values=defaults(role) if settings is None else settings
        if not isinstance(values,dict) or values.keys()!=self.labels.keys():
            raise ValueError("键位配置不完整，请重新设置。")
        self.values={}
        self.bindings={}
        taken={}
        for name,title in self.labels.items():
            text=values[name]
            if type(text)!=str or not text.strip() or len(text)>72:
                raise ValueError(f"请填写{title}。")
            try: options=tuple(chord(s) for s in text.split("|"))
            except ValueError as exc: raise ValueError(f"{title}　{exc}") from None
            if len(options)>1 and (role!="player" or name not in LABELS or len(options)>2):
                raise ValueError(f"{title}只能选一个主键。")
            for keys in options:
                if name in SYSTEM or name in EXTRA:
                    if len(keys)!=1 or keys[0] in MODS and name in SYSTEM:
                        raise ValueError(f"{title}请选单键。")
                    if name in ("start","stop") and keys[0] not in FUNCTION:
                        raise ValueError("开始和停止请用不同的 F 功能键。")
                if keys in taken:
                    raise ValueError(f"{title}和{self.labels[taken[keys]]}重复使用了 {'+'.join(keys)}。")
                taken[keys]=name
            self.values[name]="|".join("+".join(k) for k in options)
            self.bindings[name]=options
        used=set()
        prefixes=set()
        self.combat=[]
        for keys,name in taken.items():
            if name in SYSTEM:continue
            used.update(keys)
            prefixes.update(keys[:-1])
            if name in LABELS:
                self.combat.append((name,tuple(VK[k] for k in keys)))
        # Movement and sprint must stay independently held while attacking.
        # LMB and Shift+LMB remain valid alternatives for attack actions.
        needs_hold={"forward","back","left","right","sprint_roll","e","item4"}
        owners={}
        for keys,name in taken.items():
            owners.setdefault(keys[-1],set()).add(name)
        if any(len(names)>1 and needs_hold.intersection(names) for names in owners.values()):
            raise ValueError("方向、冲刺和随身包需要独立按键，不能与其他动作共用组合键末键。")
        if role=="runner":
            # A movement chord stays down during an attack. If e.g. Shift+W moves
            # forward and Shift+LMB is heavy, the model cannot produce a running
            # light with LMB. Reject the ambiguous route before loading.
            move_prefixes={k[0] for k,n in taken.items() if len(k)==2 and n in needs_hold}
            if any(len(k)==2 and k[0] in move_prefixes and (k[1],) in taken for k in taken):
                raise ValueError("移动或冲刺会改变其他按键的动作。请为冲突的动作选择游戏中的独立备用键。")
        families={SIDES.get(k,k) for k in used}
        # Windows reports the generic VK as down when either physical side is held.
        if any(k in used and mod in used for k,mod in SIDES.items()):
            raise ValueError("同一修饰键请统一使用通用名称或明确左右侧。")
        if (("Alt" in families and used.intersection({"Tab","F4","Space"}))
                or ("Ctrl" in families and used.intersection({"Tab","F4"}))):
            raise ValueError("请避开系统快捷键。")
        for k in prefixes:
            if (k,) in taken:
                raise ValueError(f"{k} 已作组合键前缀，不能同时单独触发{self.labels[taken[(k,)]]}。")
        for k in SYSTEM:
            if self.values[k] in used:
                raise ValueError(f"请将{SYSTEM[k]}设为独立按键。")
        self.start,self.stop,self.map=(VK[self.values[n]] for n in ("start","stop","map"))
        self.menu=tuple(dict.fromkeys([27,91,92,13,self.map]+[VK[k] for k in ("Tab","Alt") if k not in families]))
        self.poll=tuple(dict.fromkeys(k for _,keys in self.combat for k in keys))
        self.modifiers={VK[k] for k in prefixes}
        self.by_trigger={}
        for name,keys in self.combat:
            self.by_trigger.setdefault(keys[-1],{})[keys[0] if len(keys)>1 else None]=name

    def describe(self,text):
        return re.sub(r'F1[01](?![0-9])',
                      lambda m:self.values["start" if m[0]=="F11" else "stop"], text)

    def actions(self, state, owners=None):
        # Called only inside the guarded game sampling loop. Keep the v2 label order.
        down={k for k in self.poll if state(k)&0x8000}
        # The caller owns this state for one uninterrupted capture segment only.
        # Lifting Shift before LMB must not generate a second light attack.
        # A later modifier is still observable as a separate modifier transition.
        if owners is None:owners={}
        for key,bindings in self.by_trigger.items():
            if key not in down:
                owners.pop(key,None)
            elif key not in owners:
                matches={action for prefix,action in bindings.items() if prefix in down}
                # Two competing modifiers cannot prove either attack. Never emit both.
                owners[key]=(next(iter(matches)) if len(matches)==1 else
                             None if matches else bindings.get(None))
        active=set(owners.values())
        return [k for k in LABELS if k in active]+(["modifier"] if down & self.modifiers else [])

def read_layout(folder, role):
    path=Path(folder)/"keybindings.json"
    try:
        if path.stat().st_size>8192:raise ValueError("键位文件过大")
        saved=json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(saved,dict) or saved.get("role")!=role or saved.get("version")!=1 or not isinstance(saved.get("bindings"),dict):
            raise ValueError("键位文件不匹配")
        return Layout(role,saved["bindings"])
    except FileNotFoundError:
        return Layout(role)

def save_layout(folder, layout):
    path=Path(folder)/"keybindings.json"
    data=dict(version=1,role=layout.role,bindings=layout.values)
    tmp=None
    try:
        with NamedTemporaryFile(mode="w",encoding="utf8",dir=folder,delete=False) as f:
            tmp=Path(f.name)
            json.dump(data,f,ensure_ascii=False,indent=2)
        os.replace(tmp,path)
    finally:
        if tmp:tmp.unlink(missing_ok=True)

def editor(parent,folder,role,current):
    import tkinter as tk
    from tkinter import ttk, messagebox
    dlg=tk.Toplevel(parent)
    from ui_language import translate,T
    dlg.title("键位设置 · "+("代打面板" if role=="runner" else "玩家采集器"))
    dlg.transient(parent)
    dlg.resizable(False,False)
    outer=ttk.Frame(dlg,padding=14)
    outer.pack(fill="both",expand=True)
    ttk.Label(outer,text="请对照游戏填写。若 Shift 是蹲伏，请勿选 Shift + 鼠标预设。").pack(anchor="w")
    ttk.Label(outer,text="从列表选择，或输入组合键，例如 Shift+J。开始和停止可换其他 F 键。").pack(anchor="w",pady=(3,10))
    body=ttk.Frame(outer)
    body.pack(fill="x")
    sample=current or Layout(role)
    choices=list(VK)+[m+"+"+k for m in GENERIC_MODS for k in MOUSE]
    fields={}
    for idx,(name,title) in enumerate(sample.labels.items()):
        row,col=idx%8,2*(idx//8)
        ttk.Label(body,text=title).grid(row=row,column=col,sticky="w",padx=(10 if col else 0,7),pady=3)
        entry=ttk.Combobox(body,width=18,values=list(FUNCTION) if name in ("start","stop") else [T(k) for k in choices])
        entry.grid(row=row,column=col+1,sticky="ew",pady=3)
        fields[name]=entry
    if role=="player":
        ttk.Label(outer,text="同一动作有两个键时，用 | 分隔，例如 ←|Shift+鼠标左键。").pack(anchor="w",pady=(10,0))
    else:
        ttk.Label(outer,text="同一动作有多个键时，优先选独立键。组合键请与游戏一致。").pack(anchor="w",pady=(10,0))
    def fill(values):
        for name,entry in fields.items():entry.set(T(values[name]))
    fill(sample.values)
    result=[]
    def save():
        try:
            candidate=Layout(role,{k:e.get() for k,e in fields.items()})
            save_layout(folder,candidate)
        except ValueError as e:
            messagebox.showwarning(T("请检查键位"),T(str(e)),parent=dlg)
            return
        except OSError:
            messagebox.showerror(T("无法保存"),T("请将软件解压到可写目录。"),parent=dlg)
            return
        result.append(candidate)
        dlg.destroy()
    foot=ttk.Frame(outer)
    foot.pack(fill="x",pady=(15,0))
    ttk.Button(foot,text="方向键预设",command=lambda:fill(defaults(role))).pack(side="left")
    def combo():
        vals=defaults(role)
        vals.update(crouch="X",heavy="Shift+鼠标左键",skill="Shift+鼠标右键")
        fill(vals)
    ttk.Button(foot,text="Shift + 鼠标预设",command=combo).pack(side="left",padx=6)
    ttk.Button(foot,text="保存",command=save).pack(side="right")
    ttk.Button(foot,text="取消",command=dlg.destroy).pack(side="right",padx=6)
    dlg.bind("<Escape>",lambda _:dlg.destroy())
    translate(dlg)
    dlg.grab_set()
    parent.wait_window(dlg)
    return result[0] if result else current
