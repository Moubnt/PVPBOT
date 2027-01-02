"""Offline inspection and demonstration batches. No network, game or paired file required."""
from __future__ import annotations
import argparse
from bisect import bisect_right
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"deployment"/"phase3_collector"))
from duel_data import ACTIONS, MAX_BYTES, MAX_ROWS, MAX_PACKED, require, validate
from pair_review import load, inspect

def sessions(path):
    """Read one raw segment or a PlayerCollector ZIP. Never extract the sender's files."""
    path=Path(path)
    if path.suffix.lower()!=".zip":
        rows=load(path)
        require(bool(rows) and rows[0].get("side") in ("host","player"))
        inspect(rows,rows[0]["side"])
        yield rows
        return
    require(path.stat().st_size<=1_000_000_000)
    with zipfile.ZipFile(path) as z:
        members=z.infolist()
        require(0<len(members)<=9999)
        last=0
        code=None
        total=0
        for entry in members:
            require(entry.compress_type==zipfile.ZIP_STORED and entry.file_size<=MAX_PACKED)
            with z.open(entry) as packed,gzip.GzipFile(fileobj=packed) as stream:
                rows=[]
                budget=MAX_BYTES
                while line:=stream.readline(8192):
                    budget-=len(line)
                    total+=len(line)
                    require(line.endswith(b"\n") and budget>=0 and len(rows)<MAX_ROWS and total<=4_000_000_000)
                    rows.append(json.loads(line))
                require(packed.read(1)==b"")
            validate(rows)
            h=rows[0]
            if code is None:code=h["session_code"]
            require(code==h["session_code"] and last<h["round"])
            last=h["round"]
            require(entry.filename==f"{code}_R{last:04d}_player.jsonl.gz")
            yield rows

def usable(f):
    for name in ("self","target"):
        a=f[name]
        if not (a.get("valid") is True and a.get("animation_clock_observed") is True and
                type(a.get("animation_internal_id")) is int and
                all(type(a.get(k)) in (float,int) and math.isfinite(a[k])
                    for k in ("animation_elapsed_seconds","hp","max_hp","stamina","max_stamina","facing_x","facing_z"))
                and a["max_hp"]>0 and a["max_stamina"]>0):
            return False
    return True

def distance(f):
    if "distance" in f:return f["distance"]
    return math.hypot(*(f["self"][k]-f["target"][k] for k in ("position_x","position_z")))

def hp(f):
    return [f[x]["hp"] for x in ("self","target")]

def analysis(rows):
    h,end=rows[0],rows[-1]
    side=h["side"]
    frames=[x for x in rows if x["kind"]=="frame"]
    require(frames and len(frames)==end["frames"])
    for i,f in enumerate(frames):
        require(f["seq"]==i and (not i or f["t_us"]>frames[i-1]["t_us"]))
    terminal=end["terminal_hp"]
    require(end["terminal_confirmed"] is (terminal is not None))
    result="未判定"
    if terminal is not None:
        require(len(terminal)==2 and all(type(n) is int and n>=0 for n in terminal) and 0 in terminal)
        result="同归" if not any(terminal) else "本机胜" if terminal[1]==0 else "本机负"
    # A private arena may respawn the survivor before the terminal read.
    # Keep the actual zero-HP observation for outcome verification, but do
    # not turn a late heal/reset into a reliable margin or a damage target.
    observed_terminal=terminal
    terminal_issue=None
    if terminal is not None:
        previous=hp(frames[-1])
        if any(type(n) is not int or n<0 for n in previous):
            terminal_issue="invalid_last_live_hp"
        elif any(a>b for a,b in zip(terminal,previous)):
            terminal_issue="hp_increased_after_last_live_frame"
        if terminal_issue:
            terminal=None
    events=sorted((x for x in rows if x["kind"] in ("intent","key")),key=lambda x:x["t_us"])
    times=[f["t_us"] for f in frames]
    ticks=[x["t_us"] for x in events]
    samples=[]
    history=[]
    gaps=[]
    skipped=Counter()
    for i,f in enumerate(frames):
        t=times[i]
        if i and t-times[i-1]>100000:gaps.append(t)
        if i and hp(f)!=hp(frames[i-1]):
            history.append(dict(t_us=t,hp=hp(f),gap=t in gaps))
        if not usable(f):skipped["state"]+=1;continue
        if i+1>=len(frames) or times[i+1]-t>100000 or not usable(frames[i+1]):
            skipped["boundary"]+=1;continue
        stop=times[i+1]
        sample=dict(side=side,session=h["session_code"],segment=h["round"],t_us=t,
                    self=f["self"],target=f["target"],distance=distance(f))
        if side=="player":
            # Use only observations completed before the intent. Keep all short taps
            # and releases within a tick. Carry a held state, never a future input.
            read=t+f["read_us"]
            if read>=stop:skipped["late"]+=1;continue
            begin=bisect_right(ticks,read)-1
            labels=[]
            if begin>=0 and read-ticks[begin]<=150000:
                labels.append(dict(t_us=read,held=events[begin]["held"]))
            j=begin+1
            while j<len(events) and ticks[j]<stop:
                labels.append(dict(t_us=ticks[j],held=events[j]["held"]))
                j+=1
            if not labels:skipped["missing"]+=1;continue
            # Retain modifier state in the source recording for diagnosis only.
            # Training should give the same label to Shift+LMB and a dedicated heavy key.
            for intent in labels:
                intent["held"]=[a for a in intent["held"] if a!="modifier"]
            sample.update(read_us=f["read_us"],intents=labels)
        else:
            if f.get("action") is None or f.get("submit_t") is None:
                skipped["no_submission"]+=1;continue
            act,mask=f["action"],f["mask"]
            require(len(act)==3 and len(mask)==28 and all(type(x) is bool for x in mask))
            require(all(type(a) is int and 0<=a<n and mask[offset+a] for a,n,offset in zip(act,(9,3,16),(0,9,12))))
            sample.update(action=act,mask=mask,held=f["held"],logp=f["logp"],decision_t=f["decision_t"],
                          submit_t=f["submit_t"],version=h["version"])
        samples.append(sample)
    status=dict(side=side,segment=h["round"],frames=len(frames),samples=len(samples),
                skipped=dict(skipped),events=len(events),gaps_us=gaps,
                initial_hp=hp(frames[0]),last_live_hp=hp(frames[-1]),terminal_hp=terminal,
                observed_terminal_hp=observed_terminal,terminal_hp_issue=terminal_issue,
                result=result,reason=end["reason"],hp_changes=history)
    if side=="player":status.update(max_poll_gap_us=end["max_poll_gap_us"])
    return status,samples

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("path",type=Path)
    p.add_argument("--out",type=Path,help="New private folder for aligned JSONL and per-segment reports")
    args=p.parse_args()
    if args.out:args.out.mkdir(parents=True,exist_ok=False)
    for rows in sessions(args.path):
        status,samples=analysis(rows)
        if args.out:
            base=args.out/f"{status['side']}_{status['segment']:04d}"
            with base.with_suffix(".jsonl").open("x",encoding="utf8") as dst:
                for s in samples:print(json.dumps(s,allow_nan=False,separators=(",",":")),file=dst)
            base.with_suffix(".json").write_text(json.dumps(status,ensure_ascii=False,indent=2),"utf8")
        print(json.dumps({k:v for k,v in status.items() if k!="hp_changes"},ensure_ascii=False))

if __name__=="__main__":main()
