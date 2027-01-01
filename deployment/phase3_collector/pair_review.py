"""Offline check for a duel_local_v2 pair, no training or automatic submission."""
from __future__ import annotations
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import median
from duel_data import SCHEMA, identify, require, validate

def load(path):
    # Untrusted input is treated as bounded JSON only. Never import, execute or unpack.
    rows=[]
    budget=96*1024*1024
    if path.stat().st_size>32*1024*1024:raise ValueError
    with gzip.open(path,"rb") as f:
        while line:=f.readline(65536):
            budget-=len(line)
            require(len(rows)<100_000 and line.endswith(b"\n") and budget>=0)
            rows.append(json.loads(line))
    return rows

def inspect(rows,side):
    h=rows[0]
    require(h["kind"]=="start" and h["schema"]==SCHEMA and h["side"]==side and rows[-1]["kind"]=="end")
    identify(h["session_code"],h["round"])
    if side=="player":validate(rows)
    else:require(h["frozen"] is True and rows[-1]["released"] is True)
    channels=("self","target") if side=="host" else ("target","self")
    times=defaultdict(list)
    last=-1
    previous=[None,None]
    frames=0
    for row in rows[1:-1]:
        if row["kind"]!="frame":continue
        t=row["t_us"]
        require(type(t) is int and last<t<=3_600_000_000 and (last>=0 or t==0))
        gap=t-last>250_000 and last>=0
        last=t
        frames+=1
        for actor,key in enumerate(channels):
            hp=row[key]["hp"]
            require(type(hp) is int and 0<=hp<=1_000_000)
            if previous[actor] is not None and previous[actor]>hp and not gap:
                times[(actor,previous[actor],hp)].append(t)
            previous[actor]=hp
    require(frames==rows[-1]["frames"] and frames>0)
    return times

def compare(host,player):
    a=inspect(host,"host")
    b=inspect(player,"player")
    if any(host[0][key]!=player[0][key] for key in ("session_code","round")):
        raise ValueError("两端配对码或局号不同")
    points=[(k[0],v[0],b[k][0]) for k,v in a.items() if len(v)==len(b.get(k,[]))==1]
    result=dict(session_code=host[0]["session_code"],round=host[0]["round"],host_model=host[0].get("version"),
                player_stop=player[-1]["reason"],player_terminal=player[-1]["terminal_confirmed"],
                host_terminal=host[-1]["terminal_confirmed"],matched_hp_edges=len(points),
                offset_us=None,status="insufficient_evidence",training_approved=False)
    if len(points)<3 or len({p[0] for p in points})!=2:return result
    # Replication delay biases the two directions differently. Weight them equally.
    directions=[median(t-u for who,t,u in points if who==i)for i in (0,1)]
    estimate=round(sum(directions)/2)
    residual=sorted(abs(t-u-estimate)for _,t,u in points)
    span=min(max(p[j] for p in points)-min(p[j] for p in points)for j in (1,2))
    result.update(median_abs_error_us=median(residual),max_abs_error_us=max(residual),
                  anchor_span_us=span,per_actor_us=directions)
    if span>=2_000_000 and max(residual)<=150_000:
        result.update(offset_us=estimate,status="diagnostic_only")
    else:result["status"]="timing_check_required"
    return result

if __name__=="__main__":
    ap=argparse.ArgumentParser(description="校对两端的配对码、局号和扣血时间。仅用于离线诊断。")
    ap.add_argument("host",type=Path)
    ap.add_argument("player",type=Path)
    args=ap.parse_args()
    try:
        print(json.dumps(compare(load(args.host),load(args.player)),ensure_ascii=False,indent=2))
    except Exception:
        ap.error("请核对双方文件、配对码、局号和记录是否完整。")
