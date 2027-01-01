"""Hand a running desk to an updated course after its current update and exam."""
import argparse
from pathlib import Path
import sys
import time
import uuid

import psutil

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from pvpbot2 import desk_session as session


def handoff(expected, *, pause_after=None):
    desk=session.desk
    old=desk.read(session.CURRENT)
    if old['session']!=expected or old.get('ended'):raise RuntimeError('目标会话已变化')
    proc=psutil.Process(old['pid'])
    co=desk.Coordinator(print)
    token=uuid.uuid4().hex
    pause=ROOT/'runs/PAUSE'
    target=old['round'] if pause_after is None else pause_after
    if target<old['round']:
        raise RuntimeError('目标轮已过去')
    while proc.is_running():
        co.guard()
        try:current=desk.read(session.CURRENT)
        except (OSError,ValueError):
            time.sleep(.25)
            continue
        if current['session']!=expected:raise RuntimeError('会话已交接')
        if current.get('ended'):return
        if current['completed']>=target and current['phase']=='本轮结算':
            with pause.open('x',encoding='ascii') as fp:fp.write(token)
            break
        time.sleep(.25)
    if not pause.exists() or pause.read_text(encoding='ascii')!=token:return
    try:
        proc.wait(timeout=240)
    finally:
        if pause.is_file() and pause.read_bytes()==token.encode('ascii'):pause.unlink()
    co.guard()
    current=desk.read(session.CURRENT)
    if current['session']!=expected or current.get('phase') not in ('已停止','已完成') or current.get('human_trial'):
        raise RuntimeError('原会话未完成安全交接')
    if pause_after is not None:
        desk.save(Path(current['chain'])/'experiment_handoff.json',
                  dict(session=expected,completed=current['completed'],version=current['model'],
                       scope='release at settled round for in-room mechanics experiment'))
        return
    session.run(co,session.options(desk.read(session.OPTIONS)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session')
    parser.add_argument('--pause-after',type=int,help='在该轮完整结算后交给专项实验')
    args=parser.parse_args()
    handoff(args.session,pause_after=args.pause_after)
