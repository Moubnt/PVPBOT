"""Keep a short, indexed example of each requested technique in a win and a loss."""
from bisect import bisect_left, bisect_right
from pathlib import Path
import os
from uuid import uuid4

from pvpbot2 import training_desk as desk
from . import whiff_spacing as timing


SLOTS={timing.OBSERVED:'post_whiff_first_light',timing.ANTICIPATED:'anticipated_first_light',
       timing.RUN_OBSERVED:'running_whiff_first_light',timing.RUN_ANTICIPATED:'running_anticipated_first_light',
       timing.FIRST_OBSERVED:'any_whiff_first_light',timing.FIRST_ANTICIPATED:'any_anticipated_first_light',
       '避开跑攻判定后抓后摇':'running_punish','后滚拉开再回刺':'backroll_counter',
       '滚攻防御取消接轻击净命中':'rolling_cancel_hit','跑攻防御取消接轻击净命中':'running_cancel_hit',
       '对手判定期间翻滚后反刺':'dodge_counter','收招后反击':'recovery_counter'}


def keep(report,destination):
    import cv2
    import json
    from contextlib import ExitStack
    captured=[]
    with ExitStack() as opened:
        streams={}
        for game in report['games']:
            if not game['accounted'] or game['outcome'] not in ('win','loss'):continue
            for case in game['cases']:
                if case['kind'] not in SLOTS:continue
                slot=destination/SLOTS[case['kind']]/game['outcome']
                if (slot/'clip.json').is_file():continue
                run=Path(game['source_run']) if game.get('source_run') else Path(report['exam']).parent.parent
                if not (run/'learner/review.mp4').is_file():continue
                if run not in streams:
                    with (run/'learner/video_index.jsonl').open(encoding='utf8') as stream:
                        index=[json.loads(row) for row in stream if row.strip()]
                    cap=cv2.VideoCapture(str(run/'learner/review.mp4'))
                    opened.callback(cap.release)
                    streams[run]=cap,index,[r['capture_arrived_at'] for r in index]
                cap,index,times=streams[run]
                start=max(case['hit']-5.,game['start'])
                end=min(case['hit']+1.5,game['end'])
                lo,hi=bisect_left(times,start),bisect_right(times,end)-1
                hit=bisect_left(times,case['hit'])
                if (hi<=lo or hit>hi or times[hit]-case['hit']>.35
                        or times[lo]-start>.5 or end-times[hi]>.5):continue
                first,last=index[lo]['video_frame'],index[hi]['video_frame']
                fps=cap.get(cv2.CAP_PROP_FPS)
                if not cap.isOpened() or fps<=0 or last<=first:continue
                slot.mkdir(parents=True,exist_ok=True)
                temp=slot/(uuid4().hex+'.mp4')
                try:
                    writer=cv2.VideoWriter(str(temp),cv2.VideoWriter_fourcc(*'mp4v'),fps,(640,360))
                    try:
                        if not writer.isOpened():raise OSError('技法录像写入失败')
                        cap.set(cv2.CAP_PROP_POS_FRAMES,first)
                        for _ in range(first,last+1):
                            ok,frame=cap.read()
                            if not ok:raise OSError('技法录像解码中断')
                            writer.write(cv2.resize(frame,(640,360)))
                    finally:writer.release()
                    os.replace(temp,slot/'clip.mp4')
                finally:temp.unlink(missing_ok=True)
                desk.save(slot/'clip.json',dict(version=report['version'],exam=report['exam'],source=str(run),
                          episode=game['episode'],outcome=game['outcome'],case=case,frames=[first,last],
                          hit_offset_s=(index[hit]['video_frame']-first)/fps,review_version=report['review_version']))
                captured.append(str(slot/'clip.mp4'))
    return captured
