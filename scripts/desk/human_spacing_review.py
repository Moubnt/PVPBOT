"""Review the human's recorded mouse timing and bilateral positions on the human PC's clock."""
from bisect import bisect_left,bisect_right
from collections import defaultdict
from pathlib import Path
import math

from pvpbot2 import training_desk as desk
from scripts.train_human_clone import sha
from . import tactical_review as t, whiff_spacing as w


def review(run):
    groups=defaultdict(list);proofs=defaultdict(dict);split={}
    raw=run/'human_partner/samples.jsonl'
    for part in ('train','validation'):
        folder=run/'clone_dataset'/part
        manifest=desk.read(folder/'manifest.json')
        source=next((p,h) for p,h in manifest['source_evidence'].items() if Path(p).resolve()==raw.resolve())
        if sha(raw)!=source[1]:raise ValueError('原始人工采样的摘要不符')
        for row in desk.read(folder/'source_rows.json'):
            game=row['round']
            if split.setdefault(game,part)!=part:raise ValueError('同一局出现在两组示范中')
            proof=row.get('proof') or {}
            if proof.get('actual_animation')!=w.FIRST_LIGHT:continue
            event=proof['event']
            if event.get('injected') or event['kind']!='mouse' or event['message']!=513:continue
            proofs[game][proof['confirmation_sequence']]=dict(action_id=event['source_sample'],submitted_at=event['at'])
    for row in t.rows(raw):
        if row['input'].get('human_capture_phase')=='human_combat':
            groups[row['input']['human_round']].append(row)
    games=[]
    for game,rows in groups.items():
        frames=[];positions={};events=[];confirmed={};swings=[];prev=None
        for row in rows:
            own,foe=row['slots'][:2];now=row['read_ended'];seq=row['sequence']
            def clock(v):
                return dict(observed=v['animation_clock_observed'],internal_id=v['animation_internal_id'],
                            elapsed_s=v['animation_elapsed_seconds'])
            frame=dict(sample_id=seq,sampled_at=now,valid=bool(own['valid'] and foe['valid']),
                external_gap=row['external_gap'],self_animation_clock=clock(own),enemy_animation_clock=clock(foe),
                self_guard_break_context=dict(actual_guard_held='guard' in row['input']['human_os_held']))
            frames.append(frame)
            pair=tuple((v['position_x'],v['position_z']) for v in (own,foe))
            if all(isinstance(x,(int,float)) and math.isfinite(x) for point in pair for x in point):positions[seq]=pair
            if prev and frame['valid'] and not frame['external_gap'] and now-prev['read_ended']<=.10:
                for k,(role,body) in enumerate((('self',own),('enemy',foe))):
                    old=prev['slots'][k]
                    if old['valid'] and old['local_id']==body['local_id'] and old['hp']>body['hp']:
                        events.append(dict(actor=role,interval_start=prev['read_ended'],interval_end=now,amount=old['hp']-body['hp']))
            if seq in proofs[game] and own['animation_internal_id']==w.FIRST_LIGHT:
                confirmed[now,w.FIRST_LIGHT]=proofs[game][seq]
            enemy=frame['enemy_animation_clock'];i=len(frames)-1
            if frame['valid'] and not frame['external_gap'] and t.attack(enemy):
                if (not swings or swings[-1][-1]!=i-1 or t.restart(frames[i-1]['enemy_animation_clock'],enemy)
                        or now-frames[i-1]['sampled_at']>.10):swings.append([])
                swings[-1].append(i)
            prev=row
        waits=[]
        for span in swings:
            if t.classify(frames[span[0]]['enemy_animation_clock'])[0]!='attack_startup':continue
            active=[i for i in span if t.active_melee(frames[i]['enemy_animation_clock'])]
            recovery=next((i for i in span if t.classify(frames[i]['enemy_animation_clock'])[0]=='after_last_attack_window'),None)
            if not active or recovery is None:continue
            seen=range(span[0],recovery+1)
            if not all(frames[i]['self_animation_clock']['observed'] and frames[i]['sample_id'] in positions for i in seen):continue
            if any(t.attack(frames[i]['self_animation_clock']) or t.dodge_window(frames[i]['self_animation_clock'])
                   or frames[i]['self_guard_break_context']['actual_guard_held'] for i in active):continue
            a=frames[span[0]]['sampled_at'];b=frames[recovery]['sampled_at']
            if any(e['actor']=='self' and a<=e['interval_start']<b for e in events):continue
            distances=[math.dist(*positions[frames[i]['sample_id']]) for i in active]
            waits.append(dict(start=a,miss_observed_at=b,enemy_animation=frames[span[0]]['enemy_animation_clock']['internal_id'],
                              active_distance_m=[round(min(distances),2),round(max(distances),2)]))
        hits=w.swing_hits(frames,positions,events,confirmed)
        followups=[]
        times=[f['sampled_at'] for f in frames]
        for (onset,_),button in confirmed.items():
            at=button['submitted_at']
            j=bisect_right(times,at)-1
            if j<0:continue
            span=next((s for s in swings if s[0]<=j<=s[-1]),None)
            if span is None:continue
            miss=next((s for s in waits if s['start']==times[span[0]]),None)
            if not miss:continue
            k=bisect_left(times,onset)
            while k+1<len(times) and frames[k]['self_animation_clock']['internal_id']==w.FIRST_LIGHT:
                if k>bisect_left(times,onset) and t.restart(frames[k-1]['self_animation_clock'],frames[k]['self_animation_clock']):break
                h=next((e for e in events if e['actor']=='enemy' and e['interval_start']==times[k]),None)
                if h:
                    last=bisect_left(times,h['interval_end']+.4)
                    if last>=len(times) or any(not frames[v]['valid'] or frames[v]['external_gap'] or
                        (v<=k and (not frames[v]['enemy_animation_clock']['observed'] or not frames[v]['self_animation_clock']['observed']))
                        or times[v]-times[v-1]>.10 for v in range(span[0]+1,last+1)):break
                    if not any(p['start_seconds']-.06<=frames[k]['self_animation_clock']['elapsed_s']<=p['end_seconds']+.06
                               for p in t.entry(w.FIRST_LIGHT)['attack_windows']):break
                    if any(e['actor']=='self' and miss['start']<=e['interval_start']<=h['interval_end']+.4 for e in events):break
                    followups.append(dict(miss,button=at,onset=onset,button_after_miss=at>=miss['miss_observed_at'],
                        same_enemy_swing_at_hit=k in span,enemy_phase_at_hit=t.classify(frames[k]['enemy_animation_clock'])[0],
                        enemy_at_hit=frames[k]['enemy_animation_clock']['internal_id'],hit=h['interval_end'],
                        damage=h['amount'],decision_id=button['action_id']))
                    break
                k+=1
        games.append(dict(game=game,split=split.get(game),matched_physical_first_lights=len(confirmed),
                          uneventful_active_windows=waits,first_light_recovery_hits=hits,first_light_responses=followups))
    return dict(source=str(raw),source_sha=sha(raw),games=games,
                definition='逐局以真人端时钟对齐。距离为角色中心水平距离；未受伤且未观察到翻滚、举盾或攻击的敌方有效段，单独记录。命中要求真实鼠标按下、普通轻击第一刀、敌人同一招已进入后摇并实际掉血，前后未换血。')


def save_example(run,report,dest):
    import cv2
    example=next(((g['game'],c) for g in report['games'] for c in g['first_light_responses']
                  if c['button_after_miss']),None)
    if not example:return
    game,case=example
    folder=run/'human_partner'
    index=list(t.rows(folder/'video_index.jsonl'));times=[i['capture_arrived_at'] for i in index]
    lo=bisect_left(times,case['start']-1.3);hi=bisect_right(times,case['hit']+1.)-1
    if not 0<=lo<hi<len(times) or case['hit']>times[hi]:raise ValueError('真人录像没有覆盖所选出手')
    first,last=[index[i]['video_frame'] for i in (lo,hi)]
    source=folder/'review.mp4';out=dest/'human_spacing_first_light.mp4'
    cap=cv2.VideoCapture(str(source));fps=cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened():raise OSError('真人录像打开失败')
    writer=cv2.VideoWriter(str(out),cv2.VideoWriter_fourcc(*'mp4v'),fps,(640,360))
    try:
        if not writer.isOpened():raise OSError('真人录像切片写入失败')
        cap.set(cv2.CAP_PROP_POS_FRAMES,first)
        for _ in range(first,last+1):
            ok,frame=cap.read()
            if not ok:raise OSError('真人录像切片缺帧')
            writer.write(cv2.resize(frame,(640,360)))
    finally:cap.release();writer.release()
    check=cv2.VideoCapture(str(out));count=int(check.get(cv2.CAP_PROP_FRAME_COUNT));check.release()
    if count!=last-first+1:raise ValueError('切片帧数不符')
    report['motion_example']=dict(path=str(out),game=game,source=str(source),source_frames=[first,last],case=case)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args()
    report=review(args.run)
    save_example(args.run,report,args.output.parent)
    desk.save(args.output,report)
    for g in report['games']:
        print(g['game'],g['split'],len(g['uneventful_active_windows']),g['first_light_recovery_hits'])
