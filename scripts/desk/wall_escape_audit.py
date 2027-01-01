"""Read a peer battle's own clock, actions and animation tracks. Never controls the game."""
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
import argparse
import json
import math
from pathlib import Path

ROLL={27110,27111,27112,27113}
RUN={10020210,2020210}
VERSIONS={'mirror-breakaway-wall-turn-v2','mirror-breakaway-wall-run-v3','mirror-recovery-pressure-v4'}


def rows(file,containing=()):
    with file.open(encoding='utf8') as f:
        for line in f:
            if line.endswith('\n') and (not containing or any(token in line for token in containing)):
                yield json.loads(line)


@dataclass
class Frame:
    t:float
    seq:int
    body:int
    phase:float
    xy:tuple
    foe:tuple
    held:frozenset
    valid:bool


def frames(file):
    for r in rows(file):
        a,b=r['slots'][:2]
        xy=(a.get('position_x'),a.get('position_z'))
        foe=(b.get('position_x'),b.get('position_z'))
        phase=a.get('animation_elapsed_seconds')
        valid=(a.get('valid') and b.get('valid') and a.get('animation_clock_observed')
               and isinstance(phase,(float,int)) and math.isfinite(phase)
               and r['input'].get('enabled') and not r.get('external_gap')
               and all(isinstance(v,(int,float)) and math.isfinite(v) for v in xy+foe))
        yield Frame(r['read_ended'],r['sequence'],a.get('animation_internal_id'),
                    a.get('animation_elapsed_seconds'),xy,foe,frozenset(r['input']['held']),bool(valid))


def movements(trace):
    segments=[]
    start=None
    for i in range(len(trace)+1):
        f=trace[i] if i<len(trace) else None
        kind='roll' if f and f.body in ROLL else 'run' if f and f.body in RUN else None
        if start is not None:
            prev=trace[i-1]
            if (not kind or not f.valid or f.body!=prev.body or f.seq!=prev.seq+1 or
                    f.t-prev.t>.1 or f.phase+.01<prev.phase):
                segments.append((start,i-1))
                start=None
        if start is None and kind and f.valid:
            start=i
    return segments


def audit(folder):
    stalls=[]
    actions=[]
    decisions=[]
    versions=set()
    for e in rows(folder/'opponent_private.jsonl',('"breakaway_decision"','"retreat_travel_obstructed"','"frozen_model_decision"')):
        if e.get('event')=='breakaway_decision' and e.get('version') in VERSIONS:
            versions.add(e['version'])
            actions.append((e['observed_at'],e['round_id'],e['reason'],e['action'][0],e['obstructed_escape']))
        elif e.get('event')=='retreat_travel_obstructed':
            stalls.append(e)
        elif (e.get('event')=='frozen_model_decision' and actions
              and e.get('opponent_style')=='mirror_breakaway_v1' and 0<=e['sampled_at']-actions[-1][0]<=.075):
            decisions.append((actions[-1][0],actions[-1][1],actions[-1][2],e['observation_sequence'],
                              e['sampled_action'],[i for i,v in enumerate(e['actual_mask']) if v]))
    if len(versions)>1:raise ValueError('mixed wall rule versions in one run')
    trace=list(frames(folder/'samples.jsonl')) if stalls else []
    times=[f.t for f in trace]
    segments=movements(trace)
    counts=Counter()
    cases=[]
    timelines=[]
    byseq={f.seq:f for f in trace}
    for stall in stalls:
        t=stall['at']
        g=stall['round_id']
        i=bisect_left(times,t)
        if i==len(times) or not trace[i].valid or abs(times[i]-t)>.015:
            counts['missing_exact_sample']+=1
            continue
        source=trace[i]
        commands=[(u,d) for u,rd,why,d,esc in actions if rd==g and t<=u<t+3 and esc
                  and why=='threat_back_roll' and d!=stall['direction']]
        if not commands:
            counts['no_changed_roll_request']+=1
            continue
        achieved=None;best='no_confirmed_changed_roll'
        for u,di in commands:
            keys={6:{'s','a'},7:{'s','d'},2:{'a'},4:{'d'}}.get(di)
            if not keys:continue
            for lo,hi in segments:
                a,b=trace[lo],trace[hi]
                if not (u<=a.t<=u+.45 and a.body in ROLL and math.dist(a.xy,b.xy)>.65):
                    continue
                if not any(keys<=f.held for f in trace[max(0,lo-3):min(lo+4,hi+1)]):
                    continue
                ex,ez=a.xy[0]-a.foe[0],a.xy[1]-a.foe[1];sep=math.hypot(ex,ez)
                if sep<.01:continue
                dx,dz=b.xy[0]-a.xy[0],b.xy[1]-a.xy[1]
                radial=(dx*ex+dz*ez)/sep;lateral=abs(dx*ez-dz*ex)/sep
                if lateral<.45 or radial<.15:
                    best='changed_roll_displacement_not_diagonal_back'
                    continue
                best='no_subsequent_actual_sprint'
                for j,k in segments:
                    c,h=trace[j],trace[k]
                    if not (c.body in RUN and b.t<c.t<=b.t+1.8 and math.dist(c.xy,h.xy)>.65):
                        continue
                    if not any(rd==g and reason=='begin_retreat_sprint' and b.t-.40<=at<=c.t+.05
                               for at,rd,reason,_,_ in actions):
                        continue
                    if not any('space' in f.held for f in trace[j:k+1]):continue
                    if not all(f.valid and (n==i or (f.seq==trace[n-1].seq+1 and f.t-trace[n-1].t<=.1))
                               for n in range(i,k+1) for f in (trace[n],)):continue
                    net=math.dist(h.xy,source.xy)
                    if net<=1.2:continue
                    achieved=dict(round_id=g,stall=t,stall_seq=source.seq,start_xz=source.xy,blocked_direction=stall['direction'],
                                  requested_direction=di,roll_request=u,roll_start=a.t,roll_body=a.body,
                                  roll_end=b.t,roll_backward_m=radial,roll_lateral_m=lateral,
                                  run_start=c.t,run_body=c.body,run_end=h.t,run_m=math.dist(c.xy,h.xy),
                                  run_start_xz=c.xy,actual_run_held=[sorted(f.held) for f in (c,h)],
                                  end_xz=h.xy,net_m=net)
                    break
                if achieved:break
            if achieved:break
        if achieved:cases.append(achieved)
        else:
            counts[best]+=1
            if best=='no_subsequent_actual_sprint' and len(timelines)<3:
                detail=[]
                for at,rd,why,seq,action,mask in decisions:
                    if rd!=g or not t-.2<=at<=t+4.2 or seq not in byseq:continue
                    f=byseq[seq]
                    detail.append(dict(at=round(at,4),seq=seq,dt=round(at-t,3),reason=why,action=action,
                                       mask=mask,body=f.body,held=sorted(f.held),xz=f.xy))
                timelines.append(dict(stall=t,round_id=g,trace=detail))
    first=next(rows(folder/'samples.jsonl'),None)
    pair=[s.get('name') for s in first['slots'][:2]] if first else []
    return dict(stalls=len(stalls),decisions=len(actions),samples=len(trace),unconfirmed=dict(counts),matched=cases,
                peer_pair_names=pair,versions=sorted(versions),
                failed_sprint_timelines=timelines,first_stalls=[dict(round_id=s['round_id'],at=s['at'],direction=s['direction'],body=s['body'],
                                   moved=s['displacement']) for s in stalls[:12]],
                definition='Peer-observed obstructed travel, changed diagonal displacement in roll, followed by actual sprint. Verify physical wall visually.')


def active_recording_segment(source,reference,first,last,temp):
    """Read flushed MPEG-4 VOPs through the requested index, starting at an I-frame.

    OpenCV writes its MP4 index only on close. Use codec initialization from an
    earlier completed recording of this same camera. No live file is opened for write.
    """
    import cv2
    import mmap
    cap=cv2.VideoCapture(str(reference))
    try:
        idx=int(cap.get(cv2.CAP_PROP_CODEC_EXTRADATA_INDEX))
        ok,header=cap.retrieve(flag=idx) if idx>0 else (False,None)
        if not ok:raise ValueError('missing camera codec initialization')
        fps=cap.get(cv2.CAP_PROP_FPS)
    finally:cap.release()
    with source.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as mm:
        pos=mm.find(b'mdat')+4
        if pos<4:raise ValueError('camera mdat absent')
        previous=None;key=None
        for i in range(last+2):
            loc=mm.find(b'\x00\x00\x01\xb6',pos)
            if loc<0 or loc+4>=len(mm):raise ValueError('requested camera segment not flushed')
            if i<=first and mm[loc+4]>>6==0:previous,key=loc,i
            pos=loc+4
        if previous is None:raise ValueError('missing camera key frame')
        temp.write_bytes(header.tobytes()+mm[previous:loc])
    cap=cv2.VideoCapture(str(temp))
    for _ in range(first-key):
        if not cap.grab():raise ValueError('invalid camera segment')
    return cap,fps


def against_calibrated_boundary(report,survey):
    if survey.get('status')!='calibrated':raise ValueError('wall survey incomplete')
    if survey.get('coordinate_role')!='partner':raise ValueError('peer-native wall coordinates required')
    if report.get('peer_pair_names')!=list(reversed(survey['identities']['names'])):
        raise ValueError('wall survey and peer audit do not identify the same pair')
    edge=survey['boundary']
    ox,oz=edge['origin'];nx,nz=edge['outward_normal']
    ux,uz=edge.get('unit_tangent',(-nz,nx))
    selected=[]
    for case in report['matched']:
        x,z=case['start_xz'];ex,ez=case['end_xz']
        along=(x-ox)*ux+(z-oz)*uz
        contact_offset=(x-ox)*nx+(z-oz)*nz
        inward_gain=(x-ex)*nx+(z-ez)*nz
        begin_run=case.get('run_start_xz')
        run_inward=None if begin_run is None else (begin_run[0]-ex)*nx+(begin_run[1]-ez)*nz
        if edge.get('kind')=='repeat_contact':
            # A repeated point gives a contact patch. The arrival vector is
            # measured but need not be perpendicular to the wall at a corner.
            run_away=None if begin_run is None else math.dist((ex,ez),(ox,oz))-math.dist(begin_run,(ox,oz))
            verified=math.hypot(x-ox,z-oz)<=edge['contact_radius_m'] and math.hypot(ex-ox,ez-oz)>1.5 and run_away is not None and run_away>.35
        else:
            run_away=None
            verified=(-.35<=along<=edge['span_m']+.35 and abs(contact_offset)<=.55 and inward_gain>.65
                      and run_inward is not None and run_inward>=-.18)
        if verified:
            selected.append(dict(case,wall_offset_m=contact_offset,along_m=along,inward_gain_m=inward_gain,
                                 run_inward_m=run_inward,run_gain_from_patch_m=run_away,calibration_run_id=survey['run_id']))
    return selected


def peer_point_survey(survey,folder):
    from scripts.desk.calibrate_wall import point_fit
    if survey['boundary'].get('kind')!='repeat_contact':raise ValueError('expected repeated same-point survey')
    trace=list(frames(folder/'samples.jsonl'))
    events=list(rows(folder/'events.jsonl'))
    legs=[];proofs=[]
    for rd,g in enumerate(survey['legs'],1):
        if not g['name'].startswith('contact'):continue
        subset=[e for e in events if e['run_id']==survey['run_id'] and e.get('round_id')==rd]
        start=next(e['first_observation_sequence'] for e in subset if e['event']=='combat_started')
        end=next(e['monotonic'] for e in subset if e['event']=='command_accepted' and e['mode']=='idle')
        a=next(f for f in trace if f.seq>=start and f.valid)
        hold=[f for f in trace if end-.48<=f.t<=end and f.valid and 's' in f.held]
        if (len(hold)<5 or hold[-1].t-hold[0].t<.3 or math.dist(a.xy,hold[-1].xy)<1.
                or any(y.seq!=x.seq+1 or y.t-x.t>.095 for x,y in zip(hold,hold[1:]))
                or max(math.dist(f.xy,hold[-1].xy) for f in hold)>.20
                or min(math.dist(f.xy,f.foe) for f in hold)<2.):
            raise ValueError('peer samples do not independently support sustained contact')
        legs.append(dict(source=dict(peer=a.xy),contact=dict(peer=hold[-1].xy)))
        proofs.append(dict(peer_round=rd,first_sequence=a.seq,steady_sequences=[hold[0].seq,hold[-1].seq],
                          contact=hold[-1].xy,host_observed_contact=g['contact']['peer']))
    if len(legs)!=3:raise ValueError('three independent contacts required')
    return dict(run_id=survey['run_id'],status='calibrated',coordinate_role='partner',
                identities=survey['identities'],boundary=point_fit(legs),evidence=proofs)


def clips(report,folder,output,reference=None):
    import cv2
    import numpy as np
    cv2.setNumThreads(1)
    samples=[(g['stall']-1.,g['run_end']+.6) for g in report['matched'][:3]]
    if not samples:
        samples=[(g['at']-1.,g['at']+3.) for g in report['first_stalls'][:2]]
    if not samples:return []
    idx=list(rows(folder/'video_index.jsonl'))
    at=[v['capture_arrived_at'] for v in idx]
    import tempfile
    temp=tempfile.TemporaryDirectory()
    cap=None
    evidence=[]
    try:
        for n,(lo,hi) in enumerate(samples):
            i,j=bisect_left(at,lo),bisect_left(at,hi)
            if j>=len(at) or j<=i or at[i]-lo>.2 or at[j]-hi>.2:continue
            first,last=idx[i]['video_frame'],idx[j]['video_frame']
            path=output.parent/f'wall{n+1}.mp4'
            if cap is not None:cap.release()
            if reference:
                cap,fps=active_recording_segment(folder/'review.mp4',reference,first,last,Path(temp.name)/'clip.m4v')
            else:
                cap=cv2.VideoCapture(str(folder/'review.mp4'))
                fps=cap.get(cv2.CAP_PROP_FPS)
                cap.set(cv2.CAP_PROP_POS_FRAMES,first)
            dest=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),fps,(640,360))
            if not dest.isOpened():raise RuntimeError('video clip writer unavailable')
            thumbs=[]
            try:
                for k in range(first,last+1):
                    ok,fr=cap.read()
                    if not ok:raise ValueError('truncated source video')
                    dest.write(cv2.resize(fr,(640,360)))
                    if k in {first+(last-first)*m//5 for m in range(6)}:
                        thumbs.append(cv2.resize(fr,(384,216)))
            finally:dest.release()
            if len(thumbs)==6:
                cv2.imwrite(str(path.with_suffix('.jpg')),np.vstack((np.hstack(thumbs[:3]),np.hstack(thumbs[3:]))))
            evidence.append(dict(file=path.name,first=first,last=last,at_start=at[i],at_end=at[j]))
    finally:
        if cap is not None:cap.release()
        temp.cleanup()
    return evidence


def anchor_choices(folder):
    counts=Counter()
    games={}
    timings={};distances={};opportunities=Counter();poses=Counter()
    events=('anchor_counter_choice','frozen_model_decision','roll_timing_decision','actuator_decision')
    for r in rows(folder/'opponent_private.jsonl',events):
        if r.get('event')=='frozen_model_decision':
            counts[r['opponent_style']]+=1
        elif r.get('event')=='roll_timing_decision':
            p=r['proof'];enemy=p.get('enemy_clock') or {};own=p.get('self_clock') or {}
            if enemy.get('animation_id') in (27032000,27032010) and isinstance(enemy.get('phase_s'),(float,int)):
                timings[r['action_id']]=(own.get('animation_id'),enemy['animation_id'],enemy['phase_s'],
                                         r['actual_mask'][14],r['sampled_action'])
        elif r.get('event')=='actuator_decision':
            distances[r['action_id']]=(r.get('far_forward_direction_gate') or {}).get('distance_m')
        elif r.get('event')=='anchor_counter_choice':
            if r.get('version')!='mirror-anchor-counter-v5' or not r.get('opponent_private'):
                raise ValueError('无法核实陪练决策来源')
            cases=games.setdefault(r['round_id'],Counter())
            cases[r['reason']]+=1
    for key,(own,enemy,phase,admitted,action) in timings.items():
        distance=distances.get(key)
        if distance is None or not 2.2<=distance<=4.5 or not .575<=phase<=.85:continue
        label='宽距离收招'
        opportunities[label]+=1
        if not admitted:continue
        opportunities['能轻击']+=1
        poses[str(own)]+=1
        if action[2]==2:opportunities['原策略已选轻击']+=1
        if action[2]!=0 or action[1]!=0:continue
        opportunities['未提交跑或战术']+=1
        if enemy==27032000 and distance<=3.45 and phase<=.667:
            opportunities['原距离与相位']+=1
            if own in (10000000,10020110,27111):opportunities['原姿态也满足']+=1
    return dict(run=folder.parent.name,decisions=counts,changes_by_round=games,
                recovery_decisions=opportunities,own_body_with_light_available=poses)


if __name__=='__main__':
    import sys
    if sys.platform=='win32':
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--clips',action='store_true')
    p.add_argument('--sealed-camera-reference',type=Path)
    p.add_argument('--existing-report',type=Path)
    p.add_argument('--anchor-counters',action='store_true')
    p.add_argument('--calibration',type=Path)
    a=p.parse_args()
    if a.anchor_counters:
        a.output.write_text(json.dumps(anchor_choices(a.folder),ensure_ascii=False),encoding='utf8')
        raise SystemExit(0)
    a.output.parent.mkdir(exist_ok=True,parents=True)
    report=json.loads(a.existing_report.read_bytes()) if a.existing_report else audit(a.folder)
    if a.calibration:
        report['kinematic_only']=report['matched']
        report['matched']=against_calibrated_boundary(report,json.loads(a.calibration.read_bytes()))
    if a.clips:report['clips']=clips(report,a.folder,a.output,a.sealed_camera_reference)
    a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
