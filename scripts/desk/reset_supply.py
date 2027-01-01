"""Verify the peer's pouch between frozen exams with both input leases released."""
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from pvpbot2 import desk_session as session,desk_supervisor,training_desk as desk
from .room import Room


def digits(path):
    with Image.open(path) as image:
        return np.asarray(image.convert('L').crop((1532,278,1559,294)))


def match_count(frame,reference):
    a=digits(frame)
    results={}
    for number,paths in reference.items():
        samples=[digits(p) for p in (paths if isinstance(paths,list) else [paths])]
        results[number]=max(min(float(cv2.matchTemplate(a[:,s],b[:,s],cv2.TM_CCOEFF_NORMED)[0,0])
                            for s in (slice(1,14),slice(14,25))) for b in samples)
    ranked=sorted(results,key=results.get,reverse=True)
    return (int(ranked[0]) if results[ranked[0]]>.94 and results[ranked[0]]-results[ranked[1]]>.065 else None),results


def after_exam(result,notify,*,settling_closed=False):
    calibration=desk.LOCAL/'peer_crab_counts.json'
    if not result.get('chain'):return
    state=desk.read(session.CURRENT)
    if state.get('chain')!=result['chain'] or (state.get('ended') and not settling_closed):return
    dest=Path(result['chain'])/'peer_crab_after_exam.json'
    if dest.exists():
        prior=desk.read(dest)
        if not prior.get('restock_error'):return prior.get('configuration_confirmed')
    completion=desk.read(Path(result['chain'])/'completion.json')
    previous=Path(completion['current_run'])
    from pvpbot2.practice_pool import TABLE_HASH
    semantics=previous/'game_semantics.json'
    edition=desk.read(semantics).get('pool_edition') if semantics.is_file() else None
    practice=(edition or {}).get('table_sha256')==TABLE_HASH
    if not practice and not calibration.is_file():return
    ctl=desk.legacy();co=desk.Coordinator(lambda _:None);co.guard()
    ctl.assert_no_local_controller();ctl.assert_local_release(previous);ctl.authenticated_peer(previous)
    room=Room(co)
    if practice:
        actual=room.worker('peer','effects')
        if actual['table_sha256']!=TABLE_HASH:raise RuntimeError('陪练当前加载的参数表与刚结束的训练版考卷不符')
        samples=actual.get('samples') or []
        if (len(samples)!=3 or not all(s.get(str(effect))=={'valid':True,'present':True}
                for s in samples for effect in (46000000,46000200))):
            proof=dict(version=result['version'],configuration_confirmed=False,role='peer',
                       game_instance=actual.get('game_instance'),own=actual.get('own'),samples=samples)
            desk.save(dest,proof)
            if notify:
                event=dict(event='考后陪练效果掉线，保留录像并重新核验入房',模型=result['version'])
                try:advice=desk.desk_assistant.advise(desk.KEY,event,['report'])
                except Exception as exc:advice=dict(error=desk.desk_assistant.failure_reason(exc))
                desk_supervisor.post(event['event'],dict(**event,回执=str(dest)),advice,attention=True)
            return False
        room.verify_jar('peer',actual)
        frame,_,count=room.crab_detail('peer')
        scores={}
    else:
        room.menu('peer')
        pause=('b2e70b2',(42,344,99,400))
        if not room.match('peer',*pause):room.menu('peer','esc','wait0.4')
        room.require('peer',*pause,'陪练菜单')
        room.menu('peer','m1525,269')
        frame=room.frames['peer']
        room.menu('peer','esc','wait0.5')
        count,scores=match_count(frame,desk.read(calibration))
    stock=desk.STATE/'supervisor/supply/peer_stock.json'
    previous_stock=desk.read(stock) if stock.exists() else {}
    resets=0
    for run in {Path(a['run']) for a in completion.get('attempts',[])+completion.get('evaluation_attempts',[])}:
        with (run/'events.jsonl').open(encoding='utf8') as stream:
            resets+=sum('"paired_reset_complete"' in line for line in stream)
    estimate=count if count is not None else previous_stock.get('estimate')
    if count is None and not practice:estimate=max(0,(estimate or 0)-resets)
    proof=dict(version=result['version'],count=count,scores=scores,screen=str(frame),
               estimate=estimate,paired_resets=resets)
    if practice:
        last_count=previous_stock.get('count')
        if count is None or (last_count is not None and count<last_count):
            repeat=room.verify_jar('peer',actual,fresh=True)
            proof['recheck']=repeat['folder']
        desk.save(stock,proof)
        desk.save(dest,proof)
        return
    from .room import peer_crab_empty
    if estimate>=40 and not peer_crab_empty(frame):
        desk.save(stock,proof)
        desk.save(dest,proof)
        return
    try:
        folder=room.prepare(restock=True)
        session.ready(co,folder/'refill_ready')
        desk.save(stock,dict(estimate=98,restocked=str(folder),chain=result['chain']))
        desk.save(dest,dict(proof,restocked=str(folder)))
        return
    except InterruptedError:raise
    except (RuntimeError,OSError,ValueError) as exc:
        proof['restock_error']=str(exc)[:240]
        desk.save(dest,proof)
    with_hold='陪练自动从木箱补货未完成，暂停核对'
    try:
        with (desk.ROOT/'runs/PAUSE').open('x',encoding='utf8') as f:f.write('DS: verify crab stock '+result['chain'])
    except FileExistsError:pass
    event=dict(event=with_hold,模型=result['version'],已确认数量=count,说明=proof['restock_error'])
    advice=None
    if notify:
        try:advice=desk.desk_assistant.advise(desk.KEY,event,['report'])
        except Exception as exc:advice=dict(error=desk.desk_assistant.failure_reason(exc))
    desk_supervisor.post(with_hold,event,advice,attention=True)
