"""Wait locally for a new supervisor report, explicit stop, accepted exam, or desk fault."""
import argparse
import json
import sys
import time
from pathlib import Path
import psutil

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from pvpbot2 import desk_session as session,desk_supervisor as supervisor,training_desk as desk


def notify_trial():
    """Show one local notice after the desk settles a verified human-trial candidate."""
    from ctypes import windll
    from hashlib import sha256
    import winsound
    from pvpbot2.input_runtime import WindowsControlMutex
    lock=WindowsControlMutex('Global\\PVPBOT2_HUMAN_TRIAL_NOTICE_V1')
    lock.acquire()
    try:
        while True:
            state=desk.read(session.CURRENT)
            if state.get('phase')=='已停止' and 'DeepSeek 监查暂停' not in str(state.get('error')):return
            if state.get('phase')=='等待真人试打' and state.get('human_trial'):
                candidate=desk.read(session.HUMAN_TRIAL)
                version=candidate['version']
                exams=candidate['exams']
                digest=sha256((Path(candidate['checkpoint'])/'manifest.json').read_bytes()).hexdigest()
                if (version!=state['human_trial'] or digest!=candidate['checkpoint_sha256']
                        or len(exams)!=2 or len({e['opponent_sha'] for e in exams})!=2
                        or any(e['games']!=6 or e['version']!=version for e in exams)
                        or not candidate.get('tactics') or not desk.read(Path(candidate['review'])).get('nominated')):
                    raise RuntimeError('真人试打候选与独立复测记录不符')
                receipt=supervisor.HOME/'trial_notices'/(digest+'.json')
                if receipt.exists():return
                message=f"火焰枪小刺 v{version} 已冻结。\n复现打法为「{'、'.join(candidate['tactics'])}」。\n两名不同对手各六局的独立记录已保存，可以开始真人验收。"
                if candidate.get('nomination_method')=='manual_video_and_cross_opponent_review':
                    review=desk.read(Path(candidate['review']))
                    mobile,pressure=review['matched_mobile'],review['pressure']
                    message=(f"火焰枪小刺 v{version} 经录像复核，已冻结供真人试打。\n"
                             f"移动型对手 {mobile['wins']}/{mobile['games']} 胜，贴身施压 {pressure['wins']}/{pressure['games']} 胜。\n"
                             "高压对手的自动核验未通过。双机已停，等待你就位。")
                winsound.PlaySound('SystemNotification',winsound.SND_ALIAS | winsound.SND_ASYNC)
                if not windll.user32.MessageBoxW(None,message,'PVPBOT · 真人试打',0x10040):
                    raise OSError('Windows 未能显示真人试打提醒')
                desk.save(receipt,dict(version=version,checkpoint_sha256=digest,acknowledged=time.time()))
                return
            time.sleep(5)
    finally:
        lock.close()


def spacing_intervention(notice):
    details=notice.get('details') or {}
    return bool(details.get('互刺监视缺失') or (details.get('贴脸互刺监视') or {}).get('change_peer'))


def wait(after,initial,intervention_only=False):
    partial_reads=0
    while True:
        state=desk.read(session.CURRENT)
        if state.get('human_trial') or state.get('phase') in ('已停止','训练异常','等待房主补货'):
            return {k:state.get(k) for k in ('session','phase','error','human_trial','chain','model')}
        alert=supervisor.HOME/'attention.json'
        if alert.exists():
            notice=desk.read(alert)
            if notice['time_ns']>after:
                after=notice['time_ns']
                if not intervention_only or spacing_intervention(notice) or any(word in notice['kind'] for word in
                        ('候选','暂停','训练异常','未完成','连续三','停止')):return notice
        if not state.get('ended') and not psutil.pid_exists(state['pid']):
            return dict(kind='协调器已退出',session=state['session'],chain=state.get('chain'))
        if initial and state.get('round')==1 and state.get('initial')==str(initial) and state.get('live_run'):
            run=Path(state['live_run']);exam=run/'evaluations/before_training.json'
            if exam.is_file():
                from scripts.desk import tactical_review as tactics
                from pvpbot2.desk_metrics import panels
                cfg=desk.read(run/'configuration.json');data=desk.read(exam)
                row=next(panels(data,cfg,'main'))
                row.update(exam=str(exam),opponent_version=desk.read(desk.ROOT/cfg['frozen_model_opponent']['manifest_path'])['source']['policy_version'])
                key=supervisor.HOME/'initial'/state['session']
                if not (key/'received.json').exists():
                    try:report=tactics.review(row)
                    except json.JSONDecodeError:
                        partial_reads+=1
                        if partial_reads>3:raise
                        time.sleep(2)
                        continue
                    desk.save(key/'review.json',report)
                    supervisor.review(row,report,[],comparison=False,reason='调整后首次六场实测')
                    desk.save(key/'received.json',dict(exam=str(exam)))
                initial=None
        time.sleep(5)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--after',type=int,default=0)
    parser.add_argument('--initial',type=Path)
    parser.add_argument('--intervention-only',action='store_true')
    parser.add_argument('--notify-human-trial',action='store_true',help='仅在双考卷通过后在房主桌面响铃并提示')
    args=parser.parse_args()
    if args.notify_human_trial:notify_trial()
    else:print(json.dumps(wait(args.after,args.initial.resolve() if args.initial else None,args.intervention_only),ensure_ascii=False),flush=True)
