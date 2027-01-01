"""Plan by default. --run conducts the two frozen exams after a released dual-PC run."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from pvpbot2 import training_desk as desk
from pvpbot2 import desk_mirror,desk_session
from pvpbot2.input_runtime import WindowsControlMutex
from scripts.desk import tactical_review as tactical

DEFAULT=desk.STATE/'mirror_selfplay/human_challengers/from_v1397/checkpoint'
PENDING=desk.STATE/'mirror_selfplay/human_challengers/pending_comparison.json'


def exam_plan(candidate,opponent,seed):
    candidate=candidate.resolve(strict=True)
    meta=desk.read(candidate/'manifest.json')['manifest']
    movement=meta.get('movement_demonstrations')
    if movement is not None:
        evidence=dict(movement,source_manifest_sha256=movement['hash'])
        admitted=(movement.get('improved_every_game_and_group') is True
                  and movement.get('native_Adam_unchanged') is True
                  and movement.get('trained')=='first nine original direction rows only'
                  and set(movement.get('real_games_train',[])).isdisjoint(movement.get('whole_game_holdout',[])))
    else:
        evidence=desk.read(candidate/'BC_report.json')
        admitted=evidence.get('protected_critic_and_embedding_exact') and evidence.get('native_counters_unchanged')
    if meta.get('learning_role')!='main' or not admitted or evidence.get('new_PPO')!=0:
        raise ValueError('不是已核验的主线监督分支')
    source=Path(evidence['source']).resolve(strict=True)
    verify=desk.legacy().verify_checkpoint
    base,challenger=verify(source),verify(candidate)
    if (base['manifest_sha256']!=evidence['source_manifest_sha256'] or
            challenger['policy_version']!=base['policy_version']+1
            or any(challenger[k]!=base[k] for k in ('num_timesteps','n_updates'))):
        raise ValueError('源模型与监督分支身份不符')
    course=desk.read(desk_mirror.COURSE)
    spec=Path(course[opponent+'_bundle']).resolve(strict=True)
    if desk.read(spec)['manifest_sha256']!=course[opponent+'_sha']:
        raise ValueError('固定对手的绑定已变化')
    identity=dict(source=str(source),base_sha=base['manifest_sha256'],candidate=str(candidate),
        candidate_sha=challenger['manifest_sha256'],opponent=opponent,opponent_sha=course[opponent+'_sha'],
        other_opponent_sha=course[('anchor' if opponent=='clone' else 'clone')+'_sha'],seed=seed,games=6)
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:20]
    return identity,course,spec,desk.STATE/'mirror_selfplay/human_challengers/comparisons'/key


def settled_baseline(file,plan,bundle):
    from scripts.train_live import source_manifest
    run=file.parent.parent
    source=Path(plan['source'])
    record=tactical.verified_exam(source,bundle,plan['seed'],file)
    cfg=desk.read(run/'configuration.json')
    if (cfg['code_sha256']!=source_manifest(ROOT) or cfg['arguments'].get('defense_start_distance')!=3.5
            or cfg['full_tactics_configuration']['sha256']!=hashlib.sha256(
                desk_session.learner_configuration(source,desk_session.opponent_assets(desk.MIRROR)).read_bytes()).hexdigest()):
        raise ValueError('已有前测使用其他代码、配置或开局条件')
    for path in ('transitions.jsonl','learner/samples.jsonl','events.jsonl','learner/video_index.jsonl','learner/review.mp4'):
        if not (run/path).is_file():raise ValueError('已有前测的实战证据不全')
    return record


def conduct(plan,course,bundle,dest,previous,previous_exam):
    from scripts.desk.branch_segments import series
    ctl=desk.legacy()
    co=desk.Coordinator(print)
    previous=previous.resolve(strict=True)
    if previous.parent!=ROOT/'runs/live':raise ValueError('前一双机实战目录不符')
    co.guard();ctl.assert_no_local_controller();ctl.assert_local_release(previous);ctl.authenticated_peer(previous)
    if (dest/'completed.json').exists():return desk.read(dest/'completed.json')
    start=dict(plan,baseline_exam=str(previous_exam.resolve()) if previous_exam else None)
    plan_file=dest/'plan.json'
    if plan_file.exists() and desk.read(plan_file)!=start:raise ValueError('已开考的配对不能更改条件')
    desk.save(plan_file,start)
    if previous_exam:
        base=settled_baseline(previous_exam.resolve(strict=True),plan,bundle)
        old_run=Path(base['exam']).parent.parent
        ctl.assert_local_release(old_run);ctl.authenticated_peer(old_run)
    else:
        old_run=ROOT/'runs/live'/('mirror_branch_'+dest.name+'_base')
        base=series(Path(plan['source']),bundle,plan['seed'],old_run,previous,dest/'base')
        previous=Path(base.get('last_run') or old_run)
    candidate_run=ROOT/'runs/live'/('mirror_branch_'+dest.name+'_candidate')
    current=series(Path(plan['candidate']),bundle,plan['seed'],candidate_run,previous,dest/'candidate')
    if base['checkpoint_sha256']!=plan['base_sha'] or current['checkpoint_sha256']!=plan['candidate_sha']:
        raise ValueError('已考模型的清单不同于配对计划')
    base_report=tactical.review(base)
    current_report=tactical.review(current)
    if base_report['protocol']!=current_report['protocol']:
        raise ValueError('两份实际考卷条件不同，禁止提名')
    tactical.videos(base_report,dest/'baseline_video')
    desk.save(dest/'baseline_review.json',base_report)
    nominee=tactical.assess(current,course,True,base_report,current_report,dest/'candidate_video',
                            dest/'candidate_review',previous_run=Path(current.get('last_run') or candidate_run))
    if nominee:
        nominee.update(branch='independent_main_human_BC',pair=str(plan_file),
                       source_checkpoint=plan['source'],source_sha256=plan['base_sha'])
        desk.save(dest/'human_trial.json',nominee)
    result=dict(baseline=base,candidate=current,matched_protocol=current_report['protocol'],
                review=str(dest/'candidate_review/review.json'),
                human_trial=str(dest/'human_trial.json') if nominee else None)
    desk.save(dest/'completed.json',result)
    return result


def queued_comparison(result):
    """Called by the owning desk at a closed round, before raw evidence retention."""
    if (not PENDING.is_file() or not result.get('chain')
            or any((desk.ROOT/'runs'/name).exists() for name in ('PAUSE','STOP'))):return None
    queue=desk.read(PENDING)
    if queue.get('completed') or result.get('opponent_sha')!=queue['opponent_sha']:return None
    plan,course,bundle,dest=exam_plan(Path(queue['candidate']),queue['opponent'],queue['seed'])
    if plan!=queue['plan']:raise ValueError('待复测模型与封存记录不一致')
    completion=desk.read(Path(result['chain'])/'completion.json')
    base=desk_session.before_exam(completion)
    if not base or base['version']!=desk.legacy().verify_checkpoint(Path(plan['source']))['policy_version']:return None
    baseline=Path(base['exam'])
    try:settled_baseline(baseline,plan,bundle)
    except ValueError:
        baseline=None
    outcome=conduct(plan,course,bundle,dest,Path(completion['current_run']),baseline)
    desk.save(PENDING,dict(queue,completed=str(dest/'completed.json')))
    if outcome['human_trial']:return desk.read(Path(outcome['human_trial']))
    return None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate',type=Path,default=DEFAULT)
    parser.add_argument('--opponent',choices=('anchor','clone'),default='anchor')
    parser.add_argument('--seed',type=int,default=744194)
    parser.add_argument('--baseline-exam',type=Path,help='复用已结算、可复核且精确匹配的前测')
    parser.add_argument('--previous-run',type=Path,help='最近一次双方均已释放的实际运行')
    parser.add_argument('--run',action='store_true',help='双机就绪后开始对局，默认仅离线核验计划')
    args=parser.parse_args()
    if not 0<=args.seed<2**30:parser.error('冻结种子超出支持范围')
    plan,course,bundle,dest=exam_plan(args.candidate,args.opponent,args.seed)
    if not args.run:
        if args.baseline_exam:settled_baseline(args.baseline_exam.resolve(strict=True),plan,bundle)
        print(json.dumps(dict(plan=plan,output=str(dest),game_control=False),ensure_ascii=False))
        return
    if not args.previous_run:parser.error('--run 需要 --previous-run 核验实际交接')
    lock=WindowsControlMutex('Global\\PVPBOT2_DESK_SESSION_V1')
    lock.acquire()
    try:print(json.dumps(conduct(plan,course,bundle,dest,args.previous_run,args.baseline_exam),ensure_ascii=False))
    finally:lock.close()


if __name__=='__main__':main()
