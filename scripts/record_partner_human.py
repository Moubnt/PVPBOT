"""Finite partner-human recording against an unchanged local checkpoint."""
from pathlib import Path
import argparse, json, os, subprocess, sys, time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts'), str(ROOT/'runs/analysis/full_tactics_001/spacing163')]


def main():
    import run_long265 as ctl
    from run_duel_selfplay import read, write, PLAN, LEDGER, sha
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name', required=True)
    p.add_argument('--episodes', type=int, default=6)
    p.add_argument('--seconds', type=int, default=90)
    p.add_argument('--validate-only', action='store_true')
    p.add_argument('--review-pick', type=Path, help='真人示范使用复盘推荐的冻结版本，保留训练进度')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--mirror-trial', action='store_true', help='使用训练台已提名的小刺内战冻结模型')
    mode.add_argument('--desk-demonstration', action='store_true', help='录制真人对冻结小刺的示范，指定复盘版本时最多十八局')
    a = p.parse_args()
    if a.review_pick and not a.desk_demonstration:
        p.error('--review-pick requires --desk-demonstration')
    limit = 18 if a.desk_demonstration and a.review_pick else 8
    if not a.name.replace('_','').isalnum() or not 1 <= a.episodes <= limit or not 30 <= a.seconds <= 180:
        p.error('finite recording name/limits required')
    plan, ledger = read(PLAN), read(LEDGER)
    state = read(ROOT/'runs/当前状态.json')
    desk_mode=a.mirror_trial or a.desk_demonstration
    if not desk_mode and (not state.get('human_capture_requested') or not state.get('automatic_training_hold')):
        raise RuntimeError('explicit human session ownership required')
    ctl.assert_no_local_controller()
    if reason := ctl.stop_reason(ROOT):
        raise RuntimeError('stop has priority: ' + reason)
    source = Path(ledger['main_checkpoint'])
    if desk_mode:
        from pvpbot2 import desk_session as session
        from pvpbot2.input_runtime import WindowsControlMutex
        desk_lock=WindowsControlMutex('Global\\PVPBOT2_DESK_SESSION_V1')
        desk_lock.acquire()
        handoff=read(session.CURRENT)
        if not handoff.get('ended'):raise RuntimeError('请先结束当前双机训练')
        if a.mirror_trial:
            trial=read(session.HUMAN_TRIAL)
            if handoff.get('human_trial')!=trial['version'] or handoff.get('phase')!='等待真人试打':
                raise RuntimeError('冻结候选与训练台交接记录不符')
            source=Path(trial['checkpoint'])
            if sha(source/'manifest.json')!=trial['checkpoint_sha256']:raise RuntimeError('试打模型摘要不符')
        else:
            # A named frozen pick may be one arm of a finite multi-model trial.
            if ((a.episodes!=6 and not a.review_pick)
                    or session.desk.selected_weapons()[1]!=session.desk.MIRROR
                    or state.get('automatic_training_hold')):
                raise RuntimeError('示范录制需要已交还控制的火焰枪小刺内战')
            source=Path(read(session.LATEST)['checkpoint'])
            if a.review_pick:
                selected=read(a.review_pick)['recommended']
                source=Path(selected['path']).resolve(strict=True)
                if (not source.is_relative_to((ROOT/'runs').resolve()) or sha(source/'manifest.json')!=selected['sha']
                        or read(source/'manifest.json')['manifest'].get('learning_role','main')!='main'):
                    raise RuntimeError('复盘推荐的我方模型与冻结凭据不一致')
        if state.get('automatic_training_hold') and not state.get('human_capture_requested'):
            raise RuntimeError('项目有其他暂停原因，先核对现有控制权')
    before = ctl.verify_checkpoint(source)
    if a.review_pick and (before['policy_version']!=selected['version'] or before['manifest_sha256']!=selected['sha']):
        raise RuntimeError('复盘版本或摘要不符')
    run, job = ROOT/'runs/live'/a.name, ROOT/'runs/jobs'/a.name
    if run.exists() or job.exists():
        raise RuntimeError('new output required; retained attempts cannot be overwritten')
    ctl.old.CONFIGURATION = (str(session.learner_configuration(source,session.opponent_assets(session.desk.MIRROR)))
                             if desk_mode else plan['configuration'])
    ctl.old.ROLL_TIMING_CONFIG = (session.learner_roll_configuration(source,plan['roll_timing_configuration'])
                                  if desk_mode else plan['roll_timing_configuration'])
    ctl.old.EVALUATION_EPISODES = a.episodes
    ctl.old.DEFENSE_SECONDS = a.seconds
    ctl.old.MAX_ROUND_SECONDS = a.seconds + 60
    ctl.old.OPPONENT_STYLE = 'human335_v1'
    args = ctl.old.build_batch_args(source, run, 1, skip_initial=False)
    if desk_mode:
        session.bind_frozen_movement(args, source)
    args[args.index('--mode')+1] = 'evaluate'
    for flag in ('--export-first-rollout-diagnostics', '--opponent-opening-flame-spear', '--post-opening-spacing', '--post-run-analysis'):
        if flag in args: args.remove(flag)
    args.extend(['--attack-whiff-cost-hp','80'])
    if a.validate_only: args.append('--validate-only')
    if not a.validate_only:
        ctl.acquire_supervisor_lock(ROOT, 'spacing328_duel_outer')
        last_run=(Path(read(Path(handoff['chain'])/'completion.json')['current_run'])
                  if desk_mode else Path(state['run']))
        if a.review_pick and selected.get('previous_arm'):
            prior = Path(selected['previous_arm']).resolve(strict=True)
            if prior.parent != (ROOT/'runs/live').resolve():
                raise RuntimeError('试打交接目录不符')
            from scripts.desk.tactical_review import confirmation_stop
            confirmation_stop(prior)
            last_run = prior
        if a.mirror_trial and handoff.get('final_review_run'):
            if trial.get('last_run')!=handoff['final_review_run']:
                raise RuntimeError('最后一次双机复测的交接记录不符')
            last_run=Path(handoff['final_review_run'])
        ctl.assert_local_release(last_run)
        ctl.authenticated_peer(last_run)
        if not a.desk_demonstration:ctl.old.update_state(integration_in_progress=True, integration_owner='human335_partner_capture',
            status='335_human_recording_starting', live_training_running=False,
            live_evaluation_running=True, coordinator_running=True, active_run=str(run),
            human_capture_run=str(run), human_capture_supervisor_pid=os.getpid(),
            automatic_training_hold=True,human_capture_requested=True)
    evidence = ROOT/'runs/analysis/full_tactics_001/spacing163/audit335'/a.name
    evidence.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy(); env['PVPBOT2_TRAINER_PRIORITY'] = plan['trainer_process_priority']
    write(evidence/'plan.json', dict(source=str(source), checkpoint=before, arguments=args,
        human_side='partner', local_model_frozen=True, episodes=a.episodes, seconds=a.seconds,
        training=False, ready_authorization='user ready; start once tools prepared'))
    with (evidence/'launcher.log').open('w', encoding='utf-8') as log:
        child = subprocess.Popen([sys.executable,*args], cwd=ROOT, env=env, stdout=log,
            stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
        write(evidence/'process.json', dict(pid=child.pid, supervisor_pid=os.getpid(), started_at=time.time()))
        result = child.wait()
    after = ctl.verify_checkpoint(source)
    if before != after: raise RuntimeError('frozen source changed during recording')
    write(evidence/'result.json', dict(returncode=result, frozen_checkpoint_unchanged=True,
        PPO_updates=0, run=str(run), job=str(job), finished_at=time.time()))
    if not a.validate_only and not a.desk_demonstration:
        ctl.old.update_state(integration_in_progress=True, integration_owner='human335_capture_review',
            status='335_human_capture_needs_review', live_evaluation_running=False,
            coordinator_running=False, active_run=None, human_capture_supervisor_pid=None,
            automatic_training_hold=True)
    return result


if __name__ == '__main__':
    raise SystemExit(main())
