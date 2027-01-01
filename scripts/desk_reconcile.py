"""Carry only an already settled, incomplete native phase into a fresh game."""
from pathlib import Path
import argparse
import math
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'runs/analysis/full_tactics_001/spacing163')]
from pvpbot2.training_desk import STATE, read, save
import run_long265 as ctl
from run_duel_selfplay import LEDGER, PLAN, phase_command, learner_role, sha

def reconcile(cycle):
    ctl.acquire_supervisor_lock(ROOT,'spacing328_duel_outer')
    ctl.assert_no_local_controller()
    if ctl.stop_reason(ROOT):raise RuntimeError('停止标记优先')
    ledger,plan=read(LEDGER),read(PLAN)
    phase=ledger.get('current_phase')
    if ledger['cycle']!=cycle or ledger['status']!='needs_review' or phase not in ('main_anchor','main_clone','clone'):
        raise ValueError('未找到本次任务已结算的中断阶段')
    if ledger.get('next_phase')!=phase or ledger.get('child_still_alive_requires_paired_stop'):
        raise ValueError('阶段或控制权尚未交接')
    chain=Path(ledger['current_chain'])
    if chain.parent!=ROOT/'runs/jobs'/f'spacing328_c{cycle:03d}_{phase}_chain':raise ValueError('异常任务身份')
    result=read(chain.with_name('completion.json'))
    if result['status'] in ('paused','completed_all_segments') or result.get('pending_evaluation'):
        raise ValueError('该结算需要单独复核')
    matched=[r for r in ledger['history'] if r['chain']==str(chain)]
    role=learner_role(phase)
    done=result['completed_batches']; target=result['fixed']['target_batches']
    if (len(matched)!=1 or matched[0]['phase']!=phase or matched[0]['role']!=role
        or matched[0]['completed_batches']!=done or type(done)!=int or type(target)!=int
        or not 0<=done<target or target!=ledger.get('remaining_updates',{}).get(phase,plan['updates'][phase])):
        raise ValueError('更新数量未完整入账')
    cp=Path(result['latest_recoverable_candidate'])
    if cp!=Path(ledger[role+'_checkpoint']) or cp!=Path(matched[0]['checkpoint']):raise ValueError('恢复点不一致')
    verified=ctl.verify_checkpoint(cp)
    if verified['policy_version']!=matched[0]['policy_version']:raise ValueError('版本不一致')
    run=Path(result['current_run']).resolve(strict=True)
    if not run.is_relative_to(ROOT/'runs/live'):raise ValueError('训练记录路径异常')
    ctl.assert_local_release(run)
    ctl.authenticated_peer(run)
    bundle=result['fixed']['frozen_opponent_bundle']
    if sha(Path(bundle))!=result['fixed']['frozen_opponent_bundle_sha256']:raise ValueError('陪练已改变')
    if phase=='main_clone' and bundle!=ledger['clone_bundle']:raise ValueError('克隆部署版已改变')
    if phase=='clone' and bundle!=ledger['main_target_bundle']:raise ValueError('主线快照已改变')
    before=dict(ledger)
    next_ledger={**ledger,'remaining_updates':{**ledger.get('remaining_updates',{}),phase:target-done},
                 'status':'prepared','child_pid':None,'pid':None}
    if phase=='main_anchor':
        next_ledger['main_anchor_resume_opponent']={'bundle':bundle,'sha256':sha(Path(bundle))}
    _,_,argv=phase_command(plan,next_ledger,phase,cycle+1,plan.get('admission_seconds',5400))
    if (argv[argv.index('--frozen-opponent-bundle')+1]!=bundle or
        int(argv[argv.index('--opponent-update-counts')+1])!=target-done):raise ValueError('接续预检失败')
    if ctl.stop_reason(ROOT):raise RuntimeError('用户已停止')
    save(STATE/'recovery'/f'{cycle}_{time.time_ns()}.json',{'before':before,'checkpoint':verified,'remaining':target-done})
    save(LEDGER,next_ledger)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('cycle',type=int)
    reconcile(p.parse_args().cycle)
