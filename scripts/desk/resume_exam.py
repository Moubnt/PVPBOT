"""Settle a desk update whose only outstanding work is its frozen exam."""
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from pvpbot2 import desk_session as s
from pvpbot2.input_runtime import WindowsControlMutex


def bound_source(latest,state,fixed,verify,_seen=()):
    path=Path(fixed['source_initial'])
    source=verify(path)
    if str(path)==latest['checkpoint'] and source['policy_version']==latest['version']:return source
    receipt=path.parent/'prepared.json'
    if state.get('initial')==str(path) and receipt.is_file():
        prepared=s.desk.read(receipt)
        previous=verify(Path(latest['checkpoint']))
        if prepared.get('source')!=latest['checkpoint']:
            if not prepared.get('source') or path in _seen or len(_seen)>=5:raise RuntimeError('检查点来源链条异常')
            parent=Path(prepared['source'])
            previous=bound_source(latest,dict(initial=str(parent)),dict(source_initial=str(parent)),verify,(*_seen,path))
        origin=previous
        if 'selected_from' in prepared:
            from scripts.train_human_clone import sha
            selection=Path(prepared['comparison'])
            plan=s.desk.read(selection.parent/'plan.json')
            chosen=Path(prepared['selected_from'])
            arm=prepared.get('selected_arm','alternative')
            expected_incumbent=previous['manifest_sha256']
            if 'nomination_sha' in prepared:
                nomination_file=selection.parent/'nomination.json'
                nomination=s.desk.read(nomination_file)
                if (sha(nomination_file)!=prepared['nomination_sha'] or nomination['tip']!=prepared['source']
                        or nomination['tip_sha']!=previous['manifest_sha256']
                        or nomination['contender']!=plan['sources']['incumbent']):
                    raise RuntimeError('中途版本提名收据不符')
                expected_incumbent=nomination['contender_sha']
            if (selection!=receipt.parent.parent/'result.json'
                    or sha(selection)!=prepared.get('comparison_sha')
                    or arm!=('alternative' if s.desk.read(selection)['use_alternative'] else 'incumbent')
                    or plan['sources'][arm]!=str(chosen)
                    or plan['identities']['incumbent']!=expected_incumbent
                    or plan['identities'][arm]!=prepared['selected_sha']):
                raise RuntimeError('续考的学习方选拔收据不符')
            origin=verify(chosen)
            if origin['manifest_sha256']!=prepared['selected_sha']:
                raise RuntimeError('续考的备选学习方身份已改变')
        if 'archive_from' in prepared:
            donor=Path(prepared['archive_from'])
            origin=verify(donor)
            manifest=s.desk.read(path/'manifest.json')['manifest']
            parent_manifest=s.desk.read(Path(prepared['source'])/'manifest.json')['manifest']
            origin_field={'remove_distance_occupancy_cost':'remove_distance_occupancy_cost',
                          'retained_selfplay_archive':'archive_initialization',
                          'distance_conditioned_archive':'policy_search',
                          'interaction_conditioned_archive':'policy_search','bias_conditioned_archive':'policy_search',
                          'selfplay_outcome_direction':'policy_search'}.get(prepared.get('experiment'))
            if (not origin_field or origin['manifest_sha256']!=prepared.get('archive_sha')
                    or manifest.get(origin_field,{}).get('archive_sha')!=origin['manifest_sha256']
                    or parent_manifest['full_tactics_configuration']['config']!=manifest['full_tactics_configuration']['config']):
                raise RuntimeError('历史探索策略与同条件对照不一致')
        if (prepared.get('source_sha')==previous['manifest_sha256']
                and prepared.get('candidate')==str(path) and prepared.get('candidate_sha')==source['manifest_sha256']
                and prepared.get('PPO_updates')==0 and source['policy_version']==previous['policy_version']+1
                and source['n_updates']==origin['n_updates'] and source['num_timesteps']==origin['num_timesteps']):
            return source
    raise RuntimeError('补考的起始模型与最近成绩或已校验的分支不符')


def _verified_separate_exam(state, record, item):
    """A retried frozen evaluation can finish in a different process from PPO."""
    checks=record.get('evaluation_attempts') or []
    if not checks or not item.get('checkpoint') or item.get('completed_batches')!=1:
        return None
    fixed=checks[-1]
    if (record['status']!='completed_all_segments' or fixed.get('error')
            or fixed.get('status')!='stopped_after_bounded_run'
            or not fixed.get('run') or not fixed.get('source')
            or not (fixed['source']==item['checkpoint']==record.get('latest_recoverable_candidate'))
            or not (fixed['run']==state.get('live_run')==record.get('last_fixed_evaluation')==record.get('current_run'))):
        return None
    trained=Path(item['run']); tested=Path(fixed['run']); source=Path(fixed['source'])
    if trained==tested or source.parent!=trained/'candidates':
        return None
    for entry,path in ((item,trained),(fixed,tested)):
        job=ROOT/'runs/jobs'/path.name
        if path.parent!=ROOT/'runs/live' or entry.get('job')!=str(job):
            return None
        finished=s.desk.read(job/'completion.json')
        if finished.get('output')!=str(path) or finished.get('status')!=entry['status']:
            return None
        if path==trained and finished.get('latest_recoverable_candidate')!=str(source):
            return None
        if path==tested and (finished.get('error') or finished.get('returncode')!=0
                or record.get('current_job')!=str(job)):
            return None
    meta=s.desk.read(source/'manifest.json')
    version=meta['manifest']['policy_version']
    summary=s.desk.read(tested/'run_summary.json')
    from hashlib import sha256
    from pvpbot2.desk_metrics import training_throughput
    if (sha256((source/'manifest.json').read_bytes()).hexdigest()!=item.get('checkpoint_manifest_sha256')
            or summary.get('initial_checkpoint_metadata')!=meta or summary.get('mode')!='evaluate'
            or summary.get('training_batches')!=[] or summary.get('error')
            or s.desk.read(tested/'configuration.json')['arguments']['resume']!=str(source)
            or not training_throughput(record,version)):
        return None
    panel=s.collect_exam(dict(attempts=[fixed]),version)
    return source if panel['opponent_sha']==(state.get('opponent_binding') or {}).get('opponent_sha') else None


def closed_update(state,record,*,exam_complete=True):
    """Recover a verified native update before the desk has settled it."""
    if state.get('chain') and any(row.get('chain') == state['chain']
            and row.get('checkpoint') == record.get('latest_recoverable_candidate')
            for row in state.get('results',[])):
        return None
    pending=record.get('pending_attempt') or {}
    accounting=(exam_complete and record.get('status')=='needs_user' and not pending.get('user_reason')
                and record.get('reason')=='RuntimeError:completed_PPO_accounting_failed'
                and (record.get('fixed') or {}).get('batches_per_segment')==[1])
    if exam_complete and not accounting and record.get('status') in ('needs_user','completed_all_segments'):
        reason=str(record.get('reason'))
        attempts=record.get('attempts') or []
        if record['status']=='needs_user' and not (reason.startswith('PermissionError:')
                and reason.endswith(' -> '+repr(str(ROOT/'runs/当前状态.json')))):
            return None
        if (record.get('completed_batches')!=1 or not attempts
                or (record.get('fixed') or {}).get('batches_per_segment')!=[1]
                or any(record.get(k) for k in ('active_attempt','pending_attempt','pending_evaluation','unaccounted_completed_batches'))):
            return None
        item=attempts[-1]
        if record.get('last_fixed_evaluation'):
            return _verified_separate_exam(state,record,item)
        if (item.get('status')!='stopped_after_bounded_run' or item.get('fault') or item.get('completed_batches')!=1
                or not item.get('run') or item['run']!=state.get('live_run') or item['run']!=record.get('current_run')
                or not item.get('checkpoint') or item['checkpoint']!=record.get('latest_recoverable_candidate')):
            return None
        run=Path(item['run']);target=Path(item['checkpoint']);job=ROOT/'runs/jobs'/run.name
        if (run.parent!=ROOT/'runs/live' or target.parent!=run/'candidates' or str(job)!=item.get('job')
                or str(job)!=record.get('current_job')):
            return None
        finished=s.desk.read(job/'completion.json')
        if (finished.get('returncode')!=0 or finished.get('error') or finished.get('status')!=item['status']
                or finished.get('output')!=str(run) or finished.get('latest_recoverable_candidate')!=str(target)):
            return None
        version=s.desk.read(target/'manifest.json')['manifest']['policy_version']
        result=s.collect_exam(dict(attempts=[item]),version)
        return target if result['opponent_sha']==(state.get('opponent_binding') or {}).get('opponent_sha') else None
    item=pending
    interrupted=record.get('status')=='paused' and item.get('user_reason') in ('runs/STOP','worker_user_stop')
    if (not (interrupted or accounting) or item.get('bounded') is not exam_complete or item.get('completed_batches')!=1
            or record.get('completed_batches')!=0 or record.get('active_attempt') or record.get('pending_evaluation')
            or record.get('unaccounted_completed_batches') or not item.get('candidate') or not item.get('run')
            or item['run']!=record.get('current_run') or item['run']!=state.get('live_run')
            or item.get('job')!=record.get('current_job')):return None
    run=Path(item['run']);job=Path(item['job'])
    target=Path(item['candidate'])
    if target.parent!=run/'candidates' or job!=ROOT/'runs/jobs'/run.name:return None
    finished=s.desk.read(job/'completion.json')
    if accounting and (run.parent!=ROOT/'runs/live' or finished.get('output')!=str(run)):return None
    if not exam_complete:
        summary=s.desk.read(run/'run_summary.json')
        batches=summary.get('training_batches',[])
        if (finished.get('returncode')!=1 or finished.get('status')!='failed_or_interrupted'
                or finished.get('error')!='ExternalInterruption: user_stop'
                or summary.get('error')!=finished['error'] or len(batches)!=1
                or batches[0].get('rollout',{}).get('optimizer_completed') is not True
                or batches[0].get('policy_version')!=item.get('last_completed_policy_version')
                or any(x.get('label')=='after_batch_0001' for x in summary.get('evaluations',[]))
                or finished.get('latest_recoverable_candidate')!=str(target)
                or summary.get('latest_recoverable_candidate')!=str(target)):return None
        return target
    if (finished.get('returncode')!=0 or finished.get('error') or finished.get('status')!='stopped_after_bounded_run'
            or finished.get('latest_recoverable_candidate')!=str(target)):return None
    result=s.collect_exam(dict(attempts=[item],evaluation_attempts=[]),item['last_completed_policy_version'])
    if result['games']!=6 or result['opponent_sha']!=(state.get('opponent_binding') or {}).get('opponent_sha'):return None
    return target


def recovery_reference(chain,record,source,target,expected_hp):
    """Keep the original pretest intact when a released actor is tested at new HP."""
    from scripts.desk import tactical_review
    from scripts.train_human_clone import sha
    original=s.before_exam(record)
    path=chain/'separate_health_control.json'
    if not path.is_file():
        return original,None
    control=s.desk.read(path)
    fixed=record['fixed']
    if (not original or not expected_hp or control.get('health')!=expected_hp
            or control.get('chain')!=str(chain)
            or control.get('source_hash')!=source['manifest_sha256']
            or control.get('target_hash')!=sha(target/'manifest.json')
            or control.get('pending',{}).get('source')!=str(target)
            or control.get('pending',{}).get('policy_version')!=source['policy_version']+1):
        raise ValueError('独立血量对照与本轮训练来源或条件不符')
    saved=control['exam']
    comparison=Path(saved['exam']).resolve(strict=True)
    if (not comparison.is_relative_to(ROOT/'runs/live') or comparison.name!='frozen.json'
            or sha(comparison)!=control['exam_hash']):
        raise ValueError('独立对照不在本项目内或结果已发生变化')
    row=tactical_review.verified_exam(Path(source['path']),Path(fixed['frozen_opponent_bundle']),
                                     744194,comparison)
    if (row!=saved or row['opponent_sha']!=original['opponent_sha']
            or row['version']!=source['policy_version']):
        raise ValueError('独立对照的策略或冻结对手不匹配')
    report=tactical_review.review(row)
    if (tactical_review.opening_health(report)!=[expected_hp]*6
            or not all(g['accounted'] for g in report['games'])):
        raise ValueError('独立对照血量或逐局对账不完整')
    return row,dict(original_exam=original['exam'],new_exam=row['exam'],health=expected_hp,
                    receipt=str(path),receipt_sha256=sha(path))


def main(continue_mirror=False, *, co=None, lock_held=False, prepare=False):
    d=s.desk
    ctl=d.legacy()
    import run_duel_selfplay as duel
    lock=None if lock_held else WindowsControlMutex('Global\\PVPBOT2_DESK_SESSION_V1')
    if lock:lock.acquire()
    recovering=False
    try:
        state=d.read(s.CURRENT)
        chain=Path(state['chain'])
        record=d.read(chain/'progress.json')
        closed=closed_update(state,record)
        saved_update=closed or closed_update(state,record,exam_complete=False)
        target=saved_update or Path(record['latest_recoverable_candidate'])
        fixed=record['fixed']
        latest=d.read(s.LATEST)
        source=bound_source(latest,state,fixed,ctl.verify_checkpoint)
        target_version=source['policy_version']+1
        resuming=(state['phase'] in ('补考准备','冻结测试') and state.get('recovering_exam')==str(target))
        settled=(record['status']=='completed_all_segments' and not record.get('pending_evaluation')
                 and (closed is not None or state.get('recovering_exam')==str(target)))
        pending=(record['status'] in ('needs_user','paused') and (record.get('pending_evaluation') or {}).get('source')==str(target))
        if ((not resuming and state['phase'] not in ('训练异常','已停止','等待房主补货')) or not (saved_update or settled or pending)
                or (not saved_update and (record['completed_batches']!=1 or record.get('pending_attempt')))
                or record.get('active_attempt') or record.get('unaccounted_completed_batches')
                or ctl.verify_checkpoint(target)['policy_version']!=target_version):
            raise RuntimeError('保存点与待补考账目不匹配')
        co=co or d.Coordinator(print)
        co.guard()
        ctl.assert_no_local_controller()
        previous_run=Path(record['current_run'])
        ctl.assert_local_release(previous_run);ctl.authenticated_peer(previous_run)
        folder=d.STATE/'sessions'/state['session']
        def publish(**fields):
            state.update(fields,updated=time.time())
            d.save(folder/'session.json',state)
            d.save(s.CURRENT,state)
        import os
        recovering=True
        publish(phase='补考准备',recovering_exam=str(target),model=target_version,pid=os.getpid(),error=None,ended=None)
        co.preparation_progress=lambda step:publish(preparation_step=step)
        from scripts.desk.room import Room
        from pvpbot2 import desk_mirror
        if (state.get('opponent_binding') or {}).get('selfplay'):
            co.expected_max_hp=getattr(co,'mirror_health',None) or state.get('expected_max_hp') or d.read(desk_mirror.SELFPLAY).get('expected_max_hp')
            baseline,reference=recovery_reference(chain,record,source,target,co.expected_max_hp)
            publish(expected_max_hp=co.expected_max_hp)
        if not settled and not closed:
            import uuid
            ready_folder=chain/('desk_resume_ready_'+uuid.uuid4().hex)
            prepared=Room(co).prepare() if prepare else None
            reusable=s.ready(co,ready_folder)
            if not reusable and (d.LOCAL/'host_empty_boiled_crab.png').is_file():
                empty=Room(co).check_host_reset_stock()
                if empty:raise RuntimeError('待补考：房主随身煮熟螃蟹仍为 0 '+empty)
            d.save(chain/'exam_reentry.json',dict(prepared=str(prepared or ready_folder),ready=str(ready_folder),
                   source=str(target),total_faults=record['total_faults'],fresh_pair=True))
        style=fixed['opponent_rotation'][0]
        stored_bundle=fixed.get('frozen_opponent_bundle')
        binding=dict(d.read(duel.LEDGER),main_checkpoint=source['path'],clone_bundle=stored_bundle or 'unused',
                     remaining_updates={'main_clone':1})
        plan=dict(d.read(duel.PLAN),configuration=fixed['configuration'])
        _,_,args=duel.phase_command(plan,binding,'main_clone',binding['cycle'],fixed['max_wall_seconds'])
        if 'gae_lambda' in fixed:args.extend(['--gae-lambda',str(fixed['gae_lambda'])])
        if 'movement_decision_seconds' in fixed:
            args.extend(['--movement-decision-seconds',str(fixed['movement_decision_seconds'])])
        if 'steps_per_batch' in fixed:args.extend(['--steps-per-batch',str(fixed['steps_per_batch'])])
        if style in desk_mirror.PRACTICE:desk_mirror.bind_practice(args,style)
        elif style=='mirror_breakaway_v1':args[args.index('--opponent-rotation')+1]=style
        args[0]=d.PYTHON
        args[args.index('--seed')+1]=str(fixed['seed_initial'])
        args[args.index('--prefix')+1]=chain.name.removesuffix('_chain')
        if fixed['skip_initial_evaluation']:args.append('--skip-initial-evaluation')
        with (chain/'desk_resume.log').open('a',encoding='utf8') as f:
            env=dict(os.environ,PVPBOT2_TRAINER_PRIORITY=plan.get('trainer_process_priority','normal'))
            publish(phase='冻结测试',games=0,trial_video_prefix=None)
            if not settled:
                from pvpbot2 import desk_supervisor
                desk_supervisor.post('结算停止前已完成的模型与六场冻结成绩' if closed else '双端重新就绪，续做冻结考卷',
                                     dict(模型=target_version,chain=str(chain)),None,attention=False)
                with subprocess.Popen([*args,'--resume-chain','--resume-stopped'],cwd=ROOT,stdout=f,
                                      stderr=subprocess.STDOUT,env=env,creationflags=subprocess.CREATE_NO_WINDOW) as child:
                    while child.poll() is None:
                        co.guard()
                        live=s.live_fields(d.read(chain/'progress.json'),state)
                        if live.get('phase')=='冻结测试' and live.get('model')==target_version:
                            publish(**live)
                        time.sleep(2)
                    co.guard()
                    if child.returncode:raise RuntimeError('冻结补考未结算，请核对 '+str(chain/'desk_resume.log'))
        record=d.read(chain/'completion.json')
        if (record['status']!='completed_all_segments' or record.get('pending_evaluation')
                or record['completed_batches']!=1 or record['latest_recoverable_candidate']!=str(target)):
            raise RuntimeError('补考未通过结算核对')
        result=s.collect_exam(record,target_version)
        binding_snapshot=state.get('opponent_binding') or {}
        if binding_snapshot.get('selfplay'):
            if style!='frozen_model' or binding_snapshot['opponent_bundle']!=stored_bundle:
                raise ValueError('补考陪练与开局绑定不符')
            checked=desk_mirror.frozen_model(Path(stored_bundle),expected_sha=binding_snapshot['opponent_sha'])
            if result['opponent_sha']!=checked['opponent_sha']:raise ValueError('实际补考陪练摘要不符')
            result.update(binding_snapshot)
            kind,version,digest=checked['opponent_kind'],checked['opponent_version'],checked['opponent_sha']
        elif style in desk_mirror.PRACTICE or style=='mirror_breakaway_v1':
            kind,version,digest='practice',style,result['opponent_sha']
            result.update(practice_style=style)
        else:
            bundle=d.read(Path(stored_bundle))
            digest=bundle['manifest_sha256']
            kind='clone' if digest==d.read(desk_mirror.COURSE)['clone_sha'] else 'self'
            version=d.read(ROOT/bundle['manifest_path'])['source']['policy_version']
        result.update(checkpoint=str(target),chain=str(chain),opponent_weapon=d.MIRROR,
                      mirror_round=latest['mirror_round']+1,opponent_kind=kind,
                      opponent_version=version,opponent_sha=digest,opponent_bundle=stored_bundle)
        from pvpbot2.desk_metrics import training_throughput
        from scripts.desk import tactical_review,reset_supply
        result['throughput']=training_throughput(record,result['version'])
        notify=bool(state['options']['ds_fault'] or state['options']['ds_round'])
        reset_supply.after_exam(result,notify,settling_closed=True)
        if result.get('selfplay'):
            course=d.read(desk_mirror.SELFPLAY)
            if reference:
                result['separate_health_control']=reference
            candidate=tactical_review.check_selfplay(result,course,notify,baseline)
            from scripts.desk.spacing_watch import settle
            state['spacing_watch']=settle(result,record,course)
            state['spacing_watch_error']=result.get('spacing_watch_error')
            if state['spacing_watch'] and state['spacing_watch']['change_peer']:
                candidate=None
        else:
            candidate=tactical_review.check(result,d.read(desk_mirror.COURSE),notify)
        state.update(phase='已完成',model=result['version'],completed=state['round'],error=None,
                     results=[*state['results'],result],ended=time.time(),recovered_exam=True)
        state.pop('recovering_exam',None)
        if candidate and getattr(co,'archive_nominees',False):
            entry=folder/'nominations'/f"v{candidate['version']}.json"
            d.save(entry,candidate)
            state['archived_nomination']=str(entry)
        elif candidate:
            d.save(s.HUMAN_TRIAL,candidate)
            state.update(phase='等待真人试打',human_trial=candidate['version'])
        folder=d.STATE/'sessions'/state['session']
        d.save(folder/'session.json',state); d.save(s.CURRENT,state)
        d.save(s.LATEST,result); d.save(d.STATE/'opponents'/d.MIRROR/'latest_examined.json',result)
        ctl.old.update_state(training_desk_session=str(folder/'session.json'),training_desk_model=result['version'])
    except Exception as error:
        if recovering:
            publish(phase='已停止' if isinstance(error,InterruptedError) or ctl.stop_reason(ROOT) else '训练异常',
                    error=str(error),ended=time.time())
        raise
    finally:
        if lock:lock.close()
    if continue_mirror and not state.get('human_trial'):
        opts=s.options(dict(state['options'],mirror_selfplay=True))
        s.run(d.Coordinator(print),opts)
    return state

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--continue-mirror',action='store_true',help='补齐冻结成绩后由训练台继续内战课程')
    main(parser.parse_args().continue_mirror)
