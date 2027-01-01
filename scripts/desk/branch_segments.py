"""Join actual closed frozen trials across native deterministic trial-offset restarts."""
from collections import Counter
from pathlib import Path
from statistics import mean
import subprocess

from pvpbot2 import training_desk as desk,desk_session
from pvpbot2.desk_metrics import exam_outcome, fractional_exchange
from scripts.desk import tactical_review as tactical
from scripts.train_human_clone import sha


def stopped_ticket():
    """Snapshot the stopped comparison at a user-initiated start, before taking control."""
    if not desk_session.CURRENT.is_file():return None
    state=desk.read(desk_session.CURRENT)
    if state.get('phase')!='已停止' or not state.get('search_comparison') or not state.get('trial_video_prefix'):return None
    folder=Path(state['search_comparison']).resolve()
    first=Path(state['trial_video_prefix']).resolve()
    if (folder.parent!=desk.STATE/'mirror_selfplay/learner_branches' or first.parent!=desk.ROOT/'runs/live'
            or not first.name.startswith(folder.name+'_p') or not (folder/'plan.json').is_file()):return None
    attempts=[first,*sorted(first.parent.glob(first.name+'_offset*_a??'),key=lambda p:p.name.rsplit('_a',1)[1])]
    run=attempts[-1]
    try:tactical.confirmation_stop(run)
    except InterruptedError:
        return dict(session=state['session'],folder=str(folder),plan=sha(folder/'plan.json'),run=str(run),
                    summary=sha(run/'run_summary.json'),completion=sha(desk.ROOT/'runs/jobs'/run.name/'completion.json'))
    return None


def acknowledge(co,ticket):
    if not ticket or stopped_ticket()!=ticket:raise InterruptedError('待恢复的停止记录已变化')
    run=Path(ticket['run']);ctl=desk.legacy()
    co.guard();ctl.assert_no_local_controller();ctl.assert_local_release(run);ctl.authenticated_peer(run)
    if stopped_ticket()!=ticket:raise InterruptedError('核验松键期间停止记录已变化')
    co.guard()
    desk.save(Path(ticket['folder'])/run.name/'manual_resume.json',ticket)


def check_segment_stop(run, folder):
    try:tactical.confirmation_stop(run)
    except InterruptedError:
        comparison=folder.parent
        file=comparison/run.name/'manual_resume.json'
        if not file.is_file():raise
        t=desk.read(file)
        if (t.get('folder')!=str(comparison) or t.get('run')!=str(run) or t.get('plan')!=sha(comparison/'plan.json')
                or t.get('summary')!=sha(run/'run_summary.json')
                or t.get('completion')!=sha(desk.ROOT/'runs/jobs'/run.name/'completion.json')):raise
        return True
    return False


def retryable_interruption(run, completion):
    error=str(completion.get('error'))
    if error.startswith('ExternalInterruption:'):
        return True
    remote_timeout=(error.startswith('RemoteError: cannot reach ') and error.endswith('timed out>'))
    if ((not remote_timeout and error!='RuntimeError: faulted runtime cannot transfer control')
            or completion.get('status')!='failed_or_interrupted' or not completion.get('returncode')):
        return False
    # A stopped controller stays stopped. Only a new worker at a verified round
    # boundary can take over. Caller also checks both real release receipts.
    tactical.confirmation_stop(run)
    try:
        closed=desk.read(run/'learner/input_event_writer_close.json')
        if not closed['close']['drain_complete'] or closed['errors']:return False
        stops=[r for r in tactical.rows(run/'learner/input_events.jsonl') if r.get('event')=='input_stopped']
        if (len(stops)!=1 or stops[0]['reason']!='input_heartbeat_expired'
                or stops[0]['held_after']!=[] or stops[0]['errors']!=[]):return False
        if remote_timeout and not (run/'episodes.jsonl').exists():
            return ((run/'transitions.jsonl').stat().st_size==0
                    and not any(r.get('event') in ('episode_closed','paired_reset_complete','paired_prepared')
                                for r in tactical.rows(run/'events.jsonl')))
        games=list(tactical.rows(run/'episodes.jsonl'))
        if not games or not all(g['terminal'] and not g['truncated'] for g in games):return False
        receipts=desk.read(run/'frozen_inference_timing.json')['first_choice_diagnostics']
        ids=[g['episode_id'] for g in games]
        if [r['episode_id'] for r in receipts if r['boundary']=='completed_episode']!=ids:return False
        if remote_timeout:
            # A prepare RPC can time out between two trials. Only resume at a
            # new episode after a closed trajectory and a verified peer exit.
            if len(ids)!=len(set(ids)) or len(receipts)!=len(ids):return False
            closed_ids=[];tail=[]
            for event in tactical.rows(run/'events.jsonl'):
                if event.get('event')=='episode_closed':
                    closed_ids.append(event['episode_id'])
                    tail=[event]
                elif len(closed_ids)==len(ids):
                    if event.get('event') not in {'start_arm_stop_state','start_commit_stop_state',
                            'D_coverage_stop_diagnostics','paired_stop_requested','partner_stop_result'}:
                        return False
                    tail.append(event)
            if (closed_ids!=ids or tail[0]['at']>=stops[0]['monotonic']
                    or tail[-1]['event']!='partner_stop_result'
                    or not any(e.get('event')=='paired_stop_requested' and
                               e.get('reason')=='entrypoint_error:RemoteError' for e in tail)):
                return False
            result=tail[-1]['result'];process=result['process']
            if (not result['stop_acknowledged'] or process['running'] is not False
                    or process['exit_code']!=0 or process['forced'] is not False):
                return False
            last=None
            for row in tactical.rows(run/'transitions.jsonl'):
                last=row
            return bool(last and last['event']=='transition' and last['terminated']
                        and not last['truncated'] and last['trainable']
                        and last['after']['episode_id']==ids[-1])
        tail=[r for r in tactical.rows(run/'events.jsonl')
              if r.get('event') in ('episode_closed','paired_reset_complete')]
        return (len(tail)>=2 and tail[-2]['event']=='episode_closed' and tail[-2]['episode_id']==ids[-1]
                and tail[-1]['event']=='paired_reset_complete'
                and tail[-2]['at']<=tail[-1]['at']<stops[0]['monotonic'])
    except (KeyError,TypeError,OSError,ValueError):
        return False


def collect(source,bundle,seed,runs,folder,*,decision='stochastic'):
    ctl=desk.legacy()
    source=source.resolve()
    checkpoint=ctl.verify_checkpoint(source)
    spec=desk.read(bundle)
    segments=[];trace=[];seen=set();protocol=None
    count=0
    for run in runs:
        run=run.resolve(strict=True)
        job=desk.ROOT/'runs/jobs'/run.name
        check_segment_stop(run,folder)
        ctl.assert_no_local_controller();ctl.assert_local_release(run);ctl.authenticated_peer(run)
        finished=desk.read(job/'completion.json')
        launch=desk.read(job/'job.json')
        cfg=desk.read(run/'configuration.json')
        args=cfg['arguments']
        bounded=(finished.get('returncode')==0 and finished.get('status')=='stopped_after_bounded_run' and not finished.get('error'))
        interrupted=(finished.get('returncode') not in (None,0) and finished.get('status')=='failed_or_interrupted'
                     and retryable_interruption(run,finished))
        if not (bounded or interrupted):raise ValueError('分段运行缺少已结算或外部中断的正式收据')
        if (launch['mode']!='evaluate' or cfg['mode']!='evaluate' or Path(launch['source']).resolve()!=source
                or launch['source_manifest_sha256']!=checkpoint['manifest_sha256']
                or cfg['frozen_model_opponent']!=spec or args['eval_seed']!=seed
                or args['eval_trial_offset']!=count or args['eval_episodes']!=6-count
                or decision not in ('stochastic','deterministic')
                or args['deterministic_evaluation']!=(decision=='deterministic') or args['eval_policies']!=['model']):
            raise ValueError('分段考卷的源、对手、种子或试次序号不匹配')
        episodes=list(tactical.rows(run/'episodes.jsonl')) if (run/'episodes.jsonl').exists() else []
        if bounded and len(episodes)!=6-count:raise ValueError('正常结算的续考场数与实际记录不符')
        trace.append(dict(run=str(run),offset=count,games=len(episodes),error=finished.get('error')))
        if not episodes:continue
        mode,=[e for e in tactical.rows(run/'events.jsonl') if e.get('event')=='execution_mode' and e.get('mode')=='evaluation']
        timing=desk.read(run/'frozen_inference_timing.json')
        receipts=[r for r in timing['first_choice_diagnostics'] if r.get('boundary')=='completed_episode']
        resume=mode['evaluation_resume']
        plain,shifted=(('independent_trial_action_rng_v2','independent_trial_action_rng_offset_v3')
                       if decision=='deterministic' else
                       ('independent_trial_torch_cpu_action_rng_v1','independent_trial_torch_cpu_action_rng_offset_v1'))
        expected=shifted if count else plain
        scenario_rule='D_begin_style_index_then_opponent_seed_v1' if count else 'unshifted'
        if (mode['evaluation_protocol']!=expected or mode['evaluation_seed']!=seed or mode['policy_kind']!='model'
                or mode['policy_version']!=checkpoint['policy_version'] or mode['deterministic']!=(decision=='deterministic')
                or mode['evaluation_trial_seconds']!=180 or resume['trial_offset']!=count
                or resume['skipped_scenarios']!=count or resume['scenario_rule']!=scenario_rule
                or resume['physical_state_replayed'] is not False or len(receipts)!=len(episodes)):
            raise ValueError('无可信的逐场冻结种子或关闭证据')
        # Actual trial indices and scenario skips are verified above. Use the
        # same comparable protocol key as the uninterrupted six-episode panel.
        key=tactical.signature(cfg,dict(seed=seed,decision=decision,evaluation_trial_seconds=mode['evaluation_trial_seconds'],
            evaluation_protocol=plain,evaluation_resume=dict(
                trial_offset=0,skipped_scenarios=0,scenario_rule='unshifted',physical_state_replayed=False)),run=run)
        if protocol is not None and key!=protocol:raise ValueError('续考之间的游戏条件变化')
        protocol=key
        games=[]
        for g,receipt in zip(episodes,receipts):
            eid=g['episode_id']
            if (receipt['episode_id']!=eid or receipt['trial']!=count or receipt['policy_kind']!='model'
                    or eid in seen or g['policy_version']!=checkpoint['policy_version']
                    or g['opponent_model_manifest_sha256']!=spec['manifest_sha256']
                    or exam_outcome(g) not in ('win','loss','draw','timeout','simultaneous_death','mutual_death')):
                raise ValueError('关闭回执、实际试次序号或双方身份不匹配')
            seen.add(eid);count+=1;games.append(dict(episode_id=eid,actual_metrics=g))
        segments.append(dict(run=str(run),rows=games))
    if count!=6:raise ValueError(f'已结算 {count}/6 局，仍需按原序号续考')
    stats=[r['actual_metrics'] for seg in segments for r in seg['rows']]
    outcomes=dict(Counter(exam_outcome(g) for g in stats))
    path=folder/'segmented_exam.json'
    row=dict(checkpoint=str(source),checkpoint_sha256=checkpoint['manifest_sha256'],version=checkpoint['policy_version'],
             opponent_sha=spec['manifest_sha256'],opponent_version=desk.read(desk.ROOT/spec['manifest_path'])['source']['policy_version'],
             role='main',games=6,outcomes=outcomes,win_rate=outcomes.get('win',0)/6,
             mean_raw_hp=mean(g['damage_dealt']-g['damage_taken'] for g in stats),seed=seed,
             mean_opening_hp_fraction_net=fractional_exchange(stats,'initial_hp'),
             segments=segments,attempts=trace,matched_protocol=protocol,last_run=str(runs[-1].resolve()),exam=str(path))
    desk.save(path,row)
    return row


def series(source,bundle,seed,first,previous,folder,*,decision='stochastic'):
    ctl=desk.legacy();co=desk.Coordinator(print)
    attempts=[first,*sorted(first.parent.glob(first.name+'_offset*_a??'),key=lambda r:int(r.name.rsplit('_a',1)[1]))]
    if len(attempts)==1 and not check_segment_stop(first,folder):
        try:return tactical.frozen_run(source,bundle,seed,first,previous,folder,decision=decision)
        except ValueError:
            job=desk.ROOT/'runs/jobs'/first.name/'completion.json'
            if not job.exists() or desk.read(job).get('returncode')==0:raise
    while True:
        previous=attempts[-1]
        for run in attempts:check_segment_stop(run,folder)
        co.guard();ctl.assert_no_local_controller();ctl.assert_local_release(previous);ctl.authenticated_peer(previous)
        count=sum(sum(1 for _ in tactical.rows(run/'episodes.jsonl')) for run in attempts if (run/'episodes.jsonl').exists())
        if count==6:return collect(source,bundle,seed,attempts,folder,decision=decision)
        completion=desk.read(desk.ROOT/'runs/jobs'/previous.name/'completion.json')
        if not (0<=count<6 and completion.get('returncode') and
                retryable_interruption(previous,completion) and len(attempts)<7):
            raise RuntimeError('补考未结算或不可自动重试：'+str(completion.get('error')))
        errors=[str(desk.read(desk.ROOT/'runs/jobs'/r.name/'completion.json').get('error')) for r in attempts[-2:]]
        reentered=False
        if len(errors)==2 and all('E+3 did not show and finish animation_a=50180' in e for e in errors):
            from scripts.desk.room import Room
            receipt=folder/f'reentry_a{len(attempts)+1:02d}.json'
            if not receipt.exists() and not any(folder.glob('reentry_a*.json')):
                desk.save(receipt,dict(room=str(Room(co).prepare()),closed_games=count,seed=seed))
                reentered=True
        if count==0 and len(attempts)>=3 and not reentered:raise RuntimeError('连续三次尝试未产生完整对局')
        run=first.with_name(f'{first.name}_offset{count}_a{len(attempts)+1:02d}')
        if run.exists() or (desk.ROOT/'runs/jobs'/run.name).exists():raise RuntimeError('补考路径已存在')
        desk_session.ready(co,folder/f'ready_a{len(attempts)+1:02d}')
        args=tactical.frozen_arguments(source,run,bundle,seed,decision=decision)
        args[args.index('--episodes')+1]=str(6-count)
        args+=['--eval-trial-offset',str(count)]
        desk.save(folder/f'attempt_{len(attempts)+1:02d}.json',dict(seed=seed,offset=count,run=str(run)))
        with (folder/'evaluation.log').open('a',encoding='utf8') as f:
            subprocess.run([desk.PYTHON,*args],cwd=desk.ROOT,stdout=f,stderr=subprocess.STDOUT,
                           env=tactical.frozen_environment(),creationflags=subprocess.CREATE_NO_WINDOW)
        attempts.append(run)
