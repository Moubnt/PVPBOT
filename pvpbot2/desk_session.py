"""Finite desktop sessions. Each round commits one native update and its fixed exam."""
from functools import lru_cache
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import uuid

from . import training_desk as desk
from .input_runtime import WindowsControlMutex

ROOT, STATE = desk.ROOT, desk.STATE
CURRENT = STATE / 'session.json'
LATEST = STATE / 'latest_examined.json'
OPTIONS = desk.LOCAL / 'session_options.json'
DEFAULTS = dict(rounds=2, ds_round=True, ds_fault=True, push_done=False, push_fault=False, mirror_selfplay=False)
HUMAN_TRIAL = STATE/'mirror_selfplay'/'human_trial.json'
MIN_FREE_GIB = 24


def options(values):
    result = {**DEFAULTS, **values}
    if set(result) != set(DEFAULTS) or type(result['rounds']) is not int or not 1 <= result['rounds'] <= 999:
        raise ValueError('训练轮数须为 1 至 999 的整数')
    if any(type(result[k]) is not bool for k in DEFAULTS if k != 'rounds'):
        raise ValueError('监查及通知选项无效')
    return result


def round_training_args(course, number):
    gae_lambda = course['gae_lambda']
    trial = course.get('credit_trial')
    if trial and trial['first_round'] <= number <= trial['last_round']:
        gae_lambda = trial['gae_lambda']
    args = ['--gae-lambda', str(gae_lambda)]
    steps = course.get('steps_per_batch')
    collection = course.get('collection_trial')
    if collection and collection['first_round'] <= number <= collection['last_round']:
        steps = collection['steps_per_batch']
    if steps is not None:
        args.extend(['--steps-per-batch', str(steps)])
    if 'movement_decision_seconds' in course:
        args.extend(['--movement-decision-seconds', str(course['movement_decision_seconds'])])
    return args


def bind_frozen_movement(args, source):
    """A test follows its checkpoint even after the next course changes."""
    manifest = desk.read(Path(source)/'manifest.json')['manifest']
    period = manifest['arguments'].get('movement_decision_seconds')
    if period is not None:
        args[args.index('--movement-decision-seconds')+1] = str(period)


def opponent_assets(weapon):
    if weapon==desk.MIRROR:
        return STATE/'mod203_assets'
    if not isinstance(weapon,str) or not re.fullmatch('[a-f0-9]{32}',weapon):
        raise ValueError('陪练武器标识无效')
    binding=desk.LOCAL/'opponents'/(weapon+'.json')
    if not binding.is_file():
        raise ValueError('陪练武器已登记。该武器尚待校准游戏换装、动作与冻结考卷。')
    spec=desk.read(binding)
    if spec.get('host')!=desk.MIRROR or spec.get('peer')!=weapon:
        raise ValueError('陪练考卷的武器标识不匹配')
    assets=(ROOT/spec['assets']).resolve(strict=True)
    if not assets.is_relative_to((ROOT/'runs').resolve()):
        raise ValueError('对手考卷不在项目的训练资产目录')
    from .frozen_model_assets import preflight_bundle
    bundle=preflight_bundle(ROOT,desk.read(assets/'bundle.json'))
    if desk.read(ROOT/bundle['equipment_path']).get('desk_weapon_id')!=weapon:
        raise ValueError('冻结陪练的装备凭据与已选武器不匹配')
    desk.match_plan(desk.MIRROR,weapon,False)
    return assets


def learner_configuration(source, assets):
    from hashlib import sha256
    binding=desk.read(Path(source)/'manifest.json')['manifest'].get('full_tactics_configuration') or {}
    if (binding.get('config') or {}).get('backroll_light'):
        path=Path(binding['path']).resolve(strict=True)
        if sha256(path.read_bytes()).hexdigest()!=binding['sha256']:
            raise ValueError('模型绑定的滚刺配置摘要不符')
        return path
    return assets/'configuration.json'


def learner_roll_configuration(source, default):
    """Carry an explicitly bound combat trial into a new exam or practice."""
    from hashlib import sha256
    m=desk.read(Path(source)/'manifest.json').get('manifest',{})
    binding=m.get('full_tactics_configuration') or {}
    if not (binding.get('config') or {}).get('exhausted_jump_gate_version'):
        return default
    from .roll_timing_gate import THRUST_JUMP_CONTACT_VERSION, RollTimingConfig
    cfg=Path(binding['path']).resolve(strict=True)
    path=Path(m['arguments']['roll_timing_config']).resolve(strict=True)
    receipt=desk.read(cfg.parent/'prepared.json')
    if (path.parent!=cfg.parent or not path.is_relative_to((ROOT/'runs').resolve())
            or sha256(cfg.read_bytes()).hexdigest()!=receipt.get('configuration')
            or receipt['configuration']!=binding.get('sha256')
            or sha256(path.read_bytes()).hexdigest()!=receipt.get('timing')
            or RollTimingConfig(**desk.read(path)).jump_contact_version!=THRUST_JUMP_CONTACT_VERSION):
        raise ValueError('专项翻滚配置与检查点绑定记录不一致')
    return str(path)


def push(title, message):
    try:
        result = subprocess.run([desk.PYTHON, '-X', 'utf8', 'scripts/pushplus_notify.py',
            '--title', title, '--content', message], cwd=ROOT, capture_output=True,
            timeout=30, creationflags=subprocess.CREATE_NO_WINDOW)
    except (OSError,subprocess.TimeoutExpired) as exc:
        return dict(event=title,accepted=False,reason=type(exc).__name__)
    return dict(event=title, accepted=result.returncode == 0)


def verify_health_condition(samples,names,expected):
    """Check maxima before sampling. The normal two-sided reset restores current HP."""
    import json
    rows=[json.loads(line) for line in samples.read_text(encoding='utf8').splitlines() if line.strip()]
    def limits(row):
        by_name={x.get('name'):x.get('max_hp') for x in row['slots']}
        return [by_name.get(name) for name in names]
    if len(rows)<3 or any(limits(r)!=expected for r in rows[-3:]):
        raise RuntimeError(f'本组血量上限需要 {expected}，双机实测 {[limits(r) for r in rows[-3:]]}，已暂停开局')


def ready(co, folder):
    ctl = desk.legacy()
    co.guard()
    ctl.assert_no_local_controller()
    peer = desk.Peer()
    proof = ctl.fresh_game_environment(folder/'pair', folder)
    reference = desk.read(STATE/'reentry_20261208/verified.json')
    names = [reference['房主'], reference['陪练']]
    if proof.get('reciprocal_names') != names or not proof.get('healthy'):
        raise RuntimeError('本机房主和陪练角色未互相确认')
    expected=getattr(co,'expected_max_hp',None)
    if expected is not None:
        verify_health_condition(folder/'pair/learner/samples.jsonl',names,expected)
    from scripts.desk.room import Room
    room=Room(co)
    for role, name in zip(('host','peer'), names):
        actual = desk.Worker(peer, role, 'effects').wait(30, co.guard)
        desk.save(folder/(role+'_effects.json'), actual)
        if actual['free_gib'] < MIN_FREE_GIB:
            raise RuntimeError(role+' 节点磁盘空间低于训练预留值')
        if actual['own'] != name or len(actual['samples']) != 3 or not all(
            sample[str(effect)] == {'valid': True, 'present': True}
            for sample in actual['samples'] for effect in (46000000, 46000200)):
            raise RuntimeError(role+' 角色、玛莉卡的发辫或盈满之壶的开关状态不符')
        jar=room.verify_jar(role,actual)
        desk.save(folder/(role+'_jar.json'),jar)
        if role=='host':
            reusable=verified_reusable_stock(actual,jar)
        # Clicking the desk leaves the host game behind it. Use the game's
        # own visible window and capture the ready screen without sending keys.
        focus=desk.Worker(peer,role,'menu')
        focus.wait(20,co.guard)
        if role=='peer':
            peer.pull(focus.rel+'/game.jpg',focus.folder/'game.jpg')
        desk.save(folder/(role+'_screen.json'),{'path':str(focus.folder/'game.jpg')})
    return reusable


def verified_reusable_stock(actual, jar):
    from .practice_pool import TABLE_HASH
    edition=actual.get('pool_edition') or {}
    uses=jar.get('uses') or []
    return (edition.get('edition')=='pool_203_crab_v1' and edition.get('table_sha256')==TABLE_HASH
            and actual.get('table_sha256')==TABLE_HASH and bool(actual.get('game_instance'))
            and jar.get('identity')=={key:actual.get(key) for key in ('own','game_instance','table_sha256','extensions')}
            and jar.get('verified') is True and jar.get('jar_on') is True
            and jar.get('method')=='inventory_held_count_v1' and len(uses)==2
            and all(use.get('unchanged') is True and 50180 in use.get('animation',[]) for use in uses))


def stop_snapshot(marker):
    try:
        with marker.open('rb') as f:
            stat=os.fstat(f.fileno())
            return stat.st_ino,stat.st_mtime_ns,f.read(64)
    except FileNotFoundError:
        return None


def worker_stop_ticket():
    """A momentary F10 may leave a stopped worker receipt without a STOP file."""
    from scripts.train_human_clone import sha
    prior=desk.read(CURRENT) if CURRENT.is_file() else {}
    if prior.get('phase')!='已停止' or not prior.get('live_run') or not prior.get('chain'):return None
    run=Path(prior['live_run']);chain=Path(prior['chain']);record_file=chain/'progress.json'
    state=desk.read(ROOT/'runs/当前状态.json')
    if (not record_file.is_file() or state.get('requires_explicit_user_resume') is not True
            or state.get('current_fault')!='worker_user_stop' or state.get('automatic_training_hold')):return None
    record=desk.read(record_file)
    job=ROOT/'runs/jobs'/run.name/'completion.json'
    if (record.get('status')!='paused' or record.get('reason')!='worker_user_stop' or record.get('current_run')!=str(run)
            or run.parent!=ROOT/'runs/live' or not job.is_file()
            or desk.read(job).get('error')!='ExternalInterruption: user_stop'):return None
    return dict(session=prior['session'],run=str(run),chain=str(chain),progress_sha=sha(record_file),
                completion_sha=sha(job),summary_sha=sha(run/'run_summary.json'))


def resume_stopped_worker(co,ticket):
    ctl=desk.legacy()
    if worker_stop_ticket()!=ticket or ctl.stop_reason(ROOT)!='state_requires_explicit_user_resume':
        raise InterruptedError('双机停止状态已变化')
    run=Path(ticket['run'])
    ctl.assert_no_local_controller();ctl.assert_local_release(run);ctl.authenticated_peer(run)
    if (co.cancel.is_set() or worker_stop_ticket()!=ticket or ctl.stop_reason(ROOT)!='state_requires_explicit_user_resume'
            or (ROOT/'runs/STOP').exists() or (ROOT/'runs/PAUSE').exists()):raise InterruptedError('恢复核验期间收到其他停止')
    desk.save(Path(ticket['chain'])/'manual_resume.json',ticket)
    ctl.old.update_state(requires_explicit_user_resume=False,current_fault=None)
    co.guard()


def resume_clicked_stop(co, ticket):
    """A start button can acknowledge only the manual stop seen at click time."""
    ctl=desk.legacy()
    marker=ROOT/'runs/STOP'
    state_file=ROOT/'runs/当前状态.json'
    state=desk.read(state_file)
    manual_fault=state.get('current_fault') in ('F10','runs/STOP','worker_user_stop')
    f10_file=STATE/'last_f10.json'
    f10=desk.read(f10_file) if f10_file.exists() else {}
    acknowledged=(ticket is not None and (ticket[-1]==b'training_desk_user_stop'
                  or (ticket[-1]==b'' and (manual_fault or (f10.get('inode'),f10.get('mtime_ns'))==ticket[:2]))))
    if (acknowledged and not co.cancel.is_set() and ctl.stop_reason(ROOT)=='runs/STOP'
            and not (ROOT/'runs/PAUSE').exists() and not state.get('automatic_training_hold')
            and stop_snapshot(marker)==ticket):
        ctl.assert_no_local_controller()
        ctl.authenticated_peer()
        if not co.cancel.is_set() and stop_snapshot(marker)==ticket:
            archived=STATE/f'stop_ack_{time.time_ns()}'
            marker.rename(archived)
            if stop_snapshot(archived)!=ticket:
                if not marker.exists():archived.rename(marker)
                raise InterruptedError('启动期间收到新的停止请求')
            if manual_fault and state.get('requires_explicit_user_resume') is True:
                ctl.old.update_state(requires_explicit_user_resume=False,current_fault=None)
            co.note(dict(event='收到手动启动',phase='已确认上次停止，正在核验双端',receipt=str(archived)))
    co.guard()


def run(co, values, *, cold=False, prepare_course=None, initial_checkpoint=None, clicked_stop=None, comparison_resume=None, worker_resume=None):
    from .desk_metrics import declining
    opts = options(values)
    lock = WindowsControlMutex('Global\\PVPBOT2_DESK_SESSION_V1')
    lock.acquire()
    try:
        if clicked_stop is not None:
            resume_clicked_stop(co,clicked_stop)
        elif worker_resume is not None:
            resume_stopped_worker(co,worker_resume)
        else:
            co.guard()
        if comparison_resume is not None:
            from scripts.desk.branch_segments import acknowledge
            acknowledge(co,comparison_resume)
        if prepare_course is not None:
            prepare_course(co)
        prior=desk.read(CURRENT) if CURRENT.exists() else {}
        if prior.get('phase') in ('训练异常','已停止','等待房主补货','补考准备','冻结测试') and prior.get('chain'):
            path=Path(prior['chain'])/'progress.json'
            record=desk.read(path) if path.is_file() else {}
            from scripts.desk.resume_exam import main as settle_exam,closed_update
            closed=closed_update(prior,record)
            if closed or closed_update(prior,record,exam_complete=False) or record.get('pending_evaluation') or (prior.get('recovering_exam') and record.get('status')=='completed_all_segments'):
                co.note(dict(event='恢复上次训练',phase='结算原有 PPO 更新和六场已完成的冻结考卷' if closed
                             else '已保存 PPO 更新，核验双机后续做冻结考卷'))
                state=settle_exam(co=co,lock_held=True,prepare=cold)
                if state.get('human_trial') or (not opts['mirror_selfplay'] and opts['rounds']==1):return state
                if not opts['mirror_selfplay']:opts=dict(opts,rounds=opts['rounds']-1)
                cold=False
        from .desk_start_recovery import recover,stopped_startup
        failed_source=None
        new_start=True
        while True:
            prior=desk.read(CURRENT) if CURRENT.exists() else {}
            latest=desk.read(LATEST) if LATEST.exists() else {}
            cleared=None
            if latest.get('checkpoint')!=failed_source:
                cleared=recover(co,prior,latest,manual_start=new_start)
                if not cleared and stopped_startup(co,prior,latest):
                    cleared=Path(prior['chain'])
            new_start=False
            if cleared:
                failed_source=latest['checkpoint']
                # Preserve the requested start mode. _run checks the current room
                # and reopens it if needed. A restart can remove the Rune Arc.
            if (initial_checkpoint is None and opts['mirror_selfplay'] and not cleared
                    and latest and prior.get('ended') and not HUMAN_TRIAL.is_file()):
                from scripts.desk.search_learners import next_source
                try:
                    initial_checkpoint=next_source(co,prior,latest)
                except (ValueError,RuntimeError,OSError,KeyError) as exc:
                    snapshot=desk.read(CURRENT)
                    phase='已停止' if isinstance(exc,InterruptedError) or desk.legacy().stop_reason(ROOT) else '训练异常'
                    desk.save(CURRENT,dict(snapshot,phase=phase,error=str(exc),ended=time.time()))
                    if phase=='训练异常' and opts['ds_fault']:
                        from .desk_supervisor import post
                        event=dict(event='学习方比较中断',reason=str(exc)[:250],model=latest['version'])
                        try:
                            advice=desk.desk_assistant.advise(desk.KEY,event,['report'])
                        except Exception as error:
                            advice=dict(error=desk.desk_assistant.failure_reason(error))
                        post(event['event'],event,advice,attention=True)
                    raise
            try:
                state=_run(co, opts, declining, cold, initial_checkpoint, cleared)
            except RuntimeError:
                after=desk.read(CURRENT) if CURRENT.exists() else {}
                now=desk.read(LATEST) if LATEST.exists() else {}
                if (after.get('phase')!='训练异常' or after.get('session')==prior.get('session')
                        or now.get('checkpoint')==failed_source or not after.get('chain')):raise
                from .desk_start_recovery import empty_attempt
                path=Path(after['chain'])/'progress.json'
                if not path.is_file() or not empty_attempt(after,desk.read(path),now):raise
                co.guard()
                continue
            initial_checkpoint=None
            if not opts['mirror_selfplay'] or state.get('human_trial') or state.get('boundary_stop'):
                return state
            co.guard()
            cold=False
    finally:
        lock.close()


def stopped_before_update(prior, record, latest, verify):
    """On a new desk start, keep a stopped partial rollout archived with its original course."""
    pending=record.get('pending_attempt') or {}
    source=record.get('source_checkpoint') or {}
    if (prior.get('phase')!='已停止' or record.get('status')!='paused'
            or pending.get('user_reason') not in ('runs/STOP','worker_user_stop')
            or record.get('active_attempt') is not None or record.get('pending_evaluation')
            or record.get('unaccounted_completed_batches') or pending.get('completed_batches')!=0
            or record.get('completed_batches')!=0 or not pending.get('candidate')
            or pending.get('run')!=prior.get('live_run') or not latest.get('checkpoint')
            or not source.get('path') or source.get('policy_version')!=latest.get('version')):
        return False
    if source['path']!=latest['checkpoint']:
        if not unchanged_retry_chain(record,latest,verify):return False
    checkpoint=verify(Path(source['path']))
    interrupted=verify(Path(pending['candidate']))
    return (checkpoint==source and interrupted['policy_version']==source['policy_version']
            and interrupted['n_updates']==source['n_updates'])


def unchanged_retry_chain(record,latest,verify):
    from hashlib import file_digest
    from zipfile import ZipFile
    previous=Path(latest['checkpoint'])
    def weights(path):
        result={}
        with ZipFile(path/'model.zip') as archive:
            for name in sorted(x for x in archive.namelist() if x.endswith('.pth')):
                with archive.open(name) as f:result[name]=file_digest(f,'sha256').hexdigest()
        return result
    expected=weights(previous)
    original=verify(previous)
    if not {'policy.pth','policy.optimizer.pth'}<=expected.keys():return False
    for attempt in record.get('attempts',[]):
        if attempt.get('completed_batches')!=0:return False
        external=(attempt.get('status')=='failed_or_interrupted' and
                  str(attempt.get('fault','')).startswith('ExternalInterruption:'))
        if attempt.get('status')!='sampling_interrupted' and not external:return False
        run=Path(attempt['run'])
        candidate=Path(attempt['checkpoint'])
        if external and (verify(candidate)['n_updates']!=original['n_updates'] or weights(candidate)!=expected):
            return False
        if (candidate.parent!=run/'candidates' or desk.read(run/'configuration.json')['arguments']['resume']!=str(previous)
                or verify(candidate)['manifest_sha256']!=attempt['checkpoint_manifest_sha256']):return False
        previous=candidate
    pending=record['pending_attempt']
    candidate=Path(pending['candidate'])
    run=Path(pending['run'])
    return (str(previous)==record['source_checkpoint']['path'] and candidate.parent==run/'candidates'
            and desk.read(run/'configuration.json')['arguments']['resume']==str(previous)
            and record['source_checkpoint']['n_updates']==original['n_updates']
            and weights(previous)==expected and weights(candidate)==expected)


def _run(co, opts, declining, cold, initial_checkpoint=None, cleared_empty_chain=None):
    co.ds_recovery_enabled=opts['ds_fault']
    ctl = desk.legacy()
    import run_duel_selfplay as duel
    weapon=desk.selected_weapons()[1]
    from . import desk_mirror
    if weapon != desk.MIRROR:
        raise ValueError('本期训练为火焰枪小刺内战。其他武器先登记示范，双端独立学习待接入。')
    course=desk.read(desk_mirror.SELFPLAY)
    co.expected_max_hp=getattr(co,'mirror_health',course.get('expected_max_hp'))
    if course.get('paired_sampling') and co.expected_max_hp!=course.get('expected_max_hp'):
        raise ValueError('同版双侧采样必须使用原先配对的血量设置')
    if HUMAN_TRIAL.is_file():
        raise RuntimeError('已有待真人验收的冻结候选 '+str(HUMAN_TRIAL))
    assets=opponent_assets(weapon)
    if desk.read(ROOT/'runs/当前状态.json').get('automatic_training_hold'):
        raise RuntimeError('项目账本要求暂停训练')
    ledger, plan = desk.read(duel.LEDGER), desk.read(duel.PLAN)
    if ledger['status'] not in ('completed_cycle','completed_time_limit','prepared'):
        raise RuntimeError('交替训练账本仍有待核对的训练段')
    latest = desk.read(LATEST) if LATEST.exists() else {}
    if CURRENT.exists():
        prior=desk.read(CURRENT)
        if prior.get('chain'):
            chain=Path(prior['chain'])
            record=desk.read(chain/'progress.json') if (chain/'progress.json').exists() else {}
            if record and (record.get('active_attempt') is not None or record.get('pending_attempt')
                    or record.get('pending_evaluation') or record.get('unaccounted_completed_batches')
                    or (record.get('completed_batches') and prior.get('round',0)>prior.get('completed',0))):
                if chain!=cleared_empty_chain and not stopped_before_update(prior,record,latest,ctl.verify_checkpoint):
                    raise RuntimeError('上一轮已有在途采样、模型或待考成绩，先核对 '+str(chain))
    session = 'desk'+uuid.uuid4().hex[:12]
    folder = STATE/'sessions'/session
    folder.mkdir(parents=True)
    source = Path(latest.get('checkpoint',ledger['main_checkpoint']))
    if initial_checkpoint is not None:
        source=Path(initial_checkpoint).resolve(strict=True)
        if not source.is_relative_to((ROOT/'runs').resolve()):
            raise ValueError('内战分支须使用本项目 runs 中的检查点')
        manifest=desk.read(source/'manifest.json')['manifest']
        if manifest.get('learning_role','main')!='main':
            raise ValueError('该检查点属于陪练')
        ctl.verify_checkpoint(source)
    weapon_latest=STATE/'opponents'/weapon/'latest_examined.json'
    previous = desk.read(weapon_latest) if weapon_latest.exists() else (
        latest if latest.get('opponent_weapon',desk.MIRROR)==weapon else {})
    if previous and previous['checkpoint']!=str(source):previous={}
    state = dict(session=session, options=opts, target=opts['rounds'], completed=0,
                 expected_max_hp=co.expected_max_hp,
                 phase='核验双机', round=0, results=[], started=time.time(), pid=os.getpid(),
                 deadline=getattr(co,'deadline',None), desk_job=getattr(co,'desk_job',None),
                 opponent_weapon=weapon,opponent_name=desk.weapons()[weapon]['name'])
    search_file=desk_mirror.SELFPLAY.parent/'learner_branches/search.json'
    if course.get('learner_search') and search_file.is_file():
        search=desk.read(search_file)
        if search.get('stage')=='training':
            state.update(policy_label='我方探索分支',protected_model=desk.read(
                Path(search['protected'])/'manifest.json')['manifest']['policy_version'],
                compare_at_round=search['compare_at_round'])
    def update(**fields):
        state.update(fields, updated=time.time(), free_gib=round(shutil.disk_usage(ROOT).free/2**30,1))
        desk.save(folder/'session.json', state)
        desk.save(CURRENT, state)
    def advise(event):
        try:
            if event.get('event') in ('轮次完成','冻结成绩下降') and 'outcomes' in event:
                advice = desk.desk_assistant.round_report(desk.KEY, event)
            else:
                advice = desk.desk_assistant.advise(desk.KEY, event, ['report'])
            result = dict(event='DeepSeek 监查',ok=True,**advice)
        except Exception as exc:
            result = dict(event='DeepSeek 连接失败',ok=False,reason=desk.desk_assistant.failure_reason(exc))
        co.note(result)
        update(last_advice=result)
        if course and course.get('ds_supervisor'):
            from .desk_supervisor import post
            post(str(event.get('event','监查')),event,result,attention=True)
    co.preparation_fault=advise if opts['ds_fault'] else None
    co.preparation_progress=lambda step:update(preparation_step=step)
    try:
        update(model=ctl.verify_checkpoint(source)['policy_version'], initial=str(source))
        co.guard()
        if opts['ds_fault'] and cold:
            advise(dict(event='小刺自博弈交接',模型=state['model'],陪练='冻结主线模型',唤醒条件='异常、可比成绩下降或真人试打候选'))
        if cold:
            from scripts.desk.room import Room
            update(phase='重开双机并入房')
            update(preparation=str(Room(co).prepare()))
        if weapon!=desk.MIRROR:
            co.operate(desk.MIRROR,weapon,False)
        for number in range(1,opts['rounds']+1):
            co.guard()
            if getattr(co,'boundary_stop',None) and (reason:=co.boundary_stop()):
                update(boundary_stop=reason)
                break
            try:reusable=ready(co, folder/f'round_{number}_ready')
            except InterruptedError:raise
            except RuntimeError as exc:
                if not any(s in str(exc) for s in ('game_environment_probe_invalid_pair',
                        '本机房主和陪练角色未互相确认','game_environment_probe_room_pair_mismatch',
                        '角色、玛莉卡的发辫或盈满之壶的开关状态不符','盈满之壶开关状态未确认')):raise
                from scripts.desk.room import Room
                co.guard();ctl.assert_no_local_controller();ctl.authenticated_peer()
                if opts['ds_fault']:advise(dict(event='局间掉线，双端重开后重新入房',round=number,reason=str(exc)))
                update(phase='故障恢复 · 重开双机')
                update(recovery_preparation=str(Room(co).prepare()))
                if weapon!=desk.MIRROR:co.operate(desk.MIRROR,weapon,False)
                reusable=ready(co,folder/f'round_{number}_rejoined')
            if not reusable and (desk.LOCAL/'host_empty_boiled_crab.png').is_file():
                from scripts.desk.room import Room
                room=Room(co)
                if room.check_host_reset_stock():
                    update(phase='房主复位道具补给',recovery_preparation=str(room.prepare(restock=True)))
                    if weapon!=desk.MIRROR:co.operate(desk.MIRROR,weapon,False)
                    ready(co,folder/f'round_{number}_restocked')
                    empty=room.check_host_reset_stock()
                    if empty:
                        update(reset_supply_evidence=empty)
                        raise RuntimeError('房主随身煮熟螃蟹为 0，传送赐福后仍未回补')
            if shutil.disk_usage(ROOT).free < MIN_FREE_GIB*2**30:
                raise RuntimeError('D盘空间低于训练预留值')
            if getattr(co,'boundary_stop',None) and (reason:=co.boundary_stop()):
                update(boundary_stop=reason)
                break
            prefix = f'spacing328_{session}_r{number:03}'
            chain = ROOT/'runs/jobs'/(prefix+'_chain')
            rotation=previous or latest
            opponent=desk_mirror.select(rotation,source,assets,duel.export_bundle)
            paired=course.get('paired_sampling') is True
            if paired:
                checked=ctl.verify_checkpoint(source)
                hp=course['expected_max_hp']
                name=f"p{checked['policy_version']}_{checked['manifest_sha256'][:12]}_{hp[0]}"
                paired_bundle=duel.export_bundle(source,desk_mirror.SELFPLAY.parent/'paired'/name,
                                                  assets/'bundle.json',paired_hp=hp)
                opponent.pop('training_alternate',None)
                opponent['paired_training']=dict(version=checked['policy_version'],bundle=str(paired_bundle))
            bundle=Path(opponent['opponent_bundle'])
            name=f"冻结主线 v{opponent['opponent_version']}"
            if paired:
                name+=f" · 同版双侧训练 v{checked['policy_version']}"
            elif opponent.get('frozen_pool'):
                name+=f" · 训练交替 v{opponent['training_alternate']['version']}"
            block=opponent.get('frozen_block')
            if block:
                name+=f" · 第 {block['age']}/{block['limit']} 轮"
                if block['triggered_by']:name+=' · 互刺后换陪练'
            update(round=number,restart_used=False,collection_retry=None,model=ctl.verify_checkpoint(source)['policy_version'],opponent_version=opponent['opponent_version'],
                   opponent_sha=opponent['opponent_sha'],opponent_name=name,
                   matchup_mode='selfplay',opponent_binding=opponent,trial_video_prefix=None)
            binding = dict(ledger,main_checkpoint=str(source),clone_bundle=str(bundle),
                           remaining_updates={'main_clone':1})
            current_plan = dict(plan,configuration=str(learner_configuration(source,assets)))
            if 'roll_timing_configuration' in current_plan:
                current_plan['roll_timing_configuration']=learner_roll_configuration(
                    source,current_plan['roll_timing_configuration'])
            _, _, args = duel.phase_command(current_plan,binding,'main_clone',ledger['cycle'],7200)
            args.extend(round_training_args(course, opponent['mirror_round']))
            args[0] = desk.PYTHON
            args[args.index('--prefix')+1] = prefix
            args[args.index('--seed')+1] = str((int(session[4:12],16)+number)%(2**31-1))
            update(phase='准备开局',round=number,chain=str(chain),games=0,exam_target=6)
            def launch_round(command):
                with (folder/f'round_{number}.log').open('a',encoding='utf8') as log:
                    env = dict(os.environ,PVPBOT_DESK_NOTIFICATIONS='managed')
                    env.pop('PVPBOT_TRAINING_ALTERNATE_FROZEN_BUNDLE',None)
                    alternate = opponent.get('training_alternate') or course.get('training_opponent_pairs',{}).get(str(opponent['mirror_round']))
                    if paired:
                        env['PVPBOT_TRAINING_ALTERNATE_FROZEN_BUNDLE'] = str(paired_bundle)
                    elif alternate:
                        extra = desk_mirror.frozen_model(Path(alternate['bundle']),expected_sha=alternate['sha'])
                        if extra['opponent_version'] != alternate['version'] or extra['opponent_sha'] == opponent['opponent_sha']:
                            raise ValueError('本轮两名冻结陪练的身份不符')
                        env['PVPBOT_TRAINING_ALTERNATE_FROZEN_BUNDLE'] = extra['opponent_bundle']
                    env['PVPBOT2_TRAINER_PRIORITY']=current_plan.get('trainer_process_priority','normal')
                    if course and 'training_start_distances_m' in course:
                        import json
                        from .episode_openings import validate
                        env['PVPBOT_TRAINING_START_DISTANCES_M'] = json.dumps(validate(course['training_start_distances_m']))
                    p = subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                                         env=env,creationflags=subprocess.CREATE_NO_WINDOW)
                    seen_faults=set()
                    try:
                        while p.poll() is None:
                            if co.cancel.is_set():
                                (ROOT/'runs/STOP').touch(exist_ok=True)
                            if shutil.disk_usage(ROOT).free < MIN_FREE_GIB*2**30 and chain.is_dir():
                                (chain/'PAUSED.json').touch(exist_ok=True)
                            progress = chain/'progress.json'
                            if progress.exists():
                                try:
                                    record=desk.read(progress)
                                    update(**live_fields(record,state))
                                    reason=record.get('last_retry_reason')
                                    if opts['ds_fault'] and reason and reason not in seen_faults:
                                        seen_faults.add(reason)
                                        advise(dict(event='双机训练器正在恢复',round=number,reason=str(reason)[:250]))
                                except (OSError,ValueError):
                                    pass
                            time.sleep(2)
                    finally:
                        if p.poll() is None:
                            (ROOT/'runs/STOP').touch(exist_ok=True)
                            p.wait()
                    return p.returncode
            rc=launch_round(args)
            co.guard()
            completion = desk.read(chain/'completion.json') if (chain/'completion.json').exists() else {}
            deadline_samples=missed_input_deadlines(completion,source)
            if deadline_samples is not None and '--steps-per-batch' in args:
                co.guard()
                run_path=Path(completion['current_run'])
                ctl.assert_no_local_controller(Path(completion['current_job']))
                ctl.assert_local_release(run_path)
                ctl.authenticated_peer(run_path)
                try:
                    ready(co,folder/f'round_{number}_timing_recheck')
                except RuntimeError as exc:
                    if not any(tag in str(exc) for tag in ('game_environment_probe_invalid_pair','本机房主和陪练角色未互相确认',
                            'game_environment_probe_room_pair_mismatch','角色、玛莉卡的发辫或盈满之壶的开关状态不符','盈满之壶开关状态未确认')):
                        raise
                else:
                    original_chain=chain
                    prefix += '_short'
                    chain=ROOT/'runs/jobs'/(prefix+'_chain')
                    if chain.exists():
                        raise RuntimeError('短批次已启动过，须核对现有收据')
                    args[args.index('--prefix')+1]=prefix
                    args[args.index('--steps-per-batch')+1]='4096'
                    retry=dict(原训练链=str(original_chain),原目标步数=8192,本次目标步数=4096,
                               三次中断前的步数=deadline_samples,源模型=str(source),陪练指纹=opponent['opponent_sha'])
                    desk.save(original_chain/'short_collection_retry.json',retry)
                    update(phase='保持双方模型，重采较短批次',chain=str(chain),games=0,collection_retry=retry)
                    if opts['ds_fault']:
                        advise(dict(event='三次错过决策时限，双端复核后以原策略开新局',**retry))
                    co.guard()
                    rc=launch_round(args)
                    co.guard()
                    completion=desk.read(chain/'completion.json') if (chain/'completion.json').exists() else {}
            if can_reenter(completion) and not state.get('restart_used'):
                from scripts.desk.room import Room
                run_path=Path(completion['current_run'])
                ctl.assert_no_local_controller(Path(completion['current_job']))
                ctl.assert_local_release(run_path)
                ctl.authenticated_peer(run_path)
                room=Room(co)
                restock=False
                summary=desk.read(run_path/'run_summary.json') if (run_path/'run_summary.json').is_file() else {}
                stop_detail=summary.get('last_stop_reason') or summary.get('error') or ''
                if ('E+3' in stop_detail and 'confirmed_invalid_use_50050' in stop_detail
                        and (desk.LOCAL/'host_empty_boiled_crab.png').is_file()):
                    empty=room.check_host_reset_stock()
                    if empty:
                        update(reset_supply_evidence=empty)
                        restock=True
                if ('Partner maintenance_reset_failed' in stop_detail and 'E+3' in stop_detail
                        and 'confirmed_invalid_use_50050' in stop_detail):
                    try:
                        empty=room.check_peer_reset_stock()
                    except InterruptedError:
                        raise
                    except (OSError,RuntimeError) as exc:
                        co.guard()
                        co.note(dict(event='未能读取陪练道具余量',reason=str(exc)[:200]))
                        empty=None
                    if empty:
                        update(reset_supply_evidence=empty)
                        restock=True
                same_room=False
                if (not restock and co.expected_max_hp and completion.get('reason')=='RuntimeError:three_environment_retries_without_PPO_progress'
                        and not completion.get('pending_evaluation')):
                    # Recheck both machines before discarding a healthy shared world and Rune Arc.
                    update(phase='故障恢复 · 核验原房间',restart_used=True)
                    try:
                        same_room=ready(co,folder/f'round_{number}_in_room')
                    except RuntimeError as exc:
                        if not any(tag in str(exc) for tag in ('game_environment_probe_invalid_pair',
                                '本机房主和陪练角色未互相确认','game_environment_probe_room_pair_mismatch',
                                '角色、玛莉卡的发辫或盈满之壶的开关状态不符','盈满之壶开关状态未确认')):
                            raise
                    if same_room:
                        update(phase='双机已核验 · 原房间重新采样',recovery_preparation=str(folder/f'round_{number}_in_room'))
                        if opts['ds_fault']:
                            advise(dict(event='双端已释放，原房间、道具和血量均已复核，从新局重试本轮',reason=completion['reason']))
                if not same_room:
                    update(phase='故障恢复 · 重开双机',restart_used=True)
                    if opts['ds_fault']:
                        advise(dict(event='双端已释放，准备重新入房并恢复本轮',reason=completion['reason'][:250]))
                    update(recovery_preparation=str(room.prepare(restock=True) if restock else room.prepare()))
                    if weapon!=desk.MIRROR:co.operate(desk.MIRROR,weapon,False)
                    ready(co,folder/f'round_{number}_recovered')
                if restock and (desk.LOCAL/'host_empty_boiled_crab.png').is_file():
                    empty=room.check_host_reset_stock()
                    if empty:
                        update(reset_supply_evidence=empty)
                        raise RuntimeError('房主随身煮熟螃蟹为 0，传送赐福后仍未回补')
                pending=completion.get('pending_evaluation')
                if pending:
                    desk.save(chain/'exam_reentry.json',dict(prepared=state['recovery_preparation'],
                             source=pending['source'],total_faults=completion['total_faults'],fresh_pair=True))
                rc=launch_round([*args,'--resume-chain','--resume-stopped'])
                co.guard()
                completion=desk.read(chain/'completion.json')
            if rc or completion.get('status')!='completed_all_segments' or completion.get('completed_batches')!=1:
                stopped=(completion.get('pending_attempt') or {}).get('user_reason')
                if stopped in ('worker_user_stop','runs/STOP'):
                    raise InterruptedError(f'双机已按停止指令中止。停止来源 {stopped}。恢复记录位于 {chain}')
                tail=(folder/f'round_{number}.log').read_text(encoding='utf8',errors='replace').strip().splitlines()
                raise RuntimeError(str(completion.get('reason') or (tail[-1][:250] if tail else '训练器未结算，请查看本轮启动日志')))
            target = Path(completion['latest_recoverable_candidate'])
            after_update=ctl.verify_checkpoint(target)
            before_update=ctl.verify_checkpoint(source)
            model = after_update['policy_version']
            if model != before_update['policy_version']+1:
                raise RuntimeError('检查点版本没有按一次 PPO 更新递增')
            result = collect_exam(completion,model)
            if result['opponent_sha']!=opponent['opponent_sha']:
                raise ValueError('六场对局实际运行的陪练与选定模型不一致')
            result.update(checkpoint=str(target),chain=str(chain),opponent_weapon=weapon,**opponent)
            from .desk_metrics import training_throughput
            result['throughput']=training_throughput(completion,model)
            if paired and not ((result['throughput'] or {}).get('training_pair') or {}).get('paired'):
                raise ValueError('本轮缺少双侧更新证明，暂不接替主线')
            fresh_baseline=before_exam(completion)
            baseline=fresh_baseline or previous
            from scripts.desk.tactical_review import check_selfplay
            try:
                nominee=check_selfplay(result,course,opts['ds_fault'] or opts['ds_round'],fresh_baseline,update)
            except InterruptedError:
                raise
            except (OSError,ValueError,RuntimeError,KeyError,IndexError,AssertionError) as error:
                nominee=None
                result['tactical_review_error']=str(error)[:250] or type(error).__name__
                if opts['ds_fault']:
                    advise(dict(event='实战抽查未完成，保留原始记录',version=model,reason=result['tactical_review_error']))
            from scripts.desk.spacing_watch import settle
            watch=settle(result,completion,course)
            if watch and watch['change_peer']:
                nominee=None
            alarm = bool(baseline and declining(baseline,result))
            alert = result.get('spacing_watch_error') or (watch and watch['change_peer'])
            desk.save(LATEST,result)
            desk.save(weapon_latest,result)
            source,previous = target,result
            state['results'].append(result)
            update(phase='本轮结算',completed=number,model=model,games=result['games'],trial_video_prefix=None,
                   opponent_version=opponent['opponent_version'],spacing_watch=watch,
                   spacing_watch_error=result.get('spacing_watch_error'))
            if opts['ds_round'] or (opts['ds_fault'] and (alarm or alert)):
                message=dict(event='冻结成绩下降' if alarm else '轮次完成',round=number,
                            mirror_round=result.get('mirror_round'), opponent=opponent['opponent_version'],
                            model=model, outcomes=result['outcomes'],
                            场均净削血占各自开局血量的比例=result.get('mean_opening_hp_fraction_net'),
                            原始伤害点数差=result['mean_raw_hp'],
                            上次可比胜率=baseline['win_rate'] if baseline and baseline['protocol']==result['protocol'] else None)
                if watch:
                    message['贴脸互刺监视']=watch
                if result.get('spacing_watch_error'):
                    message['互刺监视缺失']=result['spacing_watch_error']
                pair=(result.get('throughput') or {}).get('training_pair')
                if pair and pair.get('paired'):
                    message['同版双侧实战采样及实际更新']=pair
                elif pair:
                    message['原生训练实际陪练与场次']=[{k:r[k] for k in ('version','steps','outcomes')}
                                                for r in pair['opponents']]
                from .desk_supervisor import round_focus_evidence
                evidence = round_focus_evidence(result)
                if evidence:
                    message['冻结实战动作'] = evidence
                advise(message)
            interval=getattr(co,'outcome_archive_interval',0)
            if interval and (number-1)%interval==0 and not paired and not co.boundary_stop():
                from scripts.desk.experience_archive import scheduled
                co.guard()
                try:
                    update(phase='归档双侧实战经验')
                    evidence=scheduled(co,completion,folder/'exchanges')
                    update(outcome_archive=evidence,outcome_archive_error=None)
                except InterruptedError:
                    raise
                except (OSError,ValueError,KeyError,RuntimeError,subprocess.SubprocessError) as exc:
                    # Offline feature export never selects a policy. On failure
                    # preserve the reason and leave the closed PPO result alone.
                    desk.save(folder/f'round_{number}_exchange_error.json',dict(error=str(exc)[:300]))
                    update(outcome_archive=None,outcome_archive_error=str(exc)[:300])
                co.guard()
            if not result.get('tactical_review_error') and not result.get('spacing_watch_error'):
                compact(completion)
            from scripts.desk.retain import sweep
            update(retention=sweep())
            if nominee and getattr(co,'archive_nominees',False):
                entry=folder/'nominations'/f"v{nominee['version']}.json"
                desk.save(entry,nominee)
                update(archived_nomination=str(entry))
                if opts['ds_round'] or opts['ds_fault']:
                    advise(dict(event='已留存双重冻结复测候选，机械训练按时限继续',
                                版本=nominee['version'],打法=nominee.get('tactics')))
                nominee=None
            if nominee:
                desk.save(HUMAN_TRIAL,nominee)
                update(human_trial=nominee['version'])
                if opts['ds_fault'] or opts['ds_round']:
                    advise(dict(event='已冻结真人试打候选',版本=nominee['version'],打法=nominee.get('tactics'),
                                考试=[(e['opponent_version'],e['outcomes']) for e in nominee['exams']]))
                break
            if number<opts['rounds'] and opts['mirror_selfplay'] and course.get('learner_search'):
                from scripts.desk.search_learners import next_source
                selected=next_source(co,state,result)
                if selected is not None:
                    if selected!=source:
                        source,previous,latest=selected,{},result
                    search=desk.read(search_file)
                    label='我方探索分支' if search['stage']=='training' else '我方'
                    update(initial=str(source),model=ctl.verify_checkpoint(source)['policy_version'],
                           policy_label=label,protected_model=desk.read(
                               Path(search['protected'])/'manifest.json')['manifest']['policy_version'],
                           compare_at_round=search.get('compare_at_round'))
        update(phase='等待真人试打' if state.get('human_trial') else '已完成',ended=time.time())
        ctl.old.update_state(training_desk_session=str(folder/'session.json'),
            training_desk_latest_exam=str(LATEST),training_desk_model=state['model'],
            training_desk_opponent_weapon=weapon)
        if opts['push_done'] and (not opts['mirror_selfplay'] or state.get('human_trial') or state.get('boundary_stop')):
            update(notification=push('PVPBOT 训练完成',f"完成 {state['completed']} 轮，主线 v{state['model']}。"))
        return state
    except Exception as exc:
        stopped = isinstance(exc,InterruptedError) or bool(ctl.stop_reason(ROOT))
        update(phase='已停止' if stopped else '训练异常',error=str(exc),ended=time.time())
        if not stopped and opts['ds_fault']:
            advise(dict(event='训练异常',round=state['round'],reason=str(exc)[:250]))
        if not stopped and opts['push_fault']:
            update(notification=push('PVPBOT 训练异常',str(exc)[:250]))
        raise


def missed_input_deadlines(record, source):
    """Offer one shorter new batch after three late samples with no policy update."""
    fixed=record.get('fixed') or {}
    attempts=record.get('attempts') or []
    if (record.get('status')!='needs_user' or record.get('reason')!='RuntimeError:three_environment_retries_without_PPO_progress'
            or record.get('active_attempt') is not None or record.get('pending_attempt') or record.get('pending_evaluation')
            or record.get('unaccounted_completed_batches') or record.get('completed_batches')!=0
            or record.get('consecutive_environment_faults')!=3 or fixed.get('steps_per_batch')!=8192
            or Path(fixed.get('source_initial',''))!=source or len(attempts)<3):
        return None
    counts=[]
    for attempt in attempts[-3:]:
        if attempt.get('status')!='sampling_interrupted' or attempt.get('completed_batches')!=0:
            return None
        path=Path(attempt['run'])/'run_summary.json'
        if not path.is_file():
            return None
        summary=desk.read(path)
        batches=summary.get('training_batches') or []
        if (summary.get('last_stop_reason')!='action_outside_observed_interval' or len(batches)!=1
                or batches[0].get('stop_reason')!='action_outside_observed_interval'
                or (batches[0].get('rollout') or {}).get('optimizer_completed') is not False):
            return None
        counts.append(batches[0]['sampled_steps'])
    return counts


def can_reenter(record):
    reason=str(record.get('reason') or '').lower()
    environmental_limit=(reason=='runtimeerror:three_environment_retries_without_ppo_progress'
                         and record.get('consecutive_environment_faults')==3 and record.get('completed_batches')==0
                         and not record.get('pending_evaluation'))
    return (record.get('status')=='needs_user' and record.get('current_run') and record.get('current_job')
            and record.get('active_attempt') is None and not record.get('pending_attempt')
            and not record.get('unaccounted_completed_batches')
            and not any(tag in reason for tag in ('user_stop','runs/stop','checkpoint','optimizer','nonfinite'))
            and (environmental_limit or any(tag in reason for tag in ('pair_not_ready','room','local_pair_invalid','game process',
                                              'invalid_pair','repeated_reset_item_reentry_required'))))


def collect_exam(completion, model):
    from .desk_metrics import panels
    for item in reversed(completion.get('evaluation_attempts',[])+completion['attempts']):
        run = Path(item['run'])
        for file in sorted((run/'evaluations').glob('*.json')):
            exam = desk.read(file)
            if exam['policy_version']!=model or not (exam['label']=='frozen' or exam['label'].startswith('after_batch_')):
                continue
            for row in panels(exam,desk.read(run/'configuration.json'),'main'):
                if row['games']==6 and exam['results'][0]['seed']==744194:
                    return dict(row,exam=str(file))
    raise RuntimeError('找不到对应版本的六场冻结考卷')


def before_exam(completion):
    from .desk_metrics import panels
    for item in completion['attempts']:
        run=Path(item['run'])
        path=run/'evaluations/before_training.json'
        if path.exists():
            exam=desk.read(path)
            if exam['results'][0].get('seed')!=744194:continue
            config=desk.read(run/'configuration.json')
            row=next(panels(exam,config,'main'),None)
            if row:return dict(row,exam=str(path),opponent_sha=row.get('opponent_sha') or config['frozen_model_opponent']['manifest_sha256'])
    return None


def reusable_exam(previous,assets,bundle=None):
    from scripts.train_live import source_manifest
    from hashlib import sha256
    if not previous.get('exam'):return False
    exam=Path(previous['exam'])
    try:
        frozen=desk.read(exam)
        cfg=desk.read(exam.parent.parent/'configuration.json')
    except (OSError,ValueError):return False
    return (frozen.get('policy_version')==previous.get('version')
            and previous.get('games')==6 and cfg.get('code_sha256')==source_manifest(ROOT)
            and cfg.get('frozen_model_opponent')==desk.read(bundle or assets/'bundle.json')
            and cfg['full_tactics_configuration']['sha256']==sha256(learner_configuration(previous['checkpoint'],assets).read_bytes()).hexdigest())


@lru_cache(maxsize=32)
def policy_version(manifest):
    return desk.read(manifest)['manifest']['policy_version']


def live_fields(progress,state):
    current = progress.get('current_run')
    if not current:
        return dict(phase='准备开局')
    run = Path(current)
    models = sorted((run/'candidates').glob('*/manifest.json'))
    model = policy_version(models[-1]) if models else state['model']
    initial = progress['fixed']['source_initial']
    base = policy_version(Path(initial)/'manifest.json')
    filename = run/'episodes.jsonl'
    completed = []
    if filename.exists():
        import json
        with filename.open(encoding='utf8') as stream:
            for line in stream:
                if line.endswith('\n'):
                    completed.append(json.loads(line))
    new_model = model>base or '_fixed_' in run.name
    baseline = not progress['fixed']['skip_initial_evaluation'] and not progress.get('initial_evaluation_complete') and not new_model
    n = sum(row['policy_version']==model for row in completed)
    exam = new_model or (baseline and n<6)
    fields=dict(phase='冻结测试' if exam else '正在训练',
                games=min(6,n) if exam else max(0,n-(6 if baseline else 0)),model=model,live_run=str(run))
    pair_file=run/'frozen_pair_status.json'
    if pair_file.is_file():
        pair=desk.read(pair_file)
        primary=state['opponent_binding']['opponent_version']
        peer=pair['opponent'] if not exam and pair['mode']=='training' and pair['learner']==model else primary
        fields.update(opponent_version=peer,opponent_name=f'本局冻结 v{peer} · 固定考卷 v{primary}')
        if state['opponent_binding'].get('paired_training') and not exam:
            fields.update(opponent_name=f'同版双侧 v{peer} · 考卷 v{primary}',
                host_steps=sum(r['steps'] for r in completed if r.get('peer_rollout')),
                peer_steps=sum(r['peer_rollout']['count'] for r in completed if r.get('peer_rollout')))
    return fields


def compact(completion):
    """Drop closed successful training traces while preserving paired release receipts."""
    from scripts.desk.retain import wall_review_pending, learner_exam_runs
    for item in completion['attempts']:
        run = Path(item['run']).resolve(strict=True)
        if (run.parent != (ROOT/'runs/live').resolve() or
                (not run.name.startswith('spacing328_desk') and not any(p==run for _,p in learner_exam_runs()))
                or item.get('fault') or item.get('status')!='stopped_after_bounded_run'):
            continue
        receipt=run/'desk_retention.json'
        if receipt.exists():continue
        if wall_review_pending(run):
            desk.save(run/'wall_retention_deferred.json',dict(run=run.name,reason='wall_review_pending'))
            continue
        desk.legacy().assert_local_release(run)
        samples = run/'learner/samples.jsonl'
        if samples.resolve(strict=True)!=samples:raise ValueError('采样文件不在原始运行目录')
        original=samples.stat().st_size
        with samples.open('rb') as f:
            f.seek(max(0,samples.stat().st_size-150000))
            last = f.read().splitlines()[-1]+b'\n'
        tmp = samples.with_name('release_only.tmp')
        tmp.write_bytes(last)
        os.replace(tmp,samples)
        removed = {'learner/samples.jsonl (保留释放行)':original-len(last)}
        for name in ('events.jsonl','transitions.jsonl','learner/execution_samples.jsonl',
                     'learner/hp_micro_samples.jsonl','learner/input_events.jsonl','diagnostics/rollout.npz',
                     'diagnostics/first_complete_rollout/rollout.npz'):
            path = run/name
            if path.is_file():
                if path.resolve(strict=True)!=path:raise ValueError('清理路径不在原始运行目录')
                removed[name] = path.stat().st_size
                path.unlink()
        desk.save(receipt,dict(removed=removed,release_verified=True))
