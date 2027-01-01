"""Recover a disconnected room when the partner failed before its first game command."""
import json
from pathlib import Path
from . import training_desk as desk


def stopped_startup(co,prior,latest):
    """Find the last actual duel after an explicitly resumed stop during worker startup."""
    from .desk_session import unchanged_retry_chain
    if prior.get('phase')!='已停止' or not prior.get('chain'):return None
    chain=Path(prior['chain'])
    if not (chain/'progress.json').exists():return None
    record=desk.read(chain/'progress.json')
    pending=record.get('pending_attempt') or {}
    if (record.get('status')!='needs_user' or record.get('reason')!='RuntimeError:peer_runtime_not_released'
            or pending.get('user_reason')!='worker_user_stop' or record.get('active_attempt') is not None
            or pending.get('completed_batches')!=0 or record.get('completed_batches')!=0 or record.get('pending_evaluation')
            or record.get('unaccounted_completed_batches') or not record.get('attempts')
            or prior.get('live_run')!=pending.get('run') or pending['run']!=record['current_run']
            or record['fixed'].get('source_initial')!=latest.get('checkpoint')):return None
    run=Path(pending['run'])
    summary=desk.read(run/'run_summary.json')
    if (summary.get('error')!='ExternalInterruption: user_stop' or summary.get('training_batches')!=[]
            or (run/'transitions.jsonl').stat().st_size or (run/'episodes.jsonl').exists()):return None
    events=[json.loads(line) for line in (run/'events.jsonl').read_text(encoding='utf8').splitlines()]
    if any(e['event'] not in ('D_coverage_stop_diagnostics','paired_stop_requested','partner_stop_result') for e in events):return None
    stops=[e['result']['process'] for e in events if e['event']=='partner_stop_result']
    if len(stops)!=1:return None
    co.guard();ctl=desk.legacy();ctl.assert_no_local_controller();ctl.assert_local_release(run)
    if not unchanged_retry_chain(record,latest,ctl.verify_checkpoint):return None
    previous=Path(record['attempts'][-1]['run'])
    ctl.assert_local_release(previous);ctl.authenticated_peer(previous)
    peer=desk.Peer(); rid=summary['run_id']
    rows=peer.rpc('processes',{'process_id':stops[0]['process_id']})['processes']
    if (len(rows)!=1 or rows[0]['operation_id']!=rid+'-partner' or rows[0]['script']!='scripts/game_worker.py'
            or rows[0]['running'] or rows[0]['forced'] or rows[0]['exit_code']!=1
            or rows[0]['stop_mode']!='lease_revoked_error_exit'):return None
    rel='runs/'+rid+'/partner/'
    for name in ('status','result','command'):
        path=chain/f'stopped_peer_{name}.json';peer.pull(rel+name+'.json',path);item=desk.read(path)
        if item.get('run_id')!=rid or item.get('round_id')!=0:return None
        if name=='command':
            if item.get('mode')!='stop' or item.get('command_seq')!=1:return None
        else:
            rt=item.get('runtime') or {}
            if (item.get('phase')!='startup_failed' or item.get('worker_exit_error')!="RuntimeError('invalid initial control lease: lease_revoked')"
                    or item.get('inputs_disabled') is not True or item.get('maintenance_disabled') is not True
                    or rt.get('enabled') is not False or rt.get('held')!=[] or rt.get('pending')!={}):return None
    controls={}
    for role in ('host','peer'):
        worker=desk.Worker(peer,role,'verify_idle',step=rid);v=worker.wait(25,co.guard)
        if (v.get('task')!=worker.task or v.get('inspected_run')!=rid or v.get('verified_idle') is not True
                or v.get('input_mutex_available') is not True or v.get('os_keys')!=[]):return None
        controls[role]=v
    co.guard()
    desk.save(chain/'stopped_startup_recovery.json',dict(run_id=rid,last_duel=str(previous),fresh_controls=controls,
              original_worker_exit=rows[0]['stop_mode'],original_release_acknowledged=False,source=latest['checkpoint']))
    return previous


def _released_retries(chain, record):
    """Only allow prior external interruptions with zero updates and matching release receipts."""
    for index, attempt in enumerate(record.get('attempts') or [],1):
        if (not isinstance(attempt,dict) or attempt.get('attempt')!=index
                or attempt.get('status')!='failed_or_interrupted'
                or not str(attempt.get('fault','')).startswith('ExternalInterruption:')
                or attempt.get('completed_batches')!=0 or not attempt.get('run')
                or not attempt.get('checkpoint') or not attempt.get('checkpoint_manifest_sha256')):
            return False
        receipt=chain/f'attempt{index:02}_peer_release.json'
        summary=Path(attempt['run'])/'run_summary.json'
        if not receipt.is_file() or not summary.is_file():return False
        release=desk.read(receipt)
        if (not release.get('run_id') or release['run_id']!=desk.read(summary).get('run_id')
                or release.get('authenticated_identity_root_version') is not True
                or release.get('peer_processes_quiet') is not True
                or release.get('maintenance_disabled') is not True or release.get('os_keys')!=[]
                or release.get('runtime')!=dict(enabled=False,held=[],pending={})):return False
    return True


def empty_attempt(prior, record, latest):
    pending=record.get('pending_attempt') or {}
    return (prior.get('phase')=='训练异常' and record.get('status')=='needs_user'
            and prior.get('live_run') and prior['live_run']==record.get('current_run')==pending.get('run')
            and record.get('completed_batches')==pending.get('completed_batches')==0
            and record.get('active_attempt') is None and not record.get('unaccounted_completed_batches')
            and not record.get('pending_evaluation') and not pending.get('user_reason')
            and pending.get('recovery_kind')=='healthy_environment'
            and 'FileNotFoundError' in str(record.get('reason')) and 'status.json' in str(record['reason'])
            and latest.get('checkpoint') and latest['checkpoint']==(record.get('fixed') or {}).get('source_initial')
            and (record.get('source_checkpoint') or {}).get('policy_version')==latest.get('version')
            and _released_retries(Path(prior['chain']),record))


def stopped_before_peer_ready(prior, record, latest):
    """Manual stop in the first attempt, before the peer published any game state."""
    pending=record.get('pending_attempt') or {}
    source=record.get('source_checkpoint') or {}
    return (prior.get('phase')=='已停止' and record.get('status')=='needs_user'
            and prior.get('live_run') and prior['live_run']==record.get('current_run')==pending.get('run')
            and record.get('completed_batches')==pending.get('completed_batches')==0
            and record.get('active_attempt') is None and not record.get('unaccounted_completed_batches')
            and not record.get('pending_evaluation') and record.get('attempts')==[]
            and pending.get('user_reason')=='worker_user_stop' and pending.get('candidate')
            and 'FileNotFoundError' in str(record.get('reason')) and 'status.json' in str(record['reason'])
            and latest.get('checkpoint') and latest['checkpoint']==source.get('path')==(record.get('fixed') or {}).get('source_initial')
            and source.get('policy_version')==latest.get('version'))


def recover(co, prior, latest, *, manual_start=False):
    from .desk_session import unchanged_retry_chain
    if not prior.get('chain') or prior.get('phase') not in ('训练异常','已停止'):return None
    chain=Path(prior['chain'])
    if not (chain/'progress.json').is_file():return None
    record=desk.read(chain/'progress.json')
    stopped=manual_start and stopped_before_peer_ready(prior,record,latest)
    if not stopped and not empty_attempt(prior,record,latest):return None
    run=Path(prior['live_run'])
    summary=desk.read(run/'run_summary.json')
    expected='ExternalInterruption: user_stop' if stopped else 'ExternalInterruption: local_pair_invalid'
    if (summary.get('error')!=expected or summary.get('training_batches')!=[]
            or (run/'transitions.jsonl').stat().st_size or (run/'episodes.jsonl').exists()):return None
    events=[json.loads(line) for line in (run/'events.jsonl').read_text(encoding='utf8').splitlines()]
    allowed={'D_coverage_stop_diagnostics','paired_stop_requested','partner_stop_result'}
    stops=[e['result'] for e in events if e['event']=='partner_stop_result']
    if (len(stops)!=1 or any(e['event'] not in allowed for e in events)
            or not any(e.get('reason')=='D_startup_failed' for e in events)):return None
    co.guard()
    ctl=desk.legacy()
    source=record['source_checkpoint']
    if (ctl.verify_checkpoint(Path(source['path']))!=source
            or not unchanged_retry_chain(record,latest,ctl.verify_checkpoint)):return None
    rid=summary['run_id']
    process=stops[0]['process']
    if stopped and (process.get('stop_mode')!='forced_after_grace' or process.get('forced') is not True
                    or process.get('running') is not False or stops[0].get('stop_acknowledged') is not False):return None
    ctl.assert_no_local_controller()
    for attempt in record.get('attempts') or []:
        ctl.assert_local_release(Path(attempt['run']))
    ctl.assert_local_release(run)
    peer=desk.Peer()
    rows=peer.rpc('processes',{'process_id':process['process_id']})['processes']
    if (len(rows)!=1 or rows[0]['operation_id']!=rid+'-partner' or rows[0]['running'] is not False
            or rows[0]['script']!='scripts/game_worker.py' or rows[0]['exit_code'] is None
            or rows[0]['process_id']!=process['process_id'] or rows[0]['stop_mode']!=process['stop_mode']):return None
    remote='runs/'+rid+'/partner'
    contents=peer.rpc('list',{'path':remote,'max_entries':4})
    command=remote+'/command.json'
    if contents.get('truncated') or [e['path'] for e in contents['entries']]!=[command]:return None
    local=chain/'orphan_command.json'
    peer.pull(command,local)
    if desk.read(local)!={'schema':'pvpbot2_game_command_v1','run_id':rid,'round_id':0,'command_seq':1,'mode':'stop','args':{}}:return None
    idle={}
    for role in ('host','peer'):
        worker=desk.Worker(peer,role,'verify_idle',step=rid)
        result=worker.wait(30,co.guard)
        if (result.get('task')!=worker.task or result.get('inspected_run')!=rid or result.get('os_keys')!=[]
                or result.get('verified_idle') is not True or result.get('input_mutex_available') is not True):return None
        idle[role]=result
    co.guard()
    desk.save(chain/'empty_start_recovery.json',dict(run_id=rid,source=source,original_worker_exit=rows[0]['stop_mode'],
              historical_release_acknowledged=stops[0].get('stop_acknowledged'),fresh_controls=idle,
              remote_final_command=desk.read(local),completed_batches=0))
    if stopped:
        co.note(dict(event='开局前手动停止后重新启动',phase='新启动已核验两端空闲和模型未变，重新核对房间'))
    else:
        co.note(dict(event='开局前掉线',phase='双端控制已空闲，保留原始故障并从已考模型重新核对房间'))
    return chain
