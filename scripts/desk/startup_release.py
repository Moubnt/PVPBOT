"""Recheck both release reports and live keys when the peer never acquired input."""
import base64
import hashlib
import json
import time
import uuid

STARTUP_ERROR="RuntimeError('invalid initial control lease: lease_file_temporarily_unreadable')"
COORDINATOR_ERROR='ExternalInterruption: RuntimeError("Partner '+STARTUP_ERROR+'")'

def unowned(row,rid):
    state=row.get('runtime')or{}
    return (row.get('run_id')==rid and row.get('phase')=='startup_failed'
        and row.get('error')==row.get('worker_exit_error')==STARTUP_ERROR
        and row.get('os_keys_verified') is False and row.get('os_keys')==[]
        and row.get('maintenance_disabled') is True and row.get('inputs_disabled') is True
        and state.get('enabled') is False and state.get('held')==[] and state.get('pending')=={}
        and not row.get('status_publication_error'))

def confirm(root,peer,call,rid,row,result,process,status_hash,previous_run):
    from pvpbot.remote.protocol import load_link_config
    from pvpbot.remote.client import push_file
    sm=json.loads((previous_run/'run_summary.json').read_bytes())
    if not (sm.get('run_id')==rid and sm.get('error')==COORDINATOR_ERROR and not sm.get('training_batches')
        and not sm.get('last_stop_reason') and not sm.get('resource_stop')
        and sm.get('status')=='failed_or_interrupted'
        and (previous_run/'transitions.jsonl').stat().st_size==0
        and unowned(row,rid) and process.get('operation_id')==rid+'-partner'
        and process.get('stop_mode')=='lease_revoked_error_exit' and process.get('exit_code')==1
        and process.get('running') is False and process.get('forced') is False):
        raise RuntimeError('not an unowned startup failure')
    def verified(path):
        payload=call('read_file',dict(path=path))
        body=base64.b64decode(payload['content_b64'])
        if hashlib.sha256(body).hexdigest()!=payload['sha256'].lower():
            raise RuntimeError('invalid startup evidence')
        return json.loads(body)
    if not unowned(verified(f'runs/{rid}/partner/result.json'),rid):
        raise RuntimeError('startup final report mismatch')
    token=uuid.uuid4().hex
    script='scripts/probe_practice_idle.py'
    sent=push_file(root,peer['host'],load_link_config(root),root/script)
    if sent['sha256'].lower()!=hashlib.sha256((root/script).read_bytes()).hexdigest():
        raise RuntimeError('idle probe hash mismatch')
    task=call('start_process',dict(script=script,args=[token,rid],operation_id=token,control_lease_ttl_s=0))
    end=time.monotonic()+12
    while True:
        job,=call('processes',dict(process_id=task['process_id']))['processes']
        if not job['running']:break
        if time.monotonic()>=end:raise TimeoutError('no idle probe response')
        time.sleep(.2)
    if job.get('exit_code')!=0:raise RuntimeError('idle probe did not confirm release')
    proof=verified(f'runs/practice_idle/{token}.json')
    if not (proof.get('token')==token and proof.get('run_id')==rid and proof.get('status_sha256')==status_hash
            and proof.get('os_keys')==[] and proof.get('quiet_seconds',0)>=.4):
        raise RuntimeError('no verified idle interval')
    return dict(result,run_id=rid,phase='startup_failed',runtime={k:row['runtime'][k]for k in ('enabled','held','pending')},
        os_keys=[],maintenance_disabled=True,idle_recheck=proof,managed_process_id=process['process_id'],
        unowned_lease_startup=True,clean_lease_exit_verified=False)
