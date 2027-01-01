"""Download and hash-verify a stopped partner's human recording, without input IO."""
from pathlib import Path
import argparse, hashlib, json, sys, tempfile, time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'runs/analysis/full_tactics_001/spacing163')]


def collect_large_review(peer, rid, destination):
    from pvpbot.remote.client import rpc, push_file, pull_file
    script='scripts/export_human_video.py'
    push_file(ROOT,peer.host,peer.config,ROOT/script)
    process=rpc(peer.host,peer.config,'start_process',dict(script=script,args=['--run-id',rid],
                operation_id=rid+'_human_video',control_lease_ttl_s=0),timeout_s=5)
    deadline=time.monotonic()+180
    while True:
        status=rpc(peer.host,peer.config,'processes',dict(process_id=process['process_id']),timeout_s=5)['processes'][0]
        if not status['running']:break
        if time.monotonic()>deadline:raise TimeoutError('video export did not finish')
        time.sleep(.5)
    if status['exit_code']!=0:raise RuntimeError('video export failed: '+process['log_path'])
    prefix=f'runs/evidence_exports/{rid}_human_video/'
    with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
        tmp=Path(folder)
        manifest=json.loads(pull_file(ROOT,peer.host,peer.config,prefix+'manifest.json',tmp/'manifest.json').read_bytes())
        if manifest['run_id']!=rid:raise ValueError('wrong video run')
        total=hashlib.sha256()
        merged=tmp/'review.mp4'
        with merged.open('xb') as out:
            for i,part in enumerate(manifest['parts']):
                name=f'part{i:03d}.bin'
                if part['name']!=name:raise ValueError('unexpected video part')
                segment=pull_file(ROOT,peer.host,peer.config,prefix+name,tmp/'part.bin').read_bytes()
                if len(segment)!=part['bytes'] or hashlib.sha256(segment).hexdigest()!=part['sha256']:
                    raise ValueError('video part mismatch')
                total.update(segment)
                out.write(segment)
        if total.hexdigest()!=manifest['source_sha256'] or merged.stat().st_size!=manifest['source_bytes']:
            raise ValueError('video archive mismatch')
        merged.replace(destination)
        (tmp/'manifest.json').replace(destination.with_suffix('.manifest.json'))


def main():
    from pvpbot2.partner import Partner
    from pvpbot.remote.client import rpc,push_file,pull_file
    from scripts.export_run_evidence import safe_unpack
    import run_long265 as ctl
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args()
    run=a.run.resolve();summary=json.loads((run/'run_summary.json').read_text(encoding='utf-8'))
    ctl.assert_no_local_controller();ctl.assert_local_release(run)
    release=ctl.authenticated_peer(run)
    peer=Partner(ROOT,'human335_collect');rid=summary['run_id'];export=run.name+'_human'
    destination=run/'human_partner';archive_dir=run/'human_archive'
    receipt=archive_dir/'process.json'
    # An interrupted final status publication can leave a single failed export
    # receipt. Keep it intact. A new, verified result must have its own RPC id.
    final_proof=(release.get('clean_lease_exit_verified') is True
                 and release.get('stale_status_phase')=='stopping'
                 and release.get('phase')=='stopped' and release.get('run_id')==rid
                 and release.get('peer_processes_quiet') is True
                 and release.get('os_keys')==[] and release.get('maintenance_disabled') is True
                 and release.get('runtime')==dict(enabled=False,held=[],pending={})
                 and bool(release.get('release_evidence_sha256')))
    if final_proof and receipt.is_file():
        if (destination.exists() or archive_dir.resolve()!=archive_dir or receipt.resolve()!=receipt
                or list(archive_dir.iterdir())!=[receipt]):
            raise RuntimeError('partial collection already present, preserve for inspection')
        old=json.loads(receipt.read_text(encoding='utf8'))
        previous,=rpc(peer.host,peer.config,'processes',dict(process_id=old['process_id']),timeout_s=5)['processes']
        if (previous.get('process_id')!=old['process_id'] or previous.get('running') is not False
                or previous.get('exit_code') in (None,0) or previous.get('operation_id')!=export
                or previous.get('script','').replace(chr(92),'/')!='scripts/export_run_evidence.py'
                or previous.get('args')!=['--run-id',rid,'--export-name',export]):
            raise RuntimeError('no matching failed export for this released worker')
        receipt=archive_dir/'process_verified_final.json'
    else:
        archive_dir.mkdir(exist_ok=False)
    push_file(ROOT,peer.host,peer.config,ROOT/'scripts/export_run_evidence.py')
    op=export if not release.get('idle_recheck') else export+'_'+release['idle_recheck']['token'][:8]
    if final_proof:
        op=export+'_final_'+release['release_evidence_sha256'][:12]
    process=rpc(peer.host,peer.config,'start_process',dict(script='scripts/export_run_evidence.py',
        args=['--run-id',rid,'--export-name',export],operation_id=op,control_lease_ttl_s=0),timeout_s=5)
    with receipt.open('x',encoding='utf-8') as out:
        json.dump(process,out,indent=2)
    deadline=time.monotonic()+120
    while True:
        status=rpc(peer.host,peer.config,'processes',dict(process_id=process['process_id']),timeout_s=3)['processes'][0]
        if not status['running']:break
        if time.monotonic()>deadline:raise TimeoutError('bounded read-only export timed out')
        time.sleep(.5)
    if status['exit_code']!=0:
        raise RuntimeError(rpc(peer.host,peer.config,'tail_file',dict(path=process['log_path'],bytes=4000),timeout_s=5)['text'])
    for name in ('manifest.json','evidence.zip'):
        pull_file(ROOT,peer.host,peer.config,f'runs/evidence_exports/{export}/{name}',archive_dir/name)
    manifest=json.loads((archive_dir/'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('run_id')!=rid:
        raise ValueError('wrong collection run')
    if final_proof and manifest['closed_status'].get('release_evidence_sha256')!=release['release_evidence_sha256']:
        raise RuntimeError('worker result differs from the authenticated release evidence')
    safe_unpack(archive_dir/'evidence.zip',manifest,destination)
    if not (destination/'human_inputs.jsonl').is_file():raise RuntimeError('human input journal missing')
    # Original full video stays on partner too. Copy when within existing RPC bounds.
    listing=rpc(peer.host,peer.config,'list',dict(path=f'runs/{rid}/partner',recursive=False),timeout_s=5)
    videos=[]
    for row in listing['entries']:
        if not row['is_dir'] and Path(row['path']).suffix.lower() in ('.mp4','.avi'):
            copied=False
            if row['size'] < 64*1024*1024:
                pull_file(ROOT,peer.host,peer.config,row['path'],destination/Path(row['path']).name);copied=True
            elif Path(row['path']).name=='review.mp4':
                collect_large_review(peer,rid,destination/'review.mp4');copied=True
            videos.append(dict(**row,copied_to_local=copied))
    report=dict(run_id=rid,paired_release=release,video=videos,raw_data_verified=True)
    (destination/'collection.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':main()
