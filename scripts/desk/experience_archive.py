"""Export one released mirror run to paired outcome features, never PPO or imitation labels."""
from pathlib import Path
import re
import sys
import tempfile
import time
import subprocess

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from pvpbot2.training_desk import read,save


def crosscheck(a,b):
    host=a['samples_by_game']
    peer=b['samples_by_game']
    if not host or len(host)!=len(peer) or len({g['episode'] for g in host})!=len(peer):
        raise ValueError('missing or repeated match')
    for x,y in zip(host,peer):
        if (x['side']!=0 or y['side']!=1 or x['episode']!=y['episode'] or x['validation']!=y['validation']
                or x['hp']!=y['hp'][::-1] or x['expected']!=y['expected'][::-1]
                or any(type(view.get('terminal_verified')) is not bool for view in (x,y))):
            raise ValueError('incompatible outcome views')
        # World and client may see the final loss of HP at different times.
        # experience_data.targets already masks every truncated horizon on
        # views without a matching terminal. Keep only full observed windows
        # for those views, and do not claim the two ledgers fully reconciled.
        for view in (x,y):
            if view['terminal_verified'] and view['totals']!=view['expected']:
                raise ValueError('invalid terminal evidence')
    return sum(not view['terminal_verified'] for view in [*host,*peer])


def export_partner(rid,folder):
    from pvpbot2.partner import Partner
    from pvpbot.remote.client import rpc,push_file,pull_file
    from scripts.export_run_evidence import safe_unpack,REQUIRED
    from scripts.desk.experience_data import sha
    peer=Partner(ROOT,rid)
    export='exchanges_'+rid
    script='scripts/export_run_evidence.py'
    def call(op,**kw):
        return rpc(peer.host,peer.config,op,kw,timeout_s=15)
    push_file(ROOT,peer.host,peer.config,ROOT/script)
    if not (folder/'manifest.json').is_file():
        args=['--run-id',rid,'--export-name',export]
        for key in sorted(REQUIRED|{'opponent_private.jsonl'}):
            args+=['--file',key]
        job=call('start_process',script=script,args=args,operation_id=export,control_lease_ttl_s=0)
        for _ in range(65):
            state=call('processes',process_id=job['process_id'])['processes'][0]
            if not state['running']:break
            time.sleep(.7)
        if state.get('exit_code')!=0:raise RuntimeError('partner evidence not available')
        pull_file(ROOT,peer.host,peer.config,f'runs/evidence_exports/{export}/manifest.json',folder/'manifest.json')
    proof=read(folder/'manifest.json')
    if proof['run_id']!=rid or proof['helper_sha256']!=sha(ROOT/script):
        raise ValueError('partner run or exporter changed')
    archive=folder/'evidence.zip'
    if not archive.exists():
        pull_file(ROOT,peer.host,peer.config,f'runs/evidence_exports/{export}/evidence.zip',archive)
    with tempfile.TemporaryDirectory(dir=folder) as transient:
        where=Path(transient)/'partner'
        safe_unpack(archive,proof,where)
        from scripts.desk.experience_frozen import frozen
        frozen(ROOT/'runs/live'/folder.name,where,folder/'partner.npz')


def collect(run,base):
    from scripts.desk.experience_frozen import host, Experience,sha
    if run.resolve(strict=True).parent!=ROOT/'runs/live':
        raise ValueError('not a local live run')
    folder=base/run.name
    folder.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    summary=read(run/'run_summary.json')
    rid=summary['run_id']
    if (not re.fullmatch(r'live_[0-9]{8}T[0-9]{6}_[0-9]{6}Z',rid) or summary.get('error')
            or summary['status']!='stopped_after_bounded_run' or summary['mode']!='train'):
        raise ValueError('unsettled run')
    if not (folder/'partner.json').exists():export_partner(rid,folder)
    if not (folder/'host.json').exists():
        output=Experience()
        host(output,run)
        output.save(folder/'host.npz')
    a,b=[read(folder/f'{side}.json') for side in ('host','partner')]
    partial=crosscheck(a,b)
    for role,meta in [('host',a),('partner',b)]:
        if sha(folder/f'{role}.npz')!=meta['sha256']:raise ValueError('archive changed')
    dest=folder/'complete.json'
    save(dest,dict(run=run.name,id=rid,host=a['sha256'],partner=b['sha256'],games=a['games'],
                   rows=[a['rows'],b['rows']],full_horizons_only_views=partial,seconds=time.perf_counter()-start,
                   input_sha=sha(run/'run_summary.json'),archive_size=read(folder/'manifest.json')['archive_bytes']))
    # Discard only our local transport copy once both compact files verify.
    (folder/'evidence.zip').unlink(missing_ok=True)
    print(dest,read(dest)['seconds'],flush=True)


def scheduled(co,completion,base):
    """Optional between-round export. No game input, no concurrent trainer."""
    from pvpbot2 import training_desk as desk
    runs=[Path(x['run']) for x in completion['attempts'] if x.get('completed_batches')]
    if len(runs)!=1:raise ValueError('need exactly one closed optimizer run')
    run=runs[0]
    co.guard()
    dest=base/run.name
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/'extract.log').open('a',encoding='utf8') as log:
        proc=subprocess.Popen([desk.PYTHON,'-X','utf8','-u',str(Path(__file__).resolve()),str(run),str(base)],
              cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)
        deadline=time.monotonic()+120
        try:
            while proc.poll() is None:
                co.guard()
                if time.monotonic()>deadline:raise TimeoutError('outcome archive exceeded 120 s')
                time.sleep(.25)
            if proc.returncode!=0:raise RuntimeError(f'未纳入经验库，详见 {dest}/extract.log')
            return read(dest/'complete.json')
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=5)


if __name__=='__main__':
    collect(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
