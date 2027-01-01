"""Run a frozen wall drill with the verified desk battle contract."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from pvpbot2 import training_desk as desk
from pvpbot2.input_runtime import WindowsControlMutex


def run(survey, job, checkpoint, bundle, output, episodes):
    evidence=desk.read(survey/'summary.json')
    if evidence.get('status')!='calibrated' or output.exists():
        raise ValueError('requires a calibrated boundary and fresh output')
    ctl=desk.legacy()
    ctl.assert_no_local_controller()
    ctl.authenticated_peer(run_id=evidence['run_id'])
    desk.Coordinator(print).guard()
    version=ctl.verify_checkpoint(checkpoint)
    spec=desk.read(bundle)
    rule=desk.read(ROOT/spec['manifest_path'])['rule_opponent']
    args=list(desk.read(job/'job.json')['arguments'])
    if args[0]!='scripts/train_live.py' or args[args.index('--opponent-styles')+1]!=rule['style']:
        raise ValueError('source job does not use this sparring style')
    for flag,value in (('--mode','evaluate'),('--resume',checkpoint),('--output',output),
                       ('--eval-episodes',episodes),('--frozen-opponent-bundle',bundle)):
        args[args.index(flag)+1]=str(value)
    args=[a for a in args if a not in ('--export-first-rollout-diagnostics','--skip-initial-evaluation','--post-run-analysis')]
    log=survey/(output.name+'.log')
    with log.open('x',encoding='utf8') as stream:
        code=subprocess.run([desk.PYTHON,*args],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                            creationflags=subprocess.CREATE_NO_WINDOW).returncode
    summary=desk.read(output/'run_summary.json')
    if str(summary.get('error') or '').endswith('user_stop'):
        raise InterruptedError('wall trial received stop')
    ctl.assert_no_local_controller();ctl.assert_local_release(output);ctl.authenticated_peer(output)
    if code:raise RuntimeError(summary.get('error') or 'wall trial interrupted')
    exam=desk.read(output/'evaluations/frozen.json')
    panel=next(p for p in exam['results'] if p['policy_kind']=='model')
    if (exam['policy_version']!=version['policy_version'] or len(panel['rows'])!=episodes or
            any(g['actual_metrics']['opponent_model_manifest_sha256']!=spec['manifest_sha256'] for g in panel['rows'])):
        raise RuntimeError('unexpected frozen drill binding')
    desk.save(output/'wall_trial.json',dict(survey=str(survey),rule=rule,checkpoint=version,
              run_id=summary['run_id'],opponent_sha=spec['manifest_sha256'],episodes=episodes))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ('survey','job','checkpoint','bundle','output'):
        parser.add_argument('--'+field,required=True,type=Path)
    parser.add_argument('--episodes',type=int,choices=range(1,7),default=2)
    args=parser.parse_args()
    lock=WindowsControlMutex('Global\\PVPBOT2_DESK_SESSION_V1')
    lock.acquire()
    try:run(**{k:v.resolve() if isinstance(v,Path) else v for k,v in vars(args).items()})
    finally:lock.close()
