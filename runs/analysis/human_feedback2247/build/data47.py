"""Read-only source verification and fresh V2231 physical reconstruction."""
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
T = HERE.parent
ROOT = T.parents[2]
OLD = T.parent/'human_feedback2231'
sys.path[:0] = [str(OLD), str(ROOT), str(ROOT/'scripts')]
import pvpbot2
ISOLATED=HERE/'snapshot'
ISOLATED.mkdir(exist_ok=True)
# For the local host, reconstitute the current V2246 runtime. Human extraction
# uses the original player31 and its default unextended action interface.
from runs.analysis.human_feedback2246 import registry46 as parent
assert parent.runtime_files()==parent.read(parent.FOLDER/'components.json')['source_files']
for name in parent.RUNTIME:
    path=ROOT/'pvpbot2'/(name+'.py')
    target=ISOLATED/path.name
    if not target.exists(): target.write_bytes(path.read_bytes())
    assert target.read_bytes()==path.read_bytes()
import source31 as src
import player31 as player
import batch31 as batch
from source31 import bind, torch, sha, read, write, rows, np

VERSIONS = (2246,)
BASE = 2246
PART=int(sys.argv[2]) if __name__=="__main__" else 1
assert PART in (1,2)


def tag(v):
    assert v in VERSIONS
    return 'next_v2246_0'+str(PART)


def trial(v):
    assert __debug__
    name = tag(v)
    run = ROOT/'runs/live'/('human_restart_v'+name[6:-3]+'_'+name)
    pr = T.parent/'human_restart/human'/name
    spec=read(run/'profile_restart.json')
    assert spec==read(pr/'plan.json')['profile']==bind.identity(v,True,jump_branch=False)
    assert not spec['learning'] and spec['weights_version']==v
    rr=read(pr/'result.json') if PART==2 else None
    release=read(pr/('release.json' if PART==2 else 'release_recheck.json'))
    if PART==1:
        orig=read(pr/'release.json')
        assert orig['host'] and not orig['peer_verified'] and orig['returncode']==1
        assert release['peer']['idle_recheck']['quiet_seconds']>=0.4 and release['peer']['os_keys']==[]
        assert release['peer']['runtime']==dict(enabled=False,held=[],pending={}) and release['peer']['peer_processes_quiet']
    capture=read(run/'human_partner/collection.json')
    cfg=read(run/'configuration.json')
    rid=cfg['run_id']
    assert release['peer']['run_id']==capture['run_id']==rid
    report=read(run/'run_summary.json')
    assert capture['raw_data_verified'] and not report['training_batches']
    assert release['peer_verified'] and release['host'] and not release['errors']
    assert release['peer']['phase']==('external_interrupt' if PART==1 else 'stopped') and not read(run/'journal_close.json')['errors']
    if PART==1:
        assert release['returncode']==1 and report['error']=="ExternalInterruption: RuntimeError('Partner finite_life_observation:counter_life:hp_micro_incomplete_window')" and rid=='live_20261231T035408_592330Z'
    else:
        assert not release['returncode'] and not release['abort'] and not rr['updates'] and rr['run_id']==rid
    flags=cfg['arguments']
    assert flags['mode']=='evaluate' and flags['opponent_styles']==['human335_v1'] and not flags['live_human_ppo']
    assert flags['cpu_stochastic_evaluation'] and not flags['deterministic_evaluation']
    assert Path(flags['resume']).resolve()==bind.actor(v)[0]
    eps=list(rows(run/'episodes.jsonl'))
    assert (len(eps),flags['eval_episodes'])==((5,12) if PART==1 else (7,7))
    if rr:assert [e['outcome'] for e in eps]==rr['outcomes']
    for i,e in enumerate(eps,1):
        assert e['episode_id']==rid+':D_pvp:'+str(i) and e['terminal'] and not e['truncated']
        assert e['policy_version']==v and e['initial_hp']==[2612,2612] and e['opponent_style']=='human335_v1'
    return run, eps


def attestation():
    # Both original V2231 sections pin the exact public extractor and player
    # script. The old batch digest pins its postfilter and peer reward code.
    checks = {}
    for group in ('next_v2230_01','next_v2230_02'):
        receipt=read(OLD/'physical'/group/'receipt.json')
        for file in (Path(player.__file__),Path(player.tool.__file__)):
            assert receipt['files'][str(file.relative_to(ROOT))] == sha(file)
            checks[file.name]=sha(file)
    assert read(OLD/'batch.json')['builder']==sha(batch.__file__)
    checks['batch31.py']=sha(batch.__file__)
    assert not any(n.split('.')[-1] in {'extract32','project32','player32','batch32','replay_proposals32'}
                   for n in sys.modules)
    return checks


def physical(v):
    torch.set_num_threads(1)
    src.psutil.Process().cpu_affinity([2 if PART==1 else 4])
    print(attestation(),flush=True)
    run,eps=trial(v)
    print(run,len(eps),flush=True)
    # Preserve the V2231 extractor, including the old key/animation families
    # and label rejection code. Only change data root, output root, checkpoint.
    assert v==2246  # original player's group 1 had an interrupted sixth round
    folder=HERE/'physical'/tag(v)
    assert not folder.exists() or not any(p.is_file() for p in folder.rglob('*')),folder
    lines=player.tool.lines
    def settled(path):
        rr=lines(path)
        if PART==2:return rr
        assert path.name in ('samples.jsonl','human_inputs.jsonl')
        which=lambda r: (r.get('input') or {}).get('human_round',0) if path.name=='samples.jsonl' else r.get('round',0)
        accepted=[r for r in rr if which(r)!=6]
        assert all((which(r) or 0)<=5 for r in accepted)
        return accepted
    with patch.object(player,'origin',lambda _: (run,eps,tag(v))),patch.object(player,'T',HERE), \
         patch.object(player,'BASE',BASE),patch.object(player,'get',lambda:src.get(BASE)):
        with patch.object(player.tool,"lines",settled):
            player.build(2) # disable V2231 legacy exclusion of local round 4
    print('verified',tag(v),attestation(),flush=True)


if __name__=='__main__':
    physical(int(sys.argv[1]))
