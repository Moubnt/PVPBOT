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
from importlib.util import spec_from_file_location
ISOLATED=HERE/'snapshot'
BEFORE=T.parent/'guard_demo_2232/before'
def snapshot():
    # Load original execution sources alongside Pressure's exact dependency
    # bytes. Never change the shared installation or bypass contract checks.
    ISOLATED.mkdir(exist_ok=True)
    for p in [*BEFORE.glob('*.py'), *(ROOT/'pvpbot2'/name for name in
            ('pressure29.py','catch29.py','three28.py','full_tactic_policy.py'))]:
        data=p.read_bytes()
        target=ISOLATED/p.name
        if not target.is_file():
            target.write_bytes(data)
        assert target.read_bytes()==data
    assert len(list(ISOLATED.glob('*.py')))==10
snapshot()

class SnapshotReader:
    @staticmethod
    def find_spec(fullname,path=None,target=None):
        package,_,name=fullname.rpartition('.')
        if package=='pvpbot2' and (name=='pressure29' or (BEFORE/(name+'.py')).is_file()):
            return spec_from_file_location(fullname,ISOLATED/(name+'.py'))

sys.meta_path.insert(0,SnapshotReader)
import source31 as src
import player31 as player
import batch31 as batch
from source31 import bind, torch, sha, read, write, rows, np

VERSIONS = (2231,2232)
BASE = 2231


def tag(v):
    assert v in VERSIONS
    return 'next_v'+('2231b' if v==2231 else '2232')+'_01'


def trial(v):
    assert __debug__
    name = tag(v)
    run = ROOT/'runs/live'/('human_restart_v'+name[6:-3]+'_'+name)
    pr = T.parent/'human_restart/human'/name
    spec=read(run/'profile_restart.json')
    assert spec==read(pr/'plan.json')['profile']==bind.identity(v,True,jump_branch=v==2231)
    assert not spec['learning'] and spec['weights_version']==v
    rr=read(pr/'result.json')
    release=read(pr/'release.json')
    capture=read(run/'human_partner/collection.json')
    cfg=read(run/'configuration.json')
    rid=cfg['run_id']
    assert rr['run_id']==release['peer']['run_id']==capture['run_id']==rid
    assert capture['raw_data_verified'] and not rr['updates'] and not read(run/'run_summary.json')['training_batches']
    assert release['peer_verified'] and release['host'] and not release['abort'] and not release['errors']
    assert release['peer']['phase']=='stopped' and not release['returncode'] and not read(run/'journal_close.json')['errors']
    flags=cfg['arguments']
    assert flags['mode']=='evaluate' and flags['opponent_styles']==['human335_v1'] and not flags['live_human_ppo']
    assert flags['cpu_stochastic_evaluation'] and not flags['deterministic_evaluation']
    assert Path(flags['resume']).resolve()==bind.actor(v)[0]
    eps=list(rows(run/'episodes.jsonl'))
    assert len(eps)==flags['eval_episodes']==12
    assert [e['outcome'] for e in eps]==rr['outcomes']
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
    src.psutil.Process().cpu_affinity([12 if v==2231 else 14])
    print(attestation(),flush=True)
    run,eps=trial(v)
    print(run,len(eps),flush=True)
    # Preserve the V2231 extractor, including the old key/animation families
    # and label rejection code. Only change data root, output root, checkpoint.
    assert v!=1  # original player's group 1 had an interrupted fourth round
    folder=HERE/'physical'/tag(v)
    assert not folder.exists() or not any(p.is_file() for p in folder.rglob('*')),folder
    with patch.object(player,'origin',lambda _: (run,eps,tag(v))),patch.object(player,'T',HERE), \
         patch.object(player,'BASE',BASE),patch.object(player,'get',lambda:src.get(BASE)):
        player.build(v)
    print('verified',tag(v),attestation(),flush=True)


if __name__=='__main__':
    physical(int(sys.argv[1]))
