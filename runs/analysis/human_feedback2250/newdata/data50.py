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
Q=T.parent/'human_feedback2249'
from runs.analysis.human_feedback2249 import registry49 as v49,source49 as src
from runs.analysis.human_feedback2241 import registry41 as v41
import player31 as player
import batch31 as batch
from source31 import bind, torch, sha, read, write, rows, np
from runs.analysis.human_feedback2249.build.offline49 import offline_only

assert __debug__
VERSIONS=(2249,2241,2241,2249)
PART=int(sys.argv[1])
assert PART in (1,2,3,4)
BASE=VERSIONS[PART-1]
parent={2249:v49,2241:v41}[BASE]
assert parent.runtime_files()==parent.read(parent.FOLDER/'components.json')['source_files']
src.psutil.Process().cpu_affinity([8+2*PART])
torch.set_num_threads(1)
offline_only()

def tag(v):
    assert v==BASE
    return f'cmp{v}_block{PART}'

def trial(v):
    name=tag(v)
    block=read(Q/'review/trial_plan.json')['blocks'][PART-1]
    assert (block['ordinal'],block['version'],block['tag'],block['rounds'])==(PART,v,name,3)
    run=ROOT/'runs/live'/f'human_restart_v{v}_{name}'
    pr=T.parent/'human_restart/human'/name
    spec=read(run/'profile_restart.json')
    assert spec==read(pr/'plan.json')['profile']==bind.identity(v,True,jump_branch=False)
    assert not spec['learning'] and spec['weights_version']==v and spec['checkpoint_sha256']==block['manifest']
    rr=read(pr/'result.json')
    release=read(pr/'release.json')
    assert release['peer']['os_keys']==[] and release['peer']['runtime']==dict(enabled=False,held=[],pending={}) and release['peer']['peer_processes_quiet']
    capture=read(run/'human_partner/collection.json')
    cfg=read(run/'configuration.json')
    rid=cfg['run_id']
    assert release['peer']['run_id']==capture['run_id']==rid
    report=read(run/'run_summary.json')
    assert capture['raw_data_verified'] and not report['training_batches'] and not report['error']
    assert release['peer_verified'] and release['host'] and not release['errors']
    assert release['peer']['phase']=='stopped' and not read(run/'journal_close.json')['errors']
    assert not release['returncode'] and not release['abort'] and not rr['updates'] and rr['run_id']==rid
    flags=cfg['arguments']
    assert flags['mode']=='evaluate' and flags['opponent_styles']==['human335_v1'] and not flags['live_human_ppo']
    assert flags['cpu_stochastic_evaluation'] and not flags['deterministic_evaluation']
    assert Path(flags['resume']).resolve()==bind.actor(v)[0]
    eps=list(rows(run/'episodes.jsonl'))
    result=read(Q/'match12/summary.json')
    assert result['frozen'] and result['updates']==0 and result['verified_releases']==4 and result['view']=='model'
    assert [e['outcome'] for e in eps]==rr['outcomes'] and len(eps)==flags['eval_episodes']==3
    for i,e in enumerate(eps,1):
        assert e['episode_id']==rid+':D_pvp:'+str(i) and e['terminal'] and not e['truncated']
        assert e['policy_version']==v and e['initial_hp']==[2612,2612] and e['opponent_style']=='human335_v1'
        game=3*(PART-1)+i
        ref=result['rows'][game-1]
        assert (ref['game'],ref['block'],ref['version'])==(game,PART,v)
        assert all(e[k]==ref[k] for k in ('episode_id','outcome','damage_dealt','damage_taken'))
    return run,eps

def get():
    model,meta,extra=src.get(BASE)
    assert parent.verified_model(model,meta['manifest'])
    return model,meta,extra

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
    print(attestation(),flush=True)
    run,eps=trial(v)
    print(run,len(eps),flush=True)
    folder=HERE/'physical'/tag(v)
    assert not folder.exists() or not any(p.is_file() for p in folder.rglob('*')),folder
    with (patch.object(player,'origin',lambda _: (run,eps,tag(v))),patch.object(player,'T',HERE),
          patch.object(player,'BASE',BASE),patch.object(player,'get',get)):
        player.build(2)
    print('verified',tag(v),attestation(),flush=True)

if __name__=='__main__':
    physical(BASE)
