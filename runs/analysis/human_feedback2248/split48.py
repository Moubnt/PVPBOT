"""Verify the one complete V2247 human trial and keep its evidence separate from training."""
import json,sys
from pathlib import Path
T=Path(__file__).resolve().parent
R=T.parents[2]
H=T.parent/'human_restart'
OLD=T.parent/'human_feedback2247'
BACK=T/'backup'
DEST=BACK/'v2247_identity.json'
sys.path.insert(0,str(R))
from runs.analysis.human_feedback2248.registry48 import trial_ids,PARENT,INHERITED,sha,read


def rel(f):
    return f.relative_to(R).as_posix()


def totals(games):
    dealt=sum(e['damage_dealt'] for e in games)
    taken=sum(e['damage_taken'] for e in games)
    d=dict(n=len(games),damage_dealt=dealt,damage_taken=taken,net=dealt-taken)
    for k in ('win','loss','simultaneous_death'):
        d[k]=sum(e['outcome']==k for e in games)
    assert len(games)==d['win']+d['loss']+d['simultaneous_death']
    return d


def build():
    if not __debug__:
        raise RuntimeError("Enable assertions for checks")
    checks={}
    def bind(f):
        checks[rel(f)]=sha(f)
        return read(f) if f.suffix=='.json' else None

    prev=bind(OLD/'handoff.json')
    pf=bind(OLD/'preflight.json')
    deployed=H/'v2247'
    assert bind(deployed/'ready.json')['sha']==PARENT==pf['manifest_sha']
    assert bind(deployed/'components.json')['checkpoint_sha256']==PARENT
    assert sha(deployed/'components.json')==INHERITED
    assert sha(OLD/'registry47.py')==pf['registry']
    bind(OLD/'registry47.py')
    for p in (deployed/'checkpoint').iterdir():
        if p.is_file():
            bind(p)
    assert PARENT==sha(deployed/'checkpoint/manifest.json')==prev['variants']['2247']['manifest_sha256']
    assert sha(deployed/'checkpoint/model.zip')==prev['variants']['2247']['model_sha256']
    for n in ('guard','turn','jump'):
        f=deployed/f'{n}.json'
        bind(f)
        assert sha(f)==sha(H/'v2246'/f'{n}.json')==sha(H/'v2241'/f'{n}.json')
    group='next_v2247_01'
    tr=H/'human'/group
    run=R/'runs/live'/('human_restart_v2247_'+group)
    plan=bind(tr/'plan.json')
    result=bind(tr/'result.json')
    release=bind(tr/'release.json')
    host=bind(tr/'host_release.json')
    profile=bind(run/'profile_restart.json')
    summary=bind(run/'run_summary.json')
    job=bind(R/'runs/jobs'/run.name/'completion.json')
    cfg=bind(run/'configuration.json')
    col=bind(run/'human_partner/collection.json')
    peer=release['peer']
    rid=summary['run_id']
    assert cfg['run_id']==rid==col['run_id']==peer['run_id']==result['run_id']
    assert profile==plan['profile']==pf['profile']==result['source']
    assert plan['qualification']==result['qualification'] and result['partner']=='human'
    assert not plan['training'] and plan['episodes']==12 and not profile['learning']
    assert not result['updates'] and Path(result['output'])==run
    args=cfg['arguments']
    assert args['mode']=='evaluate' and not args['live_human_ppo'] and args['eval_episodes']==12
    assert Path(args['resume'])==deployed/'checkpoint' and args['opponent_styles']==['human335_v1']
    for data in (host,release):
        assert data['host'] and not data['abort'] and not data['errors'] and data['returncode']==0
    assert release['peer_verified'] and not job['returncode']
    assert peer['phase']=='stopped' and peer['peer_processes_quiet'] and peer['maintenance_disabled']
    assert peer['os_keys']==[] and peer['runtime']==dict(enabled=False,held=[],pending={})
    assert col['raw_data_verified'] and col['paired_release']['phase']=='stopped'
    assert col['paired_release']['run_id']==rid
    assert not bind(run/'journal_close.json')['errors'] and not summary['training_batches']
    for r in (summary,job):
        assert not any(r.get(k) for k in ('reason','user_reason','stop_reason','last_stop_reason','resource_stop','error'))
        assert r['status']=='stopped_after_bounded_run'
    trajectory=run/'episodes.jsonl'
    bind(trajectory)
    games=[json.loads(row) for row in trajectory.read_bytes().splitlines() if row.strip()]
    ids=[g['episode_id'] for g in games]
    assert ids==trial_ids() and len(set(ids))==12
    for i,g in enumerate(games,1):
        assert g['episode_id']==f'{rid}:D_pvp:{i}' and g['policy_version']==2247
        assert g['terminal'] and not g['truncated'] and g['boundary_kind']=='death'
        assert g['opponent_style']=='human335_v1' and g['start_protocol']=='armed_commit_v2'
    assert result['human_trial_from_model_side']==totals(games)
    assert result['outcomes']==[g['outcome'] for g in games]
    backups={p:sha(BACK/p)for p in ('binding.py','human.py','train_live.py','test_restart.py')}
    assert all(pf[k]==backups[n]for n,k in [('binding.py','binding'),('human.py','launcher'),('train_live.py','train_live')])
    part=dict(group=group,run_id=rid,output=rel(run),local_first=1,local_last=12,summary=totals(games),
              host_sequence_offset=0,release=rel(tr/'release.json'),verified_release=rel(tr/'release.json'),
              collection=rel(run/'human_partner/collection.json'),official_episodes=rel(trajectory),interrupted_after_last=False)
    return dict(version=2247,source=profile,manifest_sha256=PARENT,components_sha256=INHERITED,
                parts=[part],episode_ids=ids,outcomes=result['outcomes'],trial_result=rel(tr/'result.json'),
                human_trial_from_model_side=totals(games),updates=0,release_verified=True,interruptions=0,
                checksums=checks,backup_files=backups,script=sha(__file__))


def verified():
    receipt=build()
    assert read(DEST)==receipt
    return receipt


if __name__=='__main__':
    if sys.argv[1:]==['--write']:
        receipt=build()
        with DEST.open('x',encoding='utf8') as f:
            json.dump(receipt,f,ensure_ascii=False,indent=2,allow_nan=False)
    elif sys.argv[1:]:
        raise ValueError('unexpected argument')
    print(verified()['human_trial_from_model_side'])
