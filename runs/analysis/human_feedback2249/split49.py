"""Verify the interrupted and resumed V2248 real trials without joining trajectories."""
from pathlib import Path
import hashlib, json, sys
T=Path(__file__).resolve().parent
R=T.parents[2]
H=T.parent/'human_restart'
OLD=T.parent/'human_feedback2248'
BACK=T/'backup'
DEST=BACK/'v2248_identity.json'
sys.path.insert(0,str(R))
from runs.analysis.human_feedback2249.registry49 import trial_ids,PARENT,INHERITED,sha,read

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
    deployed=H/'v2248'
    assert bind(deployed/'ready.json')['sha']==PARENT==pf['manifest_sha']
    assert bind(deployed/'components.json')['checkpoint_sha256']==PARENT
    assert sha(deployed/'components.json')==INHERITED
    assert sha(OLD/'registry48.py')==pf['registry']
    bind(OLD/'registry48.py')
    for p in (deployed/'checkpoint').iterdir():
        if p.is_file():checks[rel(p)]=sha(p)
    assert PARENT==sha(deployed/'checkpoint/manifest.json')==prev['variants']['2248']['manifest_sha256']
    assert sha(deployed/'checkpoint/model.zip')==prev['variants']['2248']['model_sha256']
    for n in ('guard','turn','jump'):
        f=deployed/f'{n}.json'
        checks[rel(f)]=sha(f)
        assert sha(f)==sha(H/'v2241'/f'{n}.json')
    assert sha(deployed/'checkpoint/calibration48.json')==prev['reset_calibration_sha']==pf['calibrated_reset_sha']
    assert sha(OLD/'calibration48.py')==pf['calibrated_reset_code']
    snapshot=bind(BACK/'v2248_snapshot.json')
    assert {k.relative_to(deployed).as_posix()for k in deployed.rglob('*')if k.is_file()}==set(snapshot)
    assert all(sha(BACK/'v2248'/k)==value==sha(deployed/k)for k,value in snapshot.items())
    trials=[];games=[]
    for part,count in ((1,1),(2,11)):
        group=f'next_v2248_0{part}'
        tr=H/'human'/group
        run=R/'runs/live'/('human_restart_v2248_'+group)
        plan=bind(tr/'plan.json')
        release=bind(tr/'release.json')
        host=bind(tr/'host_release.json')
        profile=bind(run/'profile_restart.json')
        summary=bind(run/'run_summary.json')
        job=bind(R/'runs/jobs'/run.name/'completion.json')
        cfg=bind(run/'configuration.json')
        col=bind(run/'human_partner/collection.json')
        if part==1:
            assert release['abort']==host['abort']=='ValueError' and release['capture_state']=='partial_unverified'
            assert release['returncode']==host['returncode']==1
        else:
            assert not release['abort'] and not host['abort'] and host['returncode']==0
        assert not host['errors']
        peer=release['peer']
        rid=summary['run_id']
        expected=12 if part==1 else 11
        assert cfg['run_id']==rid==col['run_id']==peer['run_id']
        assert profile==plan['profile']==pf['profile']
        assert not plan['training'] and plan['episodes']==expected and not profile['learning']
        args=cfg['arguments']
        assert args['mode']=='evaluate' and not args['live_human_ppo'] and args['eval_episodes']==expected
        assert Path(args['resume'])==deployed/'checkpoint' and args['opponent_styles']==['human335_v1']
        assert release['host'] and host['host'] and release['peer_verified'] and not release['errors']
        assert release['returncode']==job['returncode']==(1 if part==1 else 0)
        phase='stopped'
        assert peer['phase']==phase and peer['peer_processes_quiet'] and peer['maintenance_disabled']
        assert peer['os_keys']==[] and peer['runtime']==dict(enabled=False,held=[],pending={})
        assert col['raw_data_verified'] and col['paired_release']['phase']==phase
        assert col['paired_release']['run_id']==rid
        assert all(peer[k]==col['paired_release'][k]for k in ('os_keys','runtime','peer_processes_quiet','maintenance_disabled'))
        assert not bind(run/'journal_close.json')['errors'] and not summary['training_batches']
        for r in (summary,job):
            assert not any(r.get(k)for k in ('reason','user_reason','stop_reason','last_stop_reason','resource_stop'))
            if part==1:
                assert r['status']=='failed_or_interrupted' and r['error']=="ExternalInterruption: terminal_hp_incomplete"
            else:
                assert r['status']=='stopped_after_bounded_run' and not r.get('error')
        trajectory=run/'episodes.jsonl'
        bind(trajectory)
        batch=[json.loads(row) for row in trajectory.read_bytes().splitlines() if row.strip()]
        assert len(batch)==count
        for i,g in enumerate(batch,1):
            assert g['episode_id']==f'{rid}:D_pvp:{i}' and g['policy_version']==2248
            assert g['opponent_style']=='human335_v1' and g['start_protocol']=='armed_commit_v2'
            assert g['terminal'] and not g['truncated'] and g['boundary_kind']=='death'
        if part==1:
            assert not (tr/'result.json').exists()
            trace=bind(OLD/'trial01/next_v2248_02/interruption.json')
            assert trace['version']==2248 and trace['run']==rid and trace['tag']==group
            assert trace['requested']==12 and trace['incomplete']==2 and trace['resume_requested']==11
            assert trace['resume_tag']=='next_v2248_02' and not trace['training'] and not trace['stitch']
            assert not trace['interruption_counted_as_match'] and trace['partner_failure'] is None and trace['host_failure']=='terminal_hp_incomplete'
            assert trace['terminal_ids']==[g['episode_id'] for g in batch] and trace['outcomes']==[g['outcome'] for g in batch]
            assert trace['release_rechecked'] and trace['exclude_from_training']==[f'{rid}:D_pvp:2']
            for k,v in trace['hashes'].items():
                f=(R/k).resolve(strict=True)
                assert f.is_relative_to(R) and sha(f)==v
                checks[rel(f)]=v
        else:
            report=bind(tr/'result.json')
            assert report['partner']=='human' and report['qualification']==plan['qualification']
            assert report['outcomes']==[g['outcome'] for g in batch]
            assert report['source']==profile and not report['updates']
            assert report['run_id']==rid and Path(report['output'])==run
            assert report['human_trial_from_model_side']==totals(batch)
            assert Path(plan['previous'])==R/trials[0]['output']
        trials.append(dict(group=group,run_id=rid,output=rel(run),local_first=len(games)+1,
            local_last=len(games)+len(batch),summary=totals(batch),
            host_sequence_offset=0 if part==1 else 1_000_000,
            release=rel(tr/'release.json'),verified_release=rel(tr/'release.json'),
            collection=rel(run/'human_partner/collection.json'),
            official_episodes=rel(trajectory),interrupted_after_last=part==1))
        games+=batch
    ids=[g['episode_id'] for g in games]
    assert ids==trial_ids() and len(set(ids))==12
    assert f"{trials[0]['run_id']}:D_pvp:2" not in ids
    backups={p:sha(BACK/p)for p in ('binding.py','human.py','train_live.py','test_restart.py')}
    assert all(pf[k]==backups[n]for n,k in [('binding.py','binding'),('human.py','launcher'),('train_live.py','train_live')])
    return dict(version=2248,source=pf['profile'],manifest_sha256=PARENT,components_sha256=INHERITED,
        parts=trials,episode_ids=ids,outcomes=[g['outcome']for g in games],
        human_trial_from_model_side=totals(games),updates=0,release_verified=True,
        excluded_episode=trials[0]['run_id']+':D_pvp:2',interruptions=1,excluded_reason='terminal_hp_incomplete',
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
