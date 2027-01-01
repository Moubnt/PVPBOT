"""Small synthetic human practice receipts, no live devices."""
import json

import numpy as np
import pytest

from scripts.desk import human_outcome_data as data


def put(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding='utf8')


def log(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf8')


def make_capture(root, count=2):
    run = root / 'run'
    source = root / 'source'
    raw = run / 'human_partner'
    parent = dict(manifest=dict(policy_version=7), normalization=dict(config={}), num_timesteps=99)
    put(source/'manifest.json', parent)
    put(run/'configuration.json', dict(run_id='r', fixed_normalization={}, arguments=dict(
        live_human_ppo=True, opponent_styles=['human335_v1'], resume=str(source))))
    episodes, steps, own, peer, physical = [], [], [], [], []
    for k in range(1,count+1):
        name = f'r:D_pvp:{k}'
        episodes.append(dict(episode_id=name, policy_version=7, opponent_style='human335_v1',
                             steps=2, terminal=True, truncated=False, boundary_kind='death',
                             final_receipt_id=name+':receipt', damage_taken=0, damage_dealt=200))
        for n in range(3):
            i = k*10+n
            for human, rows in ((False,own), (True,peer)):
                tm = i/32 + (5000 if human else 0)
                slots = [dict(local_id=1, max_hp=100, hp=100, valid=True),
                         dict(local_id=2, max_hp=200, hp=0 if n==2 else 200, valid=True)]
                events = [] if n!=2 else [dict(kind='damage', actor='self' if human else 'enemy',
                    old=200,new=0,identity=2,max_hp=200,at=tm,reliable_interval=True,event_seq=i)]
                rows.append(dict(sequence=i, read_ended=tm, slots=slots[::-1] if human else slots,
                    input=dict(control_owner='human', human_capture_phase='human_combat',human_round=k),
                    hp_micro=dict(complete=True,stream_id='memory',events=events)))
            if n == 0:
                physical.append(dict(at=tm+.01, injected=False, phase='human_combat',round=k,os_ms=k))
            if n < 2:
                before=f'{name}:{i}'
                steps.append(dict(event='transition',trainable=True,truncated=False,terminated=n==1,
                    action=dict(action_id=before+':action',sampled_action=[0,0,0],actual_mask=[True]*28,
                                from_sample_id=before,policy_version=7),
                    before=dict(sample_id=before,episode_id=name,sampled_at=i/32),
                    after=dict(sample_id=f'{name}:{i+1}',episode_id=name)))
    log(run/'episodes.jsonl',episodes)
    log(run/'transitions.jsonl',steps)
    log(run/'learner/samples.jsonl',own)
    log(raw/'samples.jsonl',peer)
    log(raw/'human_inputs.jsonl',physical)
    put(raw/'collection.json',dict(run_id='r',raw_data_verified=True,paired_release=dict(peer_processes_quiet=True)))
    put(raw/'human_capture_result.json',dict(human_side='partner',journal_error=None,rounds=count,
        input_events=count,automated_combat_requests_allowed=False,PPO_updates=0))
    n = len(steps)
    roll=dict(status='complete_boundary',actual_steps=n,eligible_for_training_steps=n,
        optimizer_completed=True,discarded_steps=0,terminal_sample_id=steps[-1]['after']['sample_id'],
        rollout_inference=dict(policy_version=7))
    updated=run/'candidates/0002_batch_0001'
    put(updated/'manifest.json',dict(num_timesteps=99+n,manifest=dict(policy_version=8,run_id='r')))
    put(run/'run_summary.json',dict(run_id='r',mode='train',status='stopped_after_bounded_run',
        evaluations=[],num_timesteps=99+n,initial_checkpoint_metadata=parent,latest_recoverable_candidate=str(updated),
        training_batches=[dict(sampled_steps=n,policy_version=8,rollout=roll)]))
    d=run/'diagnostics/first_complete_rollout'
    d.mkdir(parents=True)
    np.savez_compressed(d/'rollout.npz',observations=np.full((n,1,8822),42,np.float32),
        actions=np.zeros((n,1,3),int),action_masks=np.ones((n,1,28),np.float32),
        episode_starts=np.array([1,0]*count).reshape(n,1),advantages=np.full(n,np.nan))
    put(d/'manifest.json',dict(schema='pvpbot2_rollout_diagnostics',policy_version=7,
        boundary=dict(optimizer_completed=False,audit_status='complete_boundary'),
        files={'rollout.npz':data.sha(d/'rollout.npz')},caller_metadata=dict(policy_version=7,
            source_checkpoint=str(source),source_config=str(run/'configuration.json'))))
    for k in range(1,count+1):
        part = run/'outcome_labels'/('validation' if count>1 and k==count else 'train')
        part.mkdir(parents=True)
        np.savez_compressed(part/'dataset.npz',obs=np.zeros((1,8822),np.float32),
                            actions=np.array([[0,0,2]]),masks=np.ones((1,28),bool))
        put(part/'source_rows.json',[dict(round=k,sequence=k*10,source_observation_end=5000+k*10/32,
                                        action=[0,0,2],proof=dict(event=physical[k-1]))])
        put(part/'manifest.json',dict(split_by_whole_game=True,trusted_labels=True,no_future_features=True,
            validation_rounds=[count] if count>1 else [],dataset_sha256=data.sha(part/'dataset.npz'),
            source_evidence={str(p):data.sha(p) for p in
                (source/'manifest.json',raw/'samples.jsonl',raw/'human_inputs.jsonl')}))
    return run,source,root/'exchange.npz'


@pytest.mark.parametrize('count',[1,2])
def test_whole_game_groups_full_history_and_opposite_returns(tmp_path, count):
    run, source, path = make_capture(tmp_path,count)
    info = data.build_batch(run,source,path)
    assert info == data.read(path.with_suffix('.json'))
    assert info['games']==count and not info['ppo_replay'] and not info['actor_targets']
    assert info['sha256']==data.sha(path)
    with np.load(path,allow_pickle=False) as d:
        assert 'advantages' not in d and d['masks'].dtype==bool
        assert np.all(d['obs'][d['side']==0]==42)
        assert set(d['origin'])=={'host_decision','physical_edge'}
        for k in range(count):
            sub=d['game_id']==k
            assert set(d['side'][sub])=={0,1}
            assert np.all(d['validation'][sub]==(k==1))
        assert np.all(d['damage'][d['side']==0,:,0]==1)
        assert np.all(d['damage'][d['side']==1,:,1]==1)
    with pytest.raises(FileExistsError):
        data.build_batch(run,source,path)


@pytest.mark.parametrize('problem',['steps','ledger','sequence','split','source','archive','peer','ppo'])
def test_mismatch_rejects_entire_export(tmp_path,problem):
    run,source,path=make_capture(tmp_path)
    if problem=='steps':
        p=run/'run_summary.json'
        put(p,dict(data.read(p),num_timesteps=109))
    elif problem in ('ledger','sequence'):
        p=run/'transitions.jsonl'
        rows=list(data.lines(p))
        if problem=='ledger':rows[-1]['action']['sampled_action'][2]=2
        else:rows[-1]['before']['sampled_at']+=.1
        log(p,rows)
    elif problem=='split':
        p=run/'outcome_labels/validation/manifest.json'
        put(p,dict(data.read(p),validation_rounds=[1]))
    elif problem=='source':
        p=source/'manifest.json'
        put(p,dict(data.read(p),num_timesteps=100))
    elif problem=='peer':
        p=run/'human_partner/human_capture_result.json'
        put(p,dict(data.read(p),rounds=1))
    elif problem=='ppo':
        p=run/'run_summary.json'
        put(p,dict(data.read(p),latest_recoverable_candidate=str(source)))
    else:
        (run/'diagnostics/first_complete_rollout/rollout.npz').write_bytes(b'bad')
    with pytest.raises(ValueError):
        data.build_batch(run,source,path)
    assert not path.exists() and not path.with_suffix('.json').exists()
