import json
from types import SimpleNamespace

import pytest

from scripts.desk import branch_segments as branch


def test_only_clean_heartbeat_expiry_between_closed_bouts_is_retryable(tmp_path,monkeypatch):
    monkeypatch.setattr(branch.desk,'ROOT',tmp_path)
    run=tmp_path/'runs/live/one'
    save=branch.desk.save
    completion=dict(returncode=1,status='failed_or_interrupted',
                    error='RuntimeError: faulted runtime cannot transfer control')
    save(run/'learner/input_event_writer_close.json',dict(close=dict(drain_complete=True),errors=[]))
    def lines(path,*items):
        path.write_text(''.join(json.dumps(x)+'\n' for x in items),encoding='utf8')
    lines(run/'episodes.jsonl',dict(episode_id='g',terminal=True,truncated=False))
    save(run/'frozen_inference_timing.json',dict(first_choice_diagnostics=[
        dict(episode_id='g',boundary='completed_episode')]))
    lines(run/'events.jsonl',dict(event='episode_closed',at=1,episode_id='g'),dict(event='paired_reset_complete',at=2))
    stop=dict(event='input_stopped',held_after=[],errors=[],reason='input_heartbeat_expired',monotonic=3)
    inputs=run/'learner/input_events.jsonl'
    for change in (dict(reason='user_stop'),dict(held_after=['W']),dict(monotonic=1.5),dict(errors=['bad'])):
        lines(inputs,dict(stop,**change))
        assert not branch.retryable_interruption(run,completion)
    lines(inputs,stop)
    assert branch.retryable_interruption(run,completion)
    save(run/'run_summary.json',dict(last_stop_reason='user_stop'))
    with pytest.raises(InterruptedError):
        branch.retryable_interruption(run,completion)


def test_remote_timeout_only_before_any_bout_or_play(tmp_path,monkeypatch):
    monkeypatch.setattr(branch.desk,'ROOT',tmp_path)
    run=tmp_path/'runs/live/preparation'
    completion=dict(returncode=1,status='failed_or_interrupted',
                    error='RemoteError: cannot reach peer <timed out>')
    branch.desk.save(run/'learner/input_event_writer_close.json',dict(close=dict(drain_complete=True),errors=[]))
    stopped=dict(event='input_stopped',reason='input_heartbeat_expired',held_after=[],errors=[])
    (run/'learner/input_events.jsonl').write_text(json.dumps(stopped)+'\n',encoding='utf8')
    transitions=run/'transitions.jsonl'
    events=run/'events.jsonl'
    transitions.touch()
    events.touch()
    assert branch.retryable_interruption(run,completion)
    transitions.write_text('{}\n',encoding='utf8')
    assert not branch.retryable_interruption(run,completion)
    transitions.write_text('',encoding='utf8')
    events.write_text(json.dumps(dict(event='paired_prepared'))+'\n',encoding='utf8')
    assert not branch.retryable_interruption(run,completion)
    events.write_text('',encoding='utf8')
    (run/'episodes.jsonl').touch()
    assert not branch.retryable_interruption(run,completion)


def test_remote_prepare_timeout_after_two_verified_closures(tmp_path,monkeypatch):
    monkeypatch.setattr(branch.desk,'ROOT',tmp_path)
    run=tmp_path/'runs/live/closed'
    completion=dict(returncode=1,status='failed_or_interrupted',error='RemoteError: cannot reach peer <timed out>')
    save=branch.desk.save
    save(run/'learner/input_event_writer_close.json',dict(close=dict(drain_complete=True),errors=[]))
    def lines(name,*items):
        (run/name).write_text(''.join(json.dumps(x)+'\n' for x in items),encoding='utf8')
    lines('learner/input_events.jsonl',dict(event='input_stopped',monotonic=4,
            reason='input_heartbeat_expired',held_after=[],errors=[]))
    ids=['a','b']
    lines('episodes.jsonl',*[dict(episode_id=k,terminal=True,truncated=False) for k in ids])
    save(run/'frozen_inference_timing.json',dict(first_choice_diagnostics=[
        dict(episode_id=k,boundary='completed_episode') for k in ids]))
    tail=dict(event='transition',terminated=True,truncated=False,trainable=True,after=dict(episode_id='b'))
    lines('transitions.jsonl',tail)
    closed=[dict(event='episode_closed',at=1,episode_id='a'),dict(event='episode_started'),
            dict(event='episode_closed',at=3,episode_id='b')]
    request=dict(event='paired_stop_requested',reason='entrypoint_error:RemoteError')
    exit_event=dict(event='partner_stop_result',result=dict(stop_acknowledged=True,
                    process=dict(running=False,exit_code=0,forced=False)))
    lines('events.jsonl',*closed,request,exit_event)
    assert branch.retryable_interruption(run,completion)
    for bad in [dict(terminated=False),dict(trainable=False),dict(after=dict(episode_id='a'))]:
        lines('transitions.jsonl',dict(tail,**bad))
        assert not branch.retryable_interruption(run,completion)
    lines('transitions.jsonl',tail)
    for bad in [dict(event='episode_started'),dict(event='paired_prepared')]:
        lines('events.jsonl',*closed,bad,request,exit_event)
        assert not branch.retryable_interruption(run,completion)
    exit_event['result']['process']['running']=True
    lines('events.jsonl',*closed,request,exit_event)
    assert not branch.retryable_interruption(run,completion)


def test_manual_resume_accepts_only_matched_previously_stopped_segment(tmp_path,monkeypatch):
    monkeypatch.setattr(branch.desk,'ROOT',tmp_path)
    run=tmp_path/'runs/live/one';other=run.with_name('two')
    comparison=tmp_path/'comparison';arm=comparison/'arm'
    save=branch.desk.save
    save(comparison/'plan.json',{'seed':31})
    for path in (run,other):
        save(path/'run_summary.json',{'error':'ExternalInterruption: user_stop'})
        save(tmp_path/'runs/jobs'/path.name/'completion.json',{'error':'ExternalInterruption: user_stop'})
    with pytest.raises(InterruptedError):branch.check_segment_stop(run,arm)
    job=tmp_path/'runs/jobs'/run.name/'completion.json'
    save(comparison/run.name/'manual_resume.json',dict(folder=str(comparison),run=str(run),
        plan=branch.sha(comparison/'plan.json'),summary=branch.sha(run/'run_summary.json'),completion=branch.sha(job)))
    assert branch.check_segment_stop(run,arm)
    with pytest.raises(InterruptedError):branch.check_segment_stop(other,arm)
    save(job,{'error':'ExternalInterruption: user_stop','new_stop':True})
    with pytest.raises(InterruptedError):branch.check_segment_stop(run,arm)


@pytest.mark.parametrize('changed_trial',[False,True])
@pytest.mark.parametrize('decision',['stochastic','deterministic'])
def test_closed_trials_survive_restart_without_repeating_first_trial(tmp_path,monkeypatch,changed_trial,decision):
    source=tmp_path/'checkpoint'; source.mkdir()
    bundle=tmp_path/'opponent.json'
    spec=dict(manifest_sha256='opponent',manifest_path='opponent_manifest.json')
    save=branch.desk.save
    save(bundle,spec);save(tmp_path/spec['manifest_path'],dict(source=dict(policy_version=91)))
    local=[];peer=[]
    ctl=SimpleNamespace(verify_checkpoint=lambda _:dict(policy_version=97,manifest_sha256='learner'),
                        assert_no_local_controller=lambda:None,assert_local_release=local.append,authenticated_peer=peer.append)
    monkeypatch.setattr(branch.desk,'ROOT',tmp_path)
    monkeypatch.setattr(branch.desk,'legacy',lambda:ctl)
    monkeypatch.setattr(branch.tactical,'signature',lambda _,exam,*,run=None:exam['evaluation_protocol'])
    def lines(path,rows):
        path.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf8')
    attempts=[]
    for attempt,(offset,ids) in enumerate([(0,[0]),(1,[]),(1,[1,2,3,4,5])]):
        run=tmp_path/'runs/live'/f'attempt_{attempt}';attempts.append(run)
        job=tmp_path/'runs/jobs'/run.name
        aborted=attempt<2
        save(job/'completion.json',dict(returncode=int(aborted),error='ExternalInterruption: reset' if aborted else None,
             status='failed_or_interrupted' if aborted else 'stopped_after_bounded_run'))
        save(job/'job.json',dict(mode='evaluate',source=str(source),source_manifest_sha256='learner'))
        save(run/'configuration.json',dict(mode='evaluate',frozen_model_opponent=spec,arguments=dict(eval_seed=42,
                    eval_trial_offset=offset,eval_episodes=6-offset,deterministic_evaluation=decision=='deterministic',eval_policies=['model'])))
        protocol='independent_trial_torch_cpu_action_rng'+('_offset' if offset else '')+'_v1'
        if decision=='deterministic':
            protocol='independent_trial_action_rng_offset_v3' if offset else 'independent_trial_action_rng_v2'
        lines(run/'events.jsonl',[dict(event='execution_mode',mode='evaluation',evaluation_seed=42,
              evaluation_protocol=protocol,policy_kind='model',policy_version=97,deterministic=decision=='deterministic',evaluation_trial_seconds=180,
              evaluation_resume=dict(trial_offset=offset,skipped_scenarios=offset,physical_state_replayed=False,
                  scenario_rule='D_begin_style_index_then_opponent_seed_v1' if offset else 'unshifted'))])
        lines(run/'episodes.jsonl',[dict(episode_id=str(i),opponent_model_manifest_sha256='opponent',policy_version=97,
              outcome='win',damage_dealt=5,damage_taken=1) for i in ids])
        save(run/'frozen_inference_timing.json',dict(first_choice_diagnostics=[dict(episode_id=str(i),
             trial=i-1 if i==1 and changed_trial else i,policy_kind='model',boundary='completed_episode') for i in ids]))
    if changed_trial:
        with pytest.raises(ValueError,match='试次序号'):branch.collect(source,bundle,42,attempts,tmp_path/'result',decision=decision)
        assert not (tmp_path/'result/segmented_exam.json').exists()
    else:
        result=branch.collect(source,bundle,42,attempts,tmp_path/'result',decision=decision)
        assert local==peer==attempts
        assert [a['games'] for a in result['attempts']]==[1,0,5]
        assert result['games']==6 and result['outcomes']=={'win':6} and result['mean_raw_hp']==4
