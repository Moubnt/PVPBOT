import pytest
from scripts.desk import tactical_review as t


def test_stationary_majority_vetoes_even_when_one_round_dilutes_the_average():
    games=[dict(stationary_followups=3,observed_lights=5) for _ in range(3)]
    games+=[dict(stationary_followups=1,observed_lights=10) for _ in range(3)]
    assert t.poke_dominates(games)
    games[0]['stationary_followups']=0
    assert not t.poke_dominates(games)


def test_counter_requires_request_then_hit_during_same_recovery(monkeypatch):
    monkeypatch.setattr(t,'entry',lambda anim:{'name':'R1' if anim else 'idle','attack_windows':
                         [{'start_seconds':.06,'end_seconds':.17}] if anim else [],'iframes':[]})
    monkeypatch.setattr(t,'classify',lambda c:('after_last_attack_window',False))
    def clock(anim,phase):
        return dict(observed=True,internal_id=anim,elapsed_s=phase)
    data=[]
    for i in range(21):
        at=i*.04
        f=dict(sampled_at=at,sample_id=str(i),valid=True,external_gap=False,
               self_animation_clock=clock(27032000 if i>=3 else 0,max(0,(i-3)*.04)),
               enemy_animation_clock=clock(9,.5+at))
        data.append(dict(before=f,after=dict(f,sampled_at=at+.04),hp_events=[],
                         action=dict(action_id=i,sampled_action=[0,0,2 if i==2 else 0],sampled_at=at+.001)))
    receipts={(.12,27032000):dict(action_id=2,source_at=.08,submitted_at=.085)}
    data[6]['hp_events'].append(dict(actor='enemy',scope='combat',kind='damage',interval_start=.245,
                                     event_sequence=4,amount=120))
    game=dict(episode_id='one',actual_metrics=dict(outcome='win',damage_dealt=120,damage_taken=0))
    reset=[dict(request=2,light=27032000)]
    assert t.analyze(game,data,{},receipts,reset)['guard_cancel_light'][0]['clean_hit']['damage']==120
    assert [c['kind'] for c in t.analyze(game,data,{},receipts)['cases']]==['收招后反击']
    assert not t.analyze(game,data,{},{})['cases']
    data[7]['hp_events'].append(dict(actor='self',scope='combat',kind='damage',interval_start=.29,
                                     event_sequence=5,amount=100))
    assert not t.analyze(game,data,{},receipts)['cases']
    assert t.analyze(game,data,{},receipts,reset)['guard_cancel_light'][0]['clean_hit'] is None
    data[7]['hp_events'].clear()
    data[4]['before']['external_gap']=True
    assert not t.analyze(game,data,{},receipts)['cases']


def test_dodge_counter_requires_observed_mandatory_iframes_during_active_melee(monkeypatch):
    def entry(anim):
        return dict(name='Medium Roll' if anim==27111 else 'attack',attack_windows=(
            [{'start_seconds':.05,'end_seconds':.10}] if anim in (92,27032000) else []),
            iframes=([{'start_seconds':0.,'end_seconds':.2,'optional':False},
                      {'start_seconds':.2,'end_seconds':.3,'optional':True}] if anim==27111 else []))
    monkeypatch.setattr(t,'entry',entry)
    monkeypatch.setattr(t,'classify',lambda c:('no_listed_attack_window',None))
    def clock(anim,phase):return dict(internal_id=anim,elapsed_s=phase,observed=True)
    ts=[]
    for i in range(21):
        at=i*.04
        f=dict(sampled_at=at,sample_id=i,valid=True,external_gap=False,
               self_animation_clock=clock(27111,.10) if i==1 else clock(27032000 if i>=5 else 0,(i-5)*.04),
               enemy_animation_clock=clock(92,.05) if i==1 else clock(0,at))
        ts.append(dict(before=f,after=dict(f,sampled_at=at+.04),
                       action=dict(action_id=i,sampled_action=[0,0,2 if i==4 else 0],sampled_at=at+.001),hp_events=[]))
    receipts={(.2,27032000):dict(action_id=4,source_at=.16,submitted_at=.166)}
    ts[7]['hp_events']=[dict(kind='damage',scope='combat',actor='enemy',event_sequence=1,interval_start=.281,amount=125)]
    game=dict(episode_id='test',actual_metrics=dict(outcome='win',damage_dealt=125,damage_taken=0))
    assert t.analyze(game,ts,{},receipts)['cases'][0]['kind']=='对手判定期间翻滚后反刺'
    ts[1]['before']['enemy_animation_clock']['elapsed_s']=.5
    assert not t.analyze(game,ts,{},receipts)['cases']
    ts[1]['before']['enemy_animation_clock']['elapsed_s']=.08
    ts[1]['before']['self_animation_clock']['elapsed_s']=.23
    assert not t.analyze(game,ts,{},receipts)['cases']


def test_reference_signature_tracks_actual_opening_distance_and_frame_table():
    cfg=dict(arguments={'defense_start_distance':3.5},code_sha256={},full_tactics_configuration={'sha256':'game'},
             frame_data={'manifest_sha256':'frame-table-A'})
    exam=dict(seed=1,evaluation_trial_seconds=180)
    key=t.signature(cfg,exam)
    cfg['arguments']['defense_start_distance']=4.5
    assert t.signature(cfg,exam)!=key
    cfg['arguments']['defense_start_distance']=3.5
    cfg['frame_data']['manifest_sha256']='frame-table-B'
    assert t.signature(cfg,exam)!=key


def test_confirmation_worker_stop_survives_missing_peer_status(tmp_path,monkeypatch):
    import pytest
    run=tmp_path/'runs/live/confirmation'
    run.mkdir(parents=True)
    monkeypatch.setattr(t.desk,'ROOT',tmp_path)
    (run/'run_summary.json').write_text('{"error":"ExternalInterruption: user_stop"}')
    with pytest.raises(InterruptedError):t.confirmation_stop(run)


def test_branch_score_rejects_same_version_different_checkpoint(tmp_path,monkeypatch):
    import pytest
    from types import SimpleNamespace
    monkeypatch.setattr(t.desk,'ROOT',tmp_path)
    run=tmp_path/'runs/live/closed'
    job=tmp_path/'runs/jobs/closed'
    path=run/'evaluations/frozen.json'
    t.desk.save(job/'completion.json',dict(returncode=0,status='stopped_after_bounded_run'))
    source=tmp_path/'first'
    t.desk.save(job/'job.json',dict(source=str(source),source_manifest_sha256='first',mode='evaluate'))
    ctl=SimpleNamespace(verify_checkpoint=lambda p:dict(policy_version=1398,manifest_sha256='second'))
    monkeypatch.setattr(t.desk,'legacy',lambda:ctl)
    with pytest.raises(ValueError,match='同一源检查点'):
        t.verified_exam(tmp_path/'other',None,744194,path)


@pytest.mark.parametrize('decision',['stochastic','deterministic'])
def test_closed_frozen_panel_is_reused_after_both_release_checks(tmp_path,monkeypatch,decision):
    from types import SimpleNamespace
    monkeypatch.setattr(t.desk,'ROOT',tmp_path)
    previous=tmp_path/'runs/live/prior'
    run=tmp_path/'runs/live/closed'
    run.mkdir(parents=True)
    checked=[]
    ctl=SimpleNamespace(assert_no_local_controller=lambda:None,
        assert_local_release=lambda r:checked.append(('local',r)),authenticated_peer=lambda r:checked.append(('peer',r)))
    monkeypatch.setattr(t.desk,'legacy',lambda:ctl)
    monkeypatch.setattr(t.desk,'Coordinator',lambda cb:SimpleNamespace(guard=lambda:None))
    monkeypatch.setattr(t.subprocess,'run',lambda *a,**kw:(_ for _ in ()).throw(AssertionError('duplicate exam')))
    monkeypatch.setattr(t,'verified_exam',lambda *a,decision:{'games':6,'decision':decision})
    assert t.frozen_run(tmp_path/'weights',None,100,run,previous,tmp_path/'output',decision=decision)=={'games':6,'decision':decision}
    assert checked==[('local',previous),('peer',previous),('local',run),('peer',run)]
def test_guard_cancel_counts_confirmed_same_actor_light_only():
    from scripts.desk.tactical_review import guard_cancel_light
    row=dict(event='guard_reset_light_completed',status='completed',guard_observed=True,light_pressed=True,
             sampled_action_unchanged=True,request_id='game:a7',source=dict(source_animation_id=27032210,actor_id=1),
             new_light=dict(kind='light1',actor_id=1,clock=dict(animation_id=27032000),started_at=2.))
    assert guard_cancel_light(row)['kind']=='跑攻'
    assert guard_cancel_light(dict(row,source=dict(source_animation_id=27032300,actor_id=1)))['kind']=='滚攻'
    assert guard_cancel_light(dict(row,status='scheduled')) is None
    assert guard_cancel_light(dict(row,new_light=dict(row['new_light'],actor_id=2))) is None


def test_running_whiff_requires_an_observed_attack_and_clean_hit_in_recovery():
    from scripts.desk.tactical_review import inspect_running_attacks
    def clock(anim,elapsed):return dict(observed=True,internal_id=anim,elapsed_s=elapsed)
    frames=[dict(valid=True,external_gap=False,sample_id=str(i),sampled_at=i*.033,
                 enemy_animation_clock=clock(27032210,.49+i*.033),self_animation_clock=clock(27032300,.17+i*.025))
            for i in range(8)]
    positions={f['sample_id']:((0.,0.),(2.5,0.)) for f in frames}
    hit=dict(actor='enemy',interval_start=.201,interval_end=.205,amount=100)
    row=inspect_running_attacks(frames,positions,[hit])[0]
    assert row['clean_recovery_hits'] and row['active_distance_m']==[2.5,2.5]
    taken=dict(hit,actor='self',interval_start=.105,interval_end=.108)
    assert not inspect_running_attacks(frames,positions,[taken,hit])[0]['clean_recovery_hits']
    assert not inspect_running_attacks(frames[5:],positions,[hit])


def test_technical_hit_labels_require_clean_damage_and_committed_recovery():
    hit=dict(interval_end=2.,amount=125)
    swing=dict(recovery=1.5,active_distance_m=[2.1,3.2],own_iframes_during_active=False,
               clean_recovery_hits=[dict(at=2.,damage=125)])
    combo=dict(kind='滚攻',clean_hit=hit)
    assert t.technical_hits(combo,[swing],hit,1.6)==['滚攻防御取消接轻击净命中','避开跑攻判定后抓后摇']
    assert not t.technical_hits(dict(combo,clean_hit=None),[swing],hit,1.4)
    assert not t.technical_hits(None,[dict(swing,own_iframes_during_active=True)],hit,1.6)
    assert not t.technical_hits(None,[swing],dict(hit,interval_end=2.3),1.6)


def test_technique_clip_matches_game_and_preserves_first_example(tmp_path):
    import cv2, json, numpy as np
    from scripts.desk.technique_clips import keep
    run=tmp_path/'run';folder=run/'learner';folder.mkdir(parents=True)
    writer=cv2.VideoWriter(str(folder/'review.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),10.,(64,36))
    assert writer.isOpened()
    for _ in range(35):writer.write(np.zeros((36,64,3),dtype=np.uint8))
    writer.release()
    (folder/'video_index.jsonl').write_text(''.join(json.dumps(dict(capture_arrived_at=i/10,video_frame=i))+'\n' for i in range(35)))
    game=dict(accounted=True,outcome='win',episode='second',start=1.,end=3.,cases=[dict(kind='后滚拉开再回刺',hit=2.)])
    report=dict(version=10,review_version='test',exam=str(run/'evaluations/test.json'),games=[game])
    target=tmp_path/'clips'
    assert len(keep(report,target))==1
    result=t.desk.read(target/'backroll_counter/win/clip.json')
    assert result['frames']==[10,30] and result['episode']=='second' and result['hit_offset_s']==1.
    assert not keep(dict(report,version=11),target)

