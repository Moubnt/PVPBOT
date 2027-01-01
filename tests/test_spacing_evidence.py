from scripts.desk import spacing_evidence as evidence
from scripts.desk.peer_light_review import encounters


def test_peer_review_uses_actual_mask_and_local_animation():
    frames=[dict(at=i/30,seq=i,own=10000000 if i<8 else 27111,phase=max(i-8,0)/30,
                 enemy=27032000 if i else 10000000,elapsed=max(0,i-1)/30,
                 distance=2.4,hp=100) for i in range(23)]
    decisions={i:dict(seq=i,round=1,legal=i==6,action=1 if i==6 else 0)
               for i in range(3,23,3)}
    case,=encounters(frames,decisions)
    assert case['roll_choices']==1 and case['roll_requested'] and case['active_roll']
    assert not case['hp_drop']
    frames[16]['hp']=50
    assert next(encounters(frames,decisions))['hp_drop']
    assert not list(encounters(frames[:12]+frames[13:],decisions))
    frames[1]['own']=27032010
    assert not list(encounters(frames,decisions))


def test_backrun_hit_skips_roll_and_respects_observation_boundary():
    frames=[dict(sampled_at=i/30,valid=True,external_gap=False,sample_id=i,
                 self_animation_clock=dict(observed=True,internal_id=10020210 if i<8 else 27032000))
            for i in range(22)]
    positions={i:((0.,0.),(2+i/5,0.)) for i in range(22)}
    hit=dict(action_id='a1',hit=.68,attack_start=8/30,decision=.2,miss_observed_at=.55,
             damage=343,pressed_after_miss=False,own_animation=27032000)
    def check(motion='后跑',receipt=hit):
        return evidence.backrun_hits(frames,positions,[(0,5,motion)],[receipt],[])
    assert check()[0]['separation_gain_m']==1.
    assert not check('后滚')
    assert not check(receipt=dict(hit,own_animation=27032300))
    frames[6]['self_animation_clock']['internal_id']=27111
    assert not check()
    frames[6]['self_animation_clock']['internal_id']=10020210
    frames[6]['external_gap']=True
    assert not check()


def test_running_heavy_only_counts_damage_in_that_whiff_recovery():
    frames=[dict(sampled_at=i/30,external_gap=False,valid=True,
                 self_animation_clock=dict(observed=True,internal_id=27032210,elapsed_s=.56+i/30))
            for i in range(8)]
    group=[dict(before=f,after=g,hp_events=[]) for f,g in zip(frames,frames[1:])]
    group[-1]['combat_preference_audit']=[dict(kind='attack_whiff',decision_action_id='a',status='whiff')]
    confirmed=[dict(action_id='a',observed_at=0)]
    group[4]['hp_events']=[dict(kind='damage',scope='combat',actor='self',amount=353,interval_start=.145)]
    assert evidence.running_heavies(group,confirmed)[0]['recovery_damage_observed']==353
    frames[3]['self_animation_clock']['internal_id']=10000000
    assert not evidence.running_heavies(group,confirmed)[0]['recovery_damage_observed']
    assert evidence.running_heavies(group,[dict(action_id='missing',observed_at=0)])[0]['status']=='unknown'


def test_supervisor_separates_roll_labels_and_backrun_evidence(tmp_path,monkeypatch):
    from pvpbot2 import desk_supervisor as supervisor
    from scripts.desk import tactical_review
    monkeypatch.setattr(tactical_review,'HOME',tmp_path)
    result=dict(selfplay=True,version=7,exam='fixed',games=1)
    game=dict(episode='a',close_exchanges=dict(position_samples=100),first_light_whiff_hits=[],
              backroll_spacing=[dict(after_m=4.)])
    path=tmp_path/'selfplay/v7/review.json'
    supervisor.desk.save(path,dict(exam='fixed',games=[game]))
    extra=dict(own_running_heavies=[dict(status='whiff',recovery_damage_observed=353)],
               backrun_first_hits=[])
    monkeypatch.setattr(evidence,'supplement',lambda _:dict(a=extra))
    measured=supervisor.round_focus_evidence(result)
    assert measured['我方跑重']['打空后同一后摇内承伤次数']==1
    assert measured['后跑拉开再普通轻一净抓同招后摇']['场数']==0
    assert measured['实际后滚拉开场数']==1
    assert supervisor.desk.read(path.with_name('spacing_evidence.json'))['episodes']['a']==extra
    extra['backrun_first_hits']=[dict(pressed_after_miss=False)]
    supervisor.desk.save(path,dict(exam='fixed',games=[dict(game,**extra)]))
    counts=supervisor.round_focus_evidence(result)['后跑拉开再普通轻一净抓同招后摇']
    assert counts==dict(场数=1,提前选刀=1,确认打空才选刀=0)
    assert supervisor.round_focus_evidence(dict(result,exam='different'))=={}
