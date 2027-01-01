from pathlib import Path

import pytest

from scripts.desk import spacing_watch as w


def test_restarts_require_nearby_continuous_positions_and_both_clocks():
    def clock(i):
        return dict(internal_id=27032000,observed=True,elapsed_s=(i%3)*.04)
    group=[dict(before=dict(valid=True,external_gap=False,sample_id=i,sampled_at=i*.04,
            self_animation_clock=clock(i),enemy_animation_clock=clock(i))) for i in range(13)]
    pos={i:((1.,0.),(2.,0.)) for i in range(13)}
    assert w.bilateral_stationary(group,pos)==[3,3]
    pos[6]=((0.,0.),(2.,0.))
    assert w.bilateral_stationary(group,pos)==[1,3]
    pos[6]=((-1.,0.),(2.,0.))
    assert w.bilateral_stationary(group,pos)==[1,1]
    del pos[6]
    assert w.bilateral_stationary(group,pos)==[1,1]


def game(i,won=False,peer=6):
    g=dict(episode=i,accounted=True,opening_max_hp=[100,120],outcome='win' if won else 'loss',
           damage_dealt=120 if won else 90,damage_taken=80 if won else 100)
    return w.classify(g,dict(position_samples=100,under_2p5_m=75,enemy_damage_edges=8,
        own_near_repeats=5,peer_near_repeats=peer,observations=100,enemy_damage_with_self_damage_0p8s=7))


def test_loss_and_fractional_deficit_are_required_on_multiple_bouts():
    assert w.summarize([game(i) for i in range(4)])['change_peer']
    assert not w.summarize([game(i) for i in range(2)])['change_peer']
    assert not w.summarize([game(i,peer=1) for i in range(6)])['change_peer']
    assert not w.summarize([game(i,i%2) for i in range(6)])['change_peer']
    assert not w.summarize([dict(game(i),net=.01) for i in range(6)])['change_peer']
    with pytest.raises(ValueError):
        w.summarize([game(0)]*4)


def peer(n):
    return dict(opponent_bundle=str(n),opponent_version=n,opponent_sha=str(n))


def schedule(prev,**fields):
    cfg=dict(start_round=165,hold_updates=3,
             recovery_opponents=[dict(bundle=str(n),sha=str(n),version=n) for n in (8,9)],**fields)
    def verify(path,expected_sha):
        assert path==Path(expected_sha)
        return peer(int(expected_sha))
    n=prev['mirror_round']+1
    return w.schedule(cfg,prev,n,peer(n),peer(2),verify)


def test_reuse_exact_peer_while_learner_updates_then_refresh_and_crosscheck():
    p={'mirror_round':164}
    sequence=[]
    for _ in range(7):
        p=schedule(p)
        assert p['confirmation_opponent']['opponent_sha']!=p['opponent_sha']
        sequence.append(p['opponent_version'])
    assert sequence==[165,165,165,168,169,2,171]


def test_alarm_changes_next_matchup_even_mid_block_and_rotates_after_another_loss():
    p=schedule({'mirror_round':164})
    p['spacing_watch']=dict(change_peer=True)
    p=schedule(p)
    assert p['opponent_version']==8 and p['frozen_block']['triggered_by']==165
    p=schedule(p)
    assert p['opponent_version']==8 and p['frozen_block']['age']==2
    p['spacing_watch']=dict(change_peer=True)
    assert schedule(p)['opponent_version']==9


def test_bad_evidence_is_not_a_positive_or_a_stop():
    result=dict(mirror_round=166,version=1577)
    assert w.settle(result,{},dict(spacing_watch=dict(start_round=165))) is None
    assert result.get('spacing_watch_error') and 'spacing_watch' not in result


def test_supervisor_can_skip_regular_reports_without_missing_a_change():
    from scripts.desk.wait_for_supervisor import spacing_intervention
    assert not spacing_intervention(dict(details={'贴脸互刺监视':dict(change_peer=False)}))
    assert spacing_intervention(dict(details={'贴脸互刺监视':dict(change_peer=True)}))
    assert spacing_intervention(dict(details={'互刺监视缺失':'对账不全'}))


def test_inventory_error_does_not_hide_mutual_losses_or_clear_the_review_error(monkeypatch):
    from pvpbot2 import desk_session
    rows=[dict(episode=i,accounted=True,opening_max_hp=[100,120],outcome='loss',
        damage_dealt=75,damage_taken=100,close_exchanges=dict(position_samples=100,observations=100,
        under_2p5_m=80,own_near_repeats=8,peer_near_repeats=4,enemy_damage_edges=8,
        enemy_damage_with_self_damage_0p8s=6)) for i in range(6)]
    monkeypatch.setattr(w,'optimized_games',lambda *args:('run',rows))
    monkeypatch.setattr(w,'training_records',lambda *args:[dict(game(i),opponent_sha='same') for i in range(6)])
    monkeypatch.setattr(desk_session,'before_exam',lambda _:dict(version=2,opponent_sha='same',exam='before'))
    monkeypatch.setattr(w.tactical_review,'review',lambda row:dict(row,protocol='p',games=rows))
    result=dict(tactical_review_error='inventory unavailable',mirror_round=2,opponent_sha='same',version=3,
                exam='after',outcomes={'loss':6},mean_opening_hp_fraction_net=-.4)
    summary=w.settle(result,{},dict(spacing_watch=dict(start_round=2)))
    assert summary['change_peer'] and summary['exam']['mutual_losses']==6
    assert result['tactical_review_error']=='inventory unavailable'


def test_fixed_pressure_check_survives_a_late_recovery():
    p=dict(mirror_round=168,spacing_watch=dict(change_peer=True))
    p=schedule(p)
    assert p['frozen_block']['limit']==1
    p['spacing_watch']=dict(change_peer=True)
    assert schedule(p)['opponent_version']==2


def test_reversed_roles_start_a_new_block_and_the_monitor_keeps_working():
    spec=dict(bundle='88',sha='88',version=88)
    p=schedule(dict(mirror_round=170,opponent_sha='2'),opening_opponents={'171':spec})
    assert p['opponent_version']==88
    p=schedule(p)
    assert p['opponent_version']==88
    p['spacing_watch']=dict(change_peer=True)
    assert schedule(p)['opponent_version']==8
    with pytest.raises(ValueError):
        schedule(dict(mirror_round=170,opponent_sha='88'),opening_opponents={'171':spec})


def test_transfer_requires_positive_net_repeated_tactics_and_non_dominated_bouts():
    from scripts.desk.pressure_transfer import evidence,independent_panel
    report=dict(games=[dict(episode=i,accounted=True,opening_max_hp=[100,120],outcome='win' if i<4 else 'loss',
        damage_dealt=120 if i<4 else 80, damage_taken=50 if i<4 else 100,guard_cancel_light=[],
        backroll_spacing=[],first_light_whiff_hits=[dict(pressed_after_miss=False)] if i<2 else [],
        close_exchanges=dict(position_samples=100,observations=100,under_2p5_m=80,own_near_repeats=1,
        peer_near_repeats=3,enemy_damage_edges=8,enemy_damage_with_self_damage_0p8s=6)) for i in range(6)])
    assert evidence(report)['worthy'] and evidence(report)['after_miss']==0
    assert independent_panel(report)['review_mobile']
    report['games'][1]['first_light_whiff_hits']=[]
    report['games'][0]['guard_cancel_light']=[dict(clean_hit=True)]*3
    report['games'][4]['guard_cancel_light']=[dict(clean_hit=True)]
    assert not independent_panel(report)['review_mobile']
    report['games'][2]['guard_cancel_light']=[dict(clean_hit=True)]
    assert independent_panel(report)['review_mobile']
    report['games'][1]['first_light_whiff_hits']=[dict(pressed_after_miss=False)]
    for g in report['games'][:3]:
        g['close_exchanges']['own_near_repeats']=3
    assert not evidence(report)['worthy']
    assert not independent_panel(report)['review_mobile']
    report['games'][0]['accounted']=False
    with pytest.raises(ValueError):
        evidence(report)
