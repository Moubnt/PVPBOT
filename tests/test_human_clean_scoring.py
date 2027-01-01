"""Synthetic partner-local exchanges, with no controller or raw-run imports."""
from copy import deepcopy
import json

import numpy as np
import pytest

from scripts.desk import animation_choices as ac, human_transfer as transfer


def case(equal=False, jump=False, idle=False):
    attack = 27033050 if jump else 27032000
    hp = [2612 if equal else 2887, 2612]
    event = dict(eligible=True, net=351/2612, animation=attack, reasons=[],
                 kind='jumping_light' if jump else 'standing_light',
                 first_sequence=12, last_sequence=26, exchange_end_sequence=27,
                 first_time=.4, last_time=26/30, round=1, taken=0, dealt=351, hp=hp,
                 previous_animation=10000000 if idle else 10020111,
                 active_distances_m=[1.8], start_distance_m=2.5, backrun=None)
    rows = {}
    for n in range(1,43):
        body = attack if n>=12 else (10000000 if idle else (10020210 if n<=7 else 10020111))
        if jump and 4<=n<12:
            body = 10202030
        actor = dict(position_x=0. if idle else -.18*n, position_z=0.,
                     animation_internal_id=body, animation_clock_observed=True, valid=True)
        rows[n] = dict(sequence=n, read_ended=n/30, slots=[actor,dict(actor,position_x=2.)],
                       input=dict(control_owner='human',human_capture_phase='human_combat',human_round=1),
                       hp_micro=dict(complete=True, events=[]))
    d = dict(human=np.ones(11,bool), validation=np.zeros(11,bool), game_id=np.zeros(11,int),
             side=np.ones(11,int), sequence=np.arange(1,12),
             actions=np.array([[0 if idle else 3,0,0]]*11), masks=np.ones((11,28),bool))
    if jump:
        d['actions'][1] = [1,1,12]
    return d, {1:rows}, event


def add_loss(rows, n):
    rows[1][n]['hp_micro']['events'].append(
        dict(actor='self',kind='damage',reliable_interval=True,old=2000,new=1970))


@pytest.mark.parametrize('issue', ['trade','startup','input_row','same_animation','punished','gap','no_hit','no_active','no_animation'])
def test_positive_net_does_not_justify_dirty_hit_or_its_approach(issue):
    d,rows,e = case()
    if issue=='trade':
        e.update(taken=351,net=351/2612-351/2887)
    elif issue=='gap':
        rows[1][31]['external_gap'] = True
    elif issue=='no_hit':
        e['dealt'] = 0
    elif issue=='no_active':
        e['active_distances_m'] = []
    elif issue=='no_animation':
        rows[1][12]['slots'][0]['animation_internal_id'] = 10000000
    else:
        add_loss(rows,dict(startup=6,input_row=10,same_animation=22,punished=36)[issue])
    assert e['net']>0
    assert not ac.choices(d,rows,[e],[])


def test_missing_click_does_not_prove_waiting_but_animation_still_counts():
    d,rows,e = case(idle=True)
    before = deepcopy(d)
    hits = ac.choices(d,rows,[e],[])
    assert [ev['kind'] for ev in hits] == ['standing_light']
    assert hits[0]['counterfactual'] and hits[0]['action'][2]==2
    for k in d:
        np.testing.assert_array_equal(d[k],before[k])
    d['masks'][:,14] = False
    assert not ac.choices(d,rows,[e],[])


def test_actual_movement_remains_eligible_and_later_unrelated_damage_is_ignored():
    d,rows,e = case()
    add_loss(rows,38)
    hits=ac.choices(d,rows,[e],[])
    assert [x['kind'] for x in hits]==['standing_light','run_out']
    assert {x['anchor'] for x in hits}=={12}
    # A direction held during a slide without a locomotion animation is not evidence.
    for n in range(1,12):
        rows[1][n]['slots'][0]['animation_internal_id']=10000000
    assert [x['kind'] for x in ac.choices(d,rows,[e],[])]==['standing_light']
    d['validation'][:]=True
    assert not ac.choices(d,rows,[e],[])


def test_equal_hp_preserves_wait_and_profitable_exchanges():
    d,rows,e = case(equal=True,idle=True)
    e.update(taken=20,net=331/2612)
    add_loss(rows,30)
    hits=ac.choices(d,rows,[e],[])
    assert [x['kind'] for x in hits]==['standing_light','wait']
    assert all(x['net']==pytest.approx(301/2612) for x in hits)


@pytest.mark.parametrize('issue', ['clean','trade','punish','validation','wrong_animation'])
def test_jump_and_air_light_require_same_clean_scored_swing(monkeypatch,tmp_path,issue):
    from scripts.desk import human_jump_evidence as jump
    d,rows,e = case(jump=True)
    if issue=='trade':
        e.update(taken=40,net=351/2612-40/2887)
    if issue=='punish':
        add_loss(rows,30)
    if issue=='validation':
        d['validation'][:]=True
    if issue=='wrong_animation':
        rows[1][12]['slots'][0]['animation_internal_id']=27032000
    monkeypatch.setattr(ac,'attacks',lambda run:[e])
    monkeypatch.setattr(ac,'lines',lambda path:rows[1].values())
    monkeypatch.setattr(jump,'jumps',lambda *args:[dict(index=1,round=1,attack_sequence=12,
        sequence=2,damage=351,net=.13,light_sequence=8)])
    audit=dict(incidents=[])
    events,for_air=transfer.proposals(tmp_path,d,audit)
    assert bool(events)==bool(for_air)==(issue=='clean')
    if events:
        assert events[0]['kind']=='running_takeoff' and events[0]['anchor']==12
    elif issue!='validation':
        assert sum(audit['higher_hp_rejections'].values())==1


def test_clean_cache_tracks_code_and_preserves_ppo_data(monkeypatch,tmp_path):
    from scripts.desk import human_jump_evidence, human_legality
    run=tmp_path/'closed'
    folder=run/'outcome_fit'
    folder.mkdir(parents=True)
    pair=folder/'pair.npz'
    d,rows,e=case(idle=True)
    d['side'][0]=0
    d['human'][0]=False
    d['valid']=np.ones((11,3),bool)
    d['obs']=np.zeros((11,5),np.float32)
    d['obs'][0]=np.arange(5)
    np.savez(pair,**d)
    pair.with_suffix('.json').write_text(json.dumps(dict(run=str(run),sha256=transfer.sha(pair),
        samples_by_game=[dict(game_id=0,side=0),dict(game_id=0,side=1)])),encoding='utf8')
    monkeypatch.setattr(transfer,'filter_human',lambda *args:dict(incidents=[]))
    monkeypatch.setattr(ac,'attacks',lambda run:[e])
    monkeypatch.setattr(ac,'lines',lambda path:rows[1].values())
    monkeypatch.setattr(human_jump_evidence,'jumps',lambda *args:[])
    clean=transfer.clean(pair)
    with np.load(clean,allow_pickle=False) as z:
        for k in d:
            np.testing.assert_array_equal(d[k],z[k])
    info=transfer.read(clean.parent/'audit.json')
    assert info['counts']=={'standing_light':1}
    assert transfer.clean(pair)==clean
    # Different implementation digest must result in an independent cache key.
    monkeypatch.setattr(human_legality,'__file__',__file__)
    assert transfer.clean(pair)!=clean
