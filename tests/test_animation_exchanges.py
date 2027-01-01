"""Only observed phases and HP events, no input journal or device access."""
import json

import pytest

from scripts.desk import animation_exchanges as ex


def frame(i,a=27032000,t=None,x=0.,y=3.):
    return dict(sequence=i,read_ended=i/32,input=dict(human_round=1,control_owner='human',
        human_capture_phase='human_combat'),hp_micro=dict(stream_id=1,events=[],complete=True),
        slots=[dict(local_id=1,hp=100,max_hp=100,valid=True,position_x=x,position_z=0.,
                    animation_internal_id=a,animation_elapsed_seconds=i/32 if t is None else t,
                    animation_clock_observed=a is not None),
               dict(local_id=2,hp=200,max_hp=200,valid=True,position_x=y,position_z=0.)])


def hit(rows,i,player,amount):
    actor=rows[i]['slots'][player]
    rows[i]['hp_micro']['events'].append(dict(event_seq=i, actor='self' if player==0 else 'enemy',
        at=i/32,identity=player+1,max_hp=actor['max_hp'],old=actor['hp'],new=actor['hp']-amount,
        kind='damage',reliable_interval=True))
    for r in rows[i:]:
        r['slots'][player]['hp']-=amount


def episode(dealt,taken):
    return dict(episode_id='r:D_pvp:1',final_receipt_id='r:D_pvp:1:receipt',
        terminal=True,truncated=False,boundary_kind='death',opponent_style='human335_v1',
        damage_taken=dealt,damage_dealt=taken)


def game():
    rows=[frame(0,10000000)]+[frame(i) for i in range(1,25)]
    hit(rows,15,1,60)
    hit(rows,18,0,10)
    return rows


def test_full_exchange_without_any_button_data(tmp_path):
    (tmp_path/'human_partner').mkdir()
    rows=game()
    (tmp_path/'episodes.jsonl').write_text(json.dumps(episode(60,10)))
    (tmp_path/'human_partner/samples.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    attack,=ex.attacks(tmp_path)
    assert attack['eligible'] and attack['net']==pytest.approx(.2)
    assert attack['start_distance_m']==3 and attack['active_distances_m']
    assert attack['previous_animation']==10000000 and attack['dealt']==60 and attack['taken']==10


def test_restart_only_on_real_new_phase():
    rows=[frame(0,10000000),frame(1),frame(2,None),frame(3),frame(4,t=.57),
          frame(5,t=.55),frame(6,t=.0),frame(7,t=.1)]
    a,b=ex._spans(rows)
    assert (a['first'],a['last'])==(1,5)
    assert b['first']==6 and b['same_id_restart']


@pytest.mark.parametrize('air,landing,recovery',[(27033050,27033070,27033071),
                                                  (27033230,27033270,27033271)])
def test_landing_does_not_duplicate_a_single_swing(air,landing,recovery):
    rows=[frame(0,10202030),frame(1,air),frame(2,landing),frame(3,recovery),frame(4,10000000)]
    only,=ex._spans(rows)
    assert only['animation']==air and only['last']==3


def test_standing_heavy_is_not_permitted():
    rows=game()
    for r in rows[1:]:
        r['slots'][0]['animation_internal_id']=27032500 if r['sequence']<4 else 27032505
    attack,=ex._round(rows,episode(60,10),1)
    assert attack['kind']=='standing_heavy' and not attack['eligible'] and attack['net'] is None


@pytest.mark.parametrize('fault',['gap','receipt','invalid_edge','no_active','endpoint'])
def test_no_credit_for_unreconciled_damage(fault):
    rows=game()
    ep=episode(60,10)
    if fault=='gap':
        rows[7]['external_gap']=True
    elif fault=='receipt':
        ep=episode(61,10)
    elif fault=='invalid_edge':
        rows[15]['hp_micro']['events'][0]['reliable_interval']=False
    elif fault=='endpoint':
        rows[-1]['slots'][0]['hp']=88
    else:
        for r in rows:r['slots'][0]['animation_elapsed_seconds']=0
    a,=ex._round(rows,ep,1)
    assert not a['eligible'] and a['net'] is None


def test_unobserved_terminal_point_never_rewards_final_attack():
    rows=game()+[frame(i,10000000 if i<36 else 27032000,(i-36)/32) for i in range(25,60)]
    for row in rows[25:]:
        row['slots'][1]['hp']=140
        row['slots'][0]['hp']=90
    hit(rows,52,1,139)
    a,b=ex._round(rows,episode(200,10),1)
    assert a['eligible'] and a['net']==pytest.approx(.2) and not a['round_accounted']
    assert b['net'] is None and 'unreconciled_terminal' in b['reasons']


def test_backward_run_requires_actual_self_motion_and_separation():
    rows=[frame(i,10020210,x=-i/10) for i in range(11)]+[frame(11)]
    assert ex._backrun(rows,11,0)['away_m']==1.
    for i,r in enumerate(rows):
        r['slots'][0]['position_x']=0
        r['slots'][1]['position_x']=3+i/10
    assert ex._backrun(rows,11,0) is None
