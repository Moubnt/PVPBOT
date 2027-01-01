import numpy as np
import pytest

from scripts.desk.animation_choices import choices


def example():
    seq=np.arange(1,10)
    d=dict(human=np.ones(9,bool),validation=np.zeros(9,bool),game_id=np.zeros(9,int),
           side=np.ones(9,int),sequence=seq,actions=np.array([[3,0,0]]*9),
           masks=np.ones((9,28),bool))
    rows={1:{}}
    for n in range(1,36):
        a=10020210 if n<=5 else (10020111 if n<10 else 27032000)
        slot=dict(position_x=-.18*n,position_z=0.,animation_internal_id=a,
                  valid=True,animation_clock_observed=True)
        rows[1][n]=dict(slots=[slot,dict(slot,position_x=1+n*.02)],read_ended=n/30,
                        hp_micro=dict(complete=True,events=[]))
    event=dict(eligible=True,net=.12,animation=27032000,kind='standing_light',
               first_sequence=10,last_sequence=24,first_time=10/30,last_time=.8,
               exchange_end_sequence=25,round=1,previous_animation=10020111,
               taken=0,dealt=351,hp=[2887,2612],backrun=dict(first_sequence=1,last_sequence=5),
               active_distances_m=[1.8],start_distance_m=2.5)
    clicks=[dict(round=1,first_sequence=i,last_sequence=i+1,reason='unsupported_press_mouse_left')
            for i in (6,9,11)]
    return d,rows,[event],clicks


def test_repeated_press_one_attack_one_retreat_no_mutation():
    d,rows,events,incidents=example()
    samples=choices(d,rows,events,incidents)
    assert [s['kind'] for s in samples]==['standing_light','run_out']
    assert samples[0]['counterfactual'] and samples[0]['sequence']==8
    assert samples[0]['decision_distance_m']==2.6
    assert all(s['sequence']<10 and s['anchor']==10 for s in samples)
    assert not d['actions'][:,2].any()
    d['actions'][8,2]=2
    sample=choices(d,rows,events,incidents)[0]
    assert sample['sequence']==9 and not sample['counterfactual']


@pytest.mark.parametrize('reason',['unverified_roll','standing_heavy','unverified_skill'])
def test_unavailable_actions_excluded(reason):
    d,rows,events,incidents=example()
    incidents.append(dict(round=1,first_sequence=8,last_sequence=9,reason=reason))
    assert not choices(d,rows,events,incidents)


def test_no_validation_no_unobserved_mask_no_early_leak():
    d,rows,events,incidents=example()
    d['validation'][:]=True
    assert not choices(d,rows,events,incidents)
    d['validation'][:]=False
    d['masks'][:,14]=False
    assert [x['kind'] for x in choices(d,rows,events,incidents)]==['run_out']
    events[0]['kind']='standing_heavy'
    assert not choices(d,rows,events,incidents)


def test_immediate_punish_and_gaps():
    d,rows,events,incidents=example()
    rows[1][28]['hp_micro']['events']=[dict(actor='self',kind='damage',old=900,new=400,
                                           reliable_interval=True)]
    assert not choices(d,rows,events,incidents)
    rows[1][28]['hp_micro']['events']=[]
    rows[1][12]['external_gap']=True
    assert not choices(d,rows,events,incidents)


def test_approach_and_side_are_not_filtered_out():
    d,rows,events,incidents=example()
    for n,r in rows[1].items():
        r['slots'][0]['position_x']=.18*n
        r['slots'][1]['position_x']=4.
    d['actions'][:,0]=1
    assert choices(d,rows,events,incidents)[1]['kind']=='run_in'
    d['actions'][:,0]=2
    for n,r in rows[1].items():
        r['slots'][0].update(position_x=0.,position_z=.18*n)
    assert choices(d,rows,events,incidents)[1]['kind']=='run_side'
