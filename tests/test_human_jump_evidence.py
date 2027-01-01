import numpy as np
import pytest

from scripts.desk import human_jump_evidence as evidence


def sample(monkeypatch):
    rows=[]
    for i in range(32):
        t=i/30
        body=10020210 if i<2 else 10202030 if i<9 else 27033050 if i<24 else 27033071
        own=dict(local_id=1,valid=True,hp=1000,max_hp=1000,position_x=0.,position_y=0.,
                 position_z=0.,facing_x=1.,facing_z=0.,sample_ended=t,animation_clock_observed=True,
                 animation_elapsed_seconds=t,animation_internal_id=body)
        other=dict(own,local_id=2,position_x=2.,facing_x=-1.,hp=700 if i>=23 else 1000)
        damage=dict(kind='damage',old=1000,new=700,event_seq=1,actor='enemy',
                    at=.75,reliable_interval=True,identity=2,max_hp=1000)
        rows.append(dict(sequence=i,read_ended=t,slots=[own,other],external_gap=False,
            hp_micro=dict(complete=True,events=[damage] if i==23 else []),
            input=dict(control_owner='human',human_capture_phase='human_combat',human_round=1)))
    events=[dict(kind='keyboard',vk=70,message=256,at=.01,phase='human_combat',round=1),
            dict(kind='mouse',message=513,at=.15,phase='human_combat',round=1)]
    monkeypatch.setattr(evidence,'lines',lambda p:rows if p.name=='samples.jsonl' else events)
    monkeypatch.setattr(evidence,'_later_masks',lambda *a:{})
    a=dict(side=np.ones(2),human=np.ones(2,bool),sequence=np.array([0,7]),
           validation=np.zeros(2,bool),actions=np.array([[1,0,12],[1,0,0]]),
           origin=np.array(['physical_edge','observed_movement_or_wait']),
           masks=np.ones((2,28),bool),valid=np.zeros((2,3),bool),damage=np.zeros((2,3,2)))
    inc=[dict(round=1,reason='unverified_jump_light',animation=27033050,first_sequence=4,
              last_sequence=23,start=4/30,physical_at=.15,animation_start=.3)]
    return a,rows,inc


def test_jump_is_only_proposal_and_preserves_censored_outcomes(monkeypatch,tmp_path):
    a,rows,inc=sample(monkeypatch)
    [p]=evidence.jumps(tmp_path,a,inc)
    assert p['index']==0 and p['light_index']==1 and p['net']==pytest.approx(.3)
    assert p['click_at']<p['light_available_at']<p['attack_at']
    assert not a['damage'].any() and not a['valid'].any()
    a['masks'][1,14]=False
    assert evidence.jumps(tmp_path,a,inc)==[]
    monkeypatch.setattr(evidence,'_later_masks',lambda *a:{6:True})
    [p]=evidence.jumps(tmp_path,a,inc)
    assert p['light_sequence']==6 and p['light_index'] is None


@pytest.mark.parametrize('reason',['unverified_roll','standing_heavy','unsupported_press_mouse_right',
                                  'unverified_jump_heavy','unsupported_press_vk_37'])
def test_reject_unrelated_actions(monkeypatch,tmp_path,reason):
    a,rows,inc=sample(monkeypatch)
    inc.append(dict(round=1,reason=reason,first_sequence=20,last_sequence=22))
    assert not evidence.jumps(tmp_path,a,inc)


def test_redundant_button_must_be_contained_in_same_attack(monkeypatch,tmp_path):
    a,rows,inc=sample(monkeypatch)
    events=evidence.lines(tmp_path/'human_inputs.jsonl')
    events.append(dict(kind='mouse',message=516,at=.68,phase='human_combat',round=1))
    inc.append(dict(round=1,reason='unsupported_press_mouse_right',first_sequence=20,
                    last_sequence=22,physical_at=.68,redundant_during_committed_swing=True))
    assert len(evidence.jumps(tmp_path,a,inc))==1
    inc[-1]['last_sequence']=24
    assert not evidence.jumps(tmp_path,a,inc)


@pytest.mark.parametrize('fault',['gap','alignment','miss','holdout','denied','restart'])
def test_faults_never_become_positive_examples(monkeypatch,tmp_path,fault):
    a,rows,inc=sample(monkeypatch)
    if fault=='gap':rows[13]['external_gap']=True
    if fault=='alignment':rows[7]['slots'][0]['facing_x']=-1.
    if fault=='miss':rows[23]['hp_micro']['events']=[]
    if fault=='holdout':a['validation'][:]=True
    if fault=='denied':a['masks'][0,24]=False
    if fault=='restart':rows[7]['slots'][0]['animation_elapsed_seconds']=0.
    assert not evidence.jumps(tmp_path,a,inc)
