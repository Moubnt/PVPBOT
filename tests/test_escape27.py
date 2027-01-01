"""Offline checks for the specific V1988 retreat experiment. No input backend."""
from copy import deepcopy
import json

import pytest

from pvpbot2.escape27 import review, warm_up
from pvpbot2.roll_timing_gate import evaluate_roll_timing


def sample():
    # M case000, learner sample 484, stripped down to the gate inputs.
    # Local handles are substituted, phase, speed and timestamps are original.
    now = 1455122.9101596
    row = dict(sequence=484, read_ended=now, external_gap=False, slots=[],
               input=dict(enabled=True, held=['s','space'], pending={}))
    view = dict(t=now, h=484, gap=False, mode='combat', held=['s','space'])
    for i, (role, aid, phase, duration, stamp, x, z) in enumerate((
            ('me', 10020210, .06319420039653778, .6333333253860474, 1455122.9097294,
             3.447009801864624, -8.620728492736816),
            ('foe', 27032000, .11666622757911682, 1.7666666507720947, 1455122.9101555,
             1.69573974609375, -5.4061279296875))):
        row['slots'].append(dict(valid=True, sample_ended=stamp, local_id=i,
            animation_a=10000000, animation_b=27032000 if i else 10000000,
            animation_internal_id=aid, animation_elapsed_seconds=phase,
            animation_duration_seconds=duration, animation_speed=1.,
            animation_clock_observed=True, animation_clock_status='observed',
            locked=i==0, lock_target_handle=1, stamina_raw=134, max_stamina=135))
        view[role] = dict(id=aid, f=round(phase*30,3), valid=True, lock=i==0, hp=2887 if i else 2612,
                          x=x, z=z, y=-2.56196928024292)
    return view,row


def test_confirmed_running_sample():
    view,row = sample()
    original = deepcopy((view,row))
    z = review([view],row=row)
    assert z['allowed'] and not z['request']
    assert (z['first_h'],z['recommended_h'],z['last_h']) == (484,486,489)
    assert z['direction'] == 3 and z['directions']==[3,6,7]
    assert z['timing_source']=='explicit_locomotion_fallback'
    assert z['threat'] and z['cancel'] and z['timing']
    assert z == review([dict(view,gate_row=row)])
    assert original == (view,row)
    json.dumps(z,allow_nan=False)


@pytest.mark.parametrize('aid,expected', [
    (27032000,(3.,8.5)),(27032010,(1.,7.5)),(27032210,(5.,11.5))])
def test_each_gate_matches_native_timing_at_half_frame_steps(aid,expected):
    # Same controlled locomotion, stationary clocks sampled every half TAE frame.
    frames,cfg,_ = warm_up()
    view,row = sample()
    enemy = row['slots'][1]
    enemy.update(animation_internal_id=aid,animation_b=aid)
    view['foe']['id']=aid
    allowed=[]
    for step in range(51):
        f = step/2
        enemy['animation_elapsed_seconds'] = f/30
        view['foe']['f'] = f
        ref=evaluate_roll_timing(frames,row,row['read_ended'],cfg)
        z=review([view],row=row)
        assert z['allowed'] == ref['allowed']
        if z['request']:
            assert ref['allowed'] and z['recommended_h']<=view['h']<=z['last_h']
        if z['allowed']:
            allowed.append(f)
    assert (allowed[0],allowed[-1])==expected


def test_advance_and_deadline_are_recomputed_not_reused():
    view,row = sample()
    for phase,ok in [(6.,True),(12.,False)]:
        view['foe']['f'] = phase
        row['slots'][1]['animation_elapsed_seconds'] = phase/30
        z = review([view],row=row)
        assert z['request']==ok and z['allowed']==ok


def test_wall_cannot_waive_held_sprint_turn_guard_or_upstream_mask():
    view,row = sample()
    view['me'].update(x=9.,z=-8.)
    view['foe'].update(x=6.,z=-8.)
    z=review([view],row=row)
    assert z['back_clipped'] and z['direction'] in (6,7)
    view['mask']=[True]*27
    view['mask'][6:8]=[False,False]
    assert review([view],row=row)['directions']==[3]
    view['mask'][3]=False
    assert not review([view],row=row)['allowed']
    view['mask']=[True]*27
    view['mask'][13]=False
    assert review([view],row=row)['reason']=='upstream_mask'


def test_broken_provenance_rejected():
    view,row = sample()
    assert not review([view])['allowed']
    assert not review([view],row=dict(row,sequence=485))['allowed']
    assert not review([view],row=dict(row,external_gap=True))['allowed']
    assert not review([dict(view,h=482,t=view['t']-.06),view],row=row)['allowed']
    assert not review([view],row=dict(row,input=dict(row['input'],pending={'space':123})))['allowed']
    for index,patch in ((0,dict(lock_target_handle=None)), (0,dict(stamina_raw=0)),
                       (1,dict(animation_clock_observed=False)),
                       (1,dict(sample_ended=row['read_ended']-.2)),
                       (0,dict(animation_elapsed_seconds=.3))):
        changed = deepcopy(row)
        changed['slots'][index].update(patch)
        assert not review([view],row=changed)['allowed']
