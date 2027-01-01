from copy import deepcopy
import json

import pytest

from pvpbot2.running_routes25 import query, hit_source
from pvpbot2.running_heavy_guide import BACK, IDLE, RUN, RUN_H
from pvpbot2.spatial_precision import LIGHT


def row(me=RUN, foe=BACK, distance=2.674, our_f=0., foe_f=0., n=0,
        held=('w', 'space'), hp=2887):
    def body(anim, f, sign):
        return dict(id=anim, f=f, x=(distance if sign==-1 else 0.), y=-2.562,
                    z=-8., fx=sign, fz=0., actor=sign, valid=True, lock=True,
                    hp=hp if sign==-1 else 2612)
    return dict(me=body(me,our_f,1),foe=body(foe,foe_f,-1),h=n,t=n/30,
                gap=False,mode='combat',held=list(held))


def hit(early=2, frames=1):
    # A synthetic prefix with 2 packets of HP-to-hitstun latency matching
    # extend25/a/007. The suffix can be unavailable or arbitrary.
    return [row(me=RUN_H,foe=IDLE if k<19 else 5204,distance=4.-k*.1,
                our_f=k+.5,foe_f=.5+k-(19 if k>=19 else 0),n=k,
                hp=2887 if k<19-early else 2571)
            for k in range(19+frames)]


def test_forward_r2_does_not_start_again_when_running():
    r=query([row()],0,'roll')
    assert r['ready'] and r['ready_f']==0 and r['route']=='run_forward'
    assert r['best']['request']==0 and r['best']['margin']>0
    assert r['best']['across_lags'] and r['best']['overlap']==1.5
    assert r['advisory'] and not r['validated']
    assert len(r['best']['variants'])==3
    for p in r['plans']:
        for v in p['variants']:
            for c in v['checks']:
                assert 16<=c['f']<19 and 16.5<=c['foe_f']<20
                assert c['foe_f']+c['span']<=20.001


def test_time_expired_and_cold_start():
    r=query([row(me=IDLE,held=())],0,'roll')
    assert not r['ready'] and r['ready_range']==[14,15]
    assert r['move_f']==0 and r['reason']=='outside_window' and not r['best']
    assert query([row(foe_f=3.)],0,'roll')['plans']==[]
    assert query([row(foe_f=3.1)],0,'roll',lags=(.5,))['plans'][0]['request']==0
    assert query([row(foe=27110)],0,'roll') is None
    assert query([row(foe=27112)],0,'roll') is None
    assert query([row(foe=27113)],0,'roll') is None


def test_body_block_hypothesis_does_not_authorise_certain_hit():
    r=query([row(distance=1.05,foe_f=.5)],0,'roll')
    now=r['plans'][0]
    assert 'body_contact' in now['flags'] and now['feasible'] is None
    assert now['nominal']['body_limited_overlap']>0. and not now['across_lags']
    assert not r['validated']


@pytest.mark.parametrize('early',[0,1,2])
def test_hit_family_and_predicted_roll_move_cancel(early):
    obs=hit(early)
    report=query(obs,len(obs)-1,'pre_roll')
    assert report['hypothetical'] and report['move_f']==18.5
    assert report['ready_range']==[19,20] and not report['ready']
    assert report['hit_source']['damage_lead_packets']==early
    assert ('damage_two_before_hurt' in report['flags']) == (early==2)
    assert 24.9<=report['roll_at']<=25.1
    assert any(p['request']==25 for p in report['plans'])
    assert all(p['request']>=19 for p in report['plans'])
    assert not report['validated']
    # Plain movement cancel uses F38, not the F33 Guard reset path.
    assert report['move_f']>33-19.5


@pytest.mark.parametrize('change',['wrong_actor','wrong_attack','wrong_window','discontinuity',
                                  'missing','second_hit','no_hit','time_gap','commit'])
def test_no_unobserved_hit_or_broken_prefix(change):
    obs=hit()
    if change=='wrong_actor':obs[17]['foe']['actor']=12
    if change=='wrong_attack':obs[17]['me']['id']=LIGHT
    if change=='wrong_window':
        for o in obs:o['me']['f']+=20
    if change=='discontinuity':obs[18]['gap']=True
    if change=='missing':obs[18]['me']['valid']=False
    if change=='second_hit':obs[19]['foe']['hp']-=1
    if change=='no_hit':
        for o in obs:o['foe']['hp']=2887
    if change=='time_gap':obs[17]['t']+=.1
    if change=='commit':obs[-1]['commit']=True
    assert hit_source(obs,len(obs)-1) is None
    assert query(obs,len(obs)-1,'pre_roll') is None


def test_attack_dodge_gate_with_own_animation():
    # Enemy R2 at F20 could cancel to roll at F32, not at move F38.
    obs=[row(me=LIGHT,foe=RUN_H,our_f=20.,foe_f=20.,n=k)for k in range(16)]
    r=query(obs,15,'pre_roll')
    assert r['roll_at']==12 and r['move_f']==5 and r['ready_f']==5
    assert r['plans'] and all(p['request']>=r['ready_f']for p in r['plans'])
    assert query([row(foe=IDLE)],0,'pre_roll') is None


def test_open_separates_reaction_from_intercept():
    now=query([row(foe=IDLE,distance=3.9)],0,'open',reaction_ms=0)
    delay=query([row(foe=IDLE,distance=3.9)],0,'open',reaction_ms=150)
    assert now['out_of_range'] and not delay['out_of_range']
    assert delay['intercept'] and not delay['reactive_intercept']
    assert delay['reason']=='intercept_risk' and delay['best'] is None
    assert now['plans'][0]['band']==[2.970,3.282]
    assert delay['plans'][0]['band']==[4.062,4.463]
    assert delay['plans'][0]['request']==0


def test_open_cold_uses_first_observable_sprint_and_does_not_apply_idle_band():
    z=query([row(me=IDLE,foe=IDLE,distance=6.,held=())],0,'open')
    p=z['plans'][0]
    assert z['ready_f']==14 and z['ready_range']==[14,15] and not z['ready']
    assert p['request']==14 and p['moved']==1.7688 and p['band'] is None
    assert p['start']==15.5 and 'startup_sensitive' in p['flags']


def test_open_already_retreating_gets_no_extra_reaction_budget():
    obs=[row(foe=RUN,n=i,distance=3.5+i*.18)for i in range(5)]
    a,b=(query(obs,4,'open',reaction_ms=r)['plans'][0]for r in (0.,150.))
    assert a['already_retreating'] and a['margin']==b['margin']
    assert a['intercept'] is None and 'intercept_unknown' in a['flags']


def test_legal_mask_commit_and_current_hold():
    for extra in [dict(commit=True),dict(held=['w']),dict(pending={'light':1}),
                  dict(guard_reset_light=True),dict(gap=True),dict(mask=[False]*28)]:
        assert query([dict(row(),**extra)],0,'roll') is None
    assert query([row(me=IDLE,held=('space',))],0,'roll')['ready'] is False


@pytest.mark.parametrize('kind,obs',[('roll',[row()]),('pre_roll',hit()),('open',[row(foe=IDLE)])])
def test_prefix_immutable_json_only(kind,obs):
    original=deepcopy(obs)
    r=query(obs,len(obs)-1,kind)
    assert r==query(obs+[object()],len(obs)-1,kind)
    assert obs==original
    assert json.loads(json.dumps(r,allow_nan=False))==r


def test_invalid_arguments():
    for lags in ((),(float('nan'),),(1.5,1.),(.1,)):
        with pytest.raises(ValueError):
            query([row()],0,'roll',lags=lags)
    with pytest.raises(ValueError):
        query([row()],0,'walk')
