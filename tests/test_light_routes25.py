"""Advisory F27 light queries. No game, controls or model loading."""
from copy import deepcopy
from pathlib import Path
import json

import pytest

from pvpbot2.light_routes25 import query, LIGHT, RUN_H, RUN, IDLE


def frame(foe=LIGHT, f=.5, d=4.5, h=0, me=IDLE, us=9., keys=()):
    def b(actor, a, p, x):
        return dict(id=a,f=p,x=x,y=-2.562,z=-8.,actor=actor,
                    valid=True,hp=2000,fx=1 if actor==1 else -1,fz=0.,lock=True)
    return dict(t=h/30,h=h,mode='combat',gap=False,enabled=True,held=list(keys),
                me=b(1,me,us,0.),foe=b(2,foe,f,d))


def impact(delta=0):
    # 27032210 F17.5 overlaps one and only one HP edge at h3.
    o=[]
    for h in range(10):
        n=3-delta
        z=frame(IDLE if h<n else 5204,max(0,h-n),d=1.1+.04*h,h=h,
                me=RUN_H,us=h+14.5,keys=('space','w'))
        if h>=3:
            z['foe']['hp']-=316
        o.append(z)
    return o


@pytest.mark.parametrize('kind,enemy', [('roll',27111),('punish',LIGHT),
                                        ('punish',RUN_H),('open',IDLE)])
def test_only_prefix_is_observable(kind,enemy):
    o=[frame(enemy)]
    first=deepcopy(o)
    a=query(o,0,kind)
    assert a==query(o+[None,{}],0,kind)
    assert o==first
    assert a['advisory'] and not a['validated'] and a['attack']==LIGHT
    assert a['kind']==kind and a['plans']
    assert not {'mask','reward','action','keys','decision'} & a.keys()
    for z in a['plans']:
        assert z['start']>=z['request']>=z['release']>=a['move_f']
        assert z['feasible'] is False or z['overlap']>0
        if kind!='open':
            lo,hi=a['opportunity']
            assert all(lo-.001<=t-z['request_phase']+z['request']<hi+.001 for t in z['contact_phase'])


@pytest.mark.parametrize('field',['commit','pending','guard_reset_light','stop_light_commitment',
                                  'stop_light_pending','guard_roll_walk'])
def test_no_new_route_during_a_commitment(field):
    o=impact()
    o[-1][field]=True
    assert query(o,9,'pre_roll') is None
    assert query(o,9,'pre_punish') is None
    assert query([dict(frame(),**{field:True})],0,'punish') is None
    assert query([frame(keys=['guard'])],0,'punish') is None


@pytest.mark.parametrize('offset',[-2,-1,0,1,2])
def test_hurt_clock_and_hp_are_distinct(offset):
    o=impact(offset)
    a=query(o,9,'pre_roll',routes='step')
    assert a and a['buffered']['hp_minus_hurt']==offset
    assert ('hp_hurt_offset' in a['flags'])==bool(offset)
    assert a['move_f']==38-o[9]['me']['f']   # no substitution of Block F33
    assert a['plans'] and a['buffered']['movement']=='ordinary_move'
    assert all(z['release']>=a['move_f'] for z in a['plans'])
    assert a['buffered']['roll_curve']=='host_foe_after_running_heavy'
    assert query(o,9,'pre_punish',routes='release_s')
    if offset:
        assert query(o,max(3,3-offset)-1,'pre_roll') is None
    assert query(o+[None],9,'pre_roll',routes='step')==a


def test_false_hurt_or_wrong_chain_is_not_evidence():
    for change in ('two','gap','off','restart','old','held'):
        o=impact(-2)
        if change=='two':
            o[-1]['foe']['hp']-=30
        elif change=='gap':
            o[4]['gap']=True
        elif change=='off':
            for r in o:r['me']['f']+=7.
        elif change=='restart':
            o[6]['me']['f']=.5
        elif change=='old':
            o[2]['foe']['hp']=o[3]['foe']['hp']
        else:
            o[-1]['held']=['guard','w']
        assert query(o,9,'pre_roll') is None
    assert query([frame(27032000)],0,'pre_punish') is None
    assert query([frame(5000)],0,'pre_roll') is None
    assert query([frame(9999999)],0,'pre_punish') is None


def test_residual_animation_gates_and_roll_direction():
    a=query([frame(27110,.5,4.,me=RUN_H,us=37.)],0,'roll')
    b=query([frame(27111,.5,4.)],0,'roll',routes='hold')
    assert a['move_f']==1 and a['plans']
    assert all(z['release']>=1. for z in a['plans'])
    assert not b['best']
    locked=query([frame(27110,.5,4.,me=RUN_H,us=32.)],0,'roll')
    assert locked['move_f']==6 and not locked['plans']
    assert query([frame(27110,20.)],0,'roll') is None
    assert query([frame(LIGHT,22.)],0,'punish') is None
    assert query([frame(RUN_H,32.)],0,'punish') is None


def test_cold_sprint_is_not_preloaded():
    o=[frame(RUN_H,h=h,keys=['space']) for h in range(22)]
    c=query(o,0,'punish',routes='back')
    warm=query(o,21,'punish',routes='back')
    assert c['sprint_state']=='charging' and warm['sprint_state']=='preloaded'
    c4=next(m for m in c['plans']if m['release']==4)
    h4=next(m for m in warm['plans']if m['release']==4)
    assert c4['moved']>h4['moved']
    assert not query([frame(LIGHT)],0,'punish',routes='release_s')['plans']
    assert not query([frame(LIGHT,keys=['space'])],0,'punish',routes='release_s')['plans']
    o=[frame(LIGHT,h=h,me=RUN,keys=['s','space']) for h in range(3)]
    for h,r in enumerate(o):r['me']['x']=-.19*h
    z=query(o,2,'punish',routes='release_s')['plans'][0]
    assert z['release']==0 and z['request']==1 and z['start']==2
    assert query(o,2,'punish',routes='hold')['plans'][0]['style']=='sustained_back'


def test_opening_branches_reaction_and_release():
    o=[frame(IDLE,d=2.4)]
    p=[query(o,0,'open',reaction_ms=k)['plans'][0] for k in (0.,150.)]
    assert p[0]['start']==1.5 and p[0]['request']==0
    assert p[1]['retreat_f']-p[0]['retreat_f']==4.5
    assert p[1]['margin']>p[0]['margin']
    assert p[0]['counters'][0]['attack']==LIGHT
    o=[frame(RUN,d=3.1+.19*h,h=h) for h in range(4)]
    z=query(o,3,'open')['plans'][0]
    assert z['already_retreating'] and not z['retreat_f']
    assert query([frame(IDLE,me=LIGHT,us=18)],0,'open')['plans'][0]['release']>=7.
    assert query([frame(IDLE,me=IDLE,us=0.)],0,'open',only_now=True)['plans']==[]


def test_invalid_or_out_of_scope():
    assert query([frame(9999)],0,'punish') is None
    assert query([frame(me=737)],0,'punish') is None
    o=[frame()]
    o[0]['me']['f']=float('nan')
    assert query(o,0,'punish') is None
    with pytest.raises(ValueError):
        query(o,0,'pre_roll',routes=('guard_walk',))
    with pytest.raises(ValueError):
        query(o,0,'open',reaction_ms=-1)


def test_open_intercept_is_separate_from_visible_reaction():
    # If our previous swing has locked out movement, a foe's immediate R1
    # can arrive first. Waiting to see our new blade is a different future.
    o=[frame(IDLE,d=2.,me=RUN_H,us=30.)]
    result=query(o,0,'open',reaction_ms=150.)
    assert result['intercept'] is True
    assert result['reactive_intercept'] is False
    assert not result['best']
    assert result['plans'][0]['counter_risk'][0]['enemy_contact']<result['plans'][0]['counters'][0]['start']+13
    assert result['move_f']==8.


def test_unknown_braking_path_or_short_overlap_not_certified():
    o=[frame(LIGHT,h=h,me=RUN,d=5.2,keys=['space','s']) for h in range(4)]
    for j,z in enumerate(o):
        z['me']['x']=-8.-.19*j
        z['foe']['x']=z['me']['x']+3.36
    q=query(o,3,'punish',routes='release_s')
    assert q['plans']
    assert all('brake_hits_wall' in v['flags'] and not v['feasible'] for v in q['plans'])


def test_variants_test_the_same_pulse():
    p=query([frame(27110,d=4.)],0,'roll',routes='hold')['best']
    assert p
    assert [v['lag_error']for v in p['variants']]==[-.5,0.,.5]
    assert p['variants'][1]['margin']==p['margin']
    assert p['variants'][1]['overlap']==p['overlap']
    with pytest.raises(ValueError):
        query([frame()],0,'punish',lag_errors=(1.,))


def lab(name):
    p=Path(__file__).resolve().parents[1]/'runs/analysis'/name
    if not p.is_file():
        pytest.skip('private raw trace unavailable')
    trace=json.loads(p.read_bytes())['trace']
    o=[]
    for v in trace:
        item=dict(h=v['i'],t=v['t'],mode='combat',gap=False,held=v['held'])
        for k,side in enumerate(('me','foe')):
            a=v['info'][k]
            item[side]=dict(id=v['a'][k],f=v['f'][k],x=v['xz'][k][0],z=v['xz'][k][1],
                            fx=a['facing_x'],fz=a['facing_z'],y=a['position_y'],hp=v['hp'][k],
                            actor=k,lock=a['locked'],valid=v['a'][k] is not None)
        o.append(item)
    return o


def test_real_late_hurt_prefix():
    o=lab('extend25/lab/a/case007.json')
    i=next(i for i,r in enumerate(o) if r['h']==5051)
    assert query(o[:i],i-1,'pre_roll') is None
    q=query(o[:i+1],i,'pre_roll',routes='step')
    assert q['buffered']['hp_h']==5049 and q['buffered']['hp_minus_hurt']==-2
    assert q['move_f']==pytest.approx(18.5)
    assert 'hp_hurt_offset' in q['flags']


def test_real_ordinary_walk_no_guard():
    o=lab('extend25/lab/a/case000.json')
    i=next(i for i,r in enumerate(o) if r['h']==498)
    q=query(o[:i+1],i,'pre_roll',routes='step')
    actual=next(r for r in o if r['h']==516)
    assert actual['foe']['id']==27111
    d=abs(complex(actual['me']['x']-actual['foe']['x'],actual['me']['z']-actual['foe']['z']))
    assert q['move_f']==12
    p=next(p for p in q['plans'] if p['request']==19)
    assert p['predicted_reply_distance']==pytest.approx(d,abs=.10)
    assert p['feasible'] and not q['validated']
    assert not any('guard' in r['held'] for r in o)


def test_real_release_s_and_wall():
    for name,ok in [('first_light/lab/p4/case009.json',True),('first_light/lab/p4/case010.json',False),
                    ('extend25/lab/b/case011.json',None)]:
        o=lab(name)
        i=next(i for i,r in enumerate(o) if r['foe']['id']==LIGHT)
        k=next(k for k in range(i+1,len(o)) if 'space' not in o[k]['held'])-1
        q=query(o[:i+1],i,'punish',routes='release_s')
        p=next(p for p in q['plans'] if p['release']==k-i)
        assert p['feasible'] is ok
        assert p['request']==k-i+1
        if ok is None:
            assert 'brake_hits_wall' in p['flags']
