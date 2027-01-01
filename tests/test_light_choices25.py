"""Regression coverage for the current two-ply scope, separate from the old table."""
from copy import deepcopy
import pytest

from pvpbot2.first_light_guide import FirstLightGuide
from pvpbot2.light_choices25 import LightChoices25, LIGHT, RUN_H, ROLL_L, HEAVY_HURT
from pvpbot2.light_prebuffer25 import LightPrebuffer25, HEAVY_BACKROLL

@pytest.fixture(scope='module')
def guide():
    return LightChoices25()


def prefix(a=RUN_H, hurt=5204):
    def body(actor,k,f,x,hp):
        return dict(actor=actor, id=k, f=f, valid=True, hp=hp, x=x,
                    z=-8., y=-2.562, fx=1. if actor==1 else -1., fz=0., lock=True)
    return [dict(h=i,t=i/30.,mode='combat',gap=False,
                 me=body(1,a,(18. if a==RUN_H else 14.)+i,0.,2600),
                 foe=body(2,hurt if i else 10000000,max(0.,i-1.),1.1+.05*i,2500 if i else 2887),
                 held=['space','w'],pending={},enabled=True)
            for i in range(4)]


@pytest.mark.parametrize('source', [LIGHT, ROLL_L])
def test_short_hurt_has_no_walk_catch(guide,source):
    o=prefix(source,5001)
    q=guide.choices(o,3)
    assert q['guard_reset']['context_only']
    assert q['walk_catch'] is None and guide.followup(o,3,'roll') is None
    assert guide.scan(o,3,buffered='roll',guard_walk=True) is None
    assert q['retreat'] and q['retreat']['plans']
    assert all(u['route'] in ('release_s','back') for u in q['retreat']['plans'])
    assert guide.scan(o,3,buffered='r1',routes=('forward','step')) is None


@pytest.mark.parametrize('hurt',HEAVY_HURT)
def test_running_heavy_has_a_genuine_alternative(guide,hurt):
    o=prefix(RUN_H,hurt)
    old=deepcopy(o)
    q=guide.choices(o,3)
    c=q['walk_catch']
    assert c['target']==27111 and c['attack']==LIGHT
    assert q['guard_reset']['existing_option'] and q['retreat']
    assert c['earliest_movement']==17.   # ordinary F38
    assert 'must_release_sprint' in c['flags']
    assert c['plans'] and c['advisory']
    assert all(t['route']=='step' and t['request']>17 for t in c['plans'])
    assert all(16.5<=f<20 for t in c['plans'] for f in t['contact_phase'])
    assert guide.scan(o,3,buffered='roll',routes=('hold','back')) is None
    early=guide.choices(o,3,guard_walk=True)['walk_catch']
    assert early['earliest_movement']==12.   # guard gate F33
    assert early['buffered']['advantage']==pytest.approx(c['buffered']['advantage']+5)
    assert 'requires_guard_without_fast_reset' in early['flags']
    assert c['predicted_roll_gap']>=.849 and early['predicted_roll_gap']>=.849
    assert o==old and guide.choices(o+[{'unread':True}],3)==q


def test_precommit_not_a_free_choice(guide):
    for field in ('commit','pending','guard_reset_light','stop_light_commitment'):
        o=prefix()
        o[-1][field]=True
        q=guide.choices(o,3)
        assert q['walk_catch'] is None and q['retreat'] is None
        assert q['guard_reset']['committed']==(field=='commit')


def test_no_hit_no_guess(guide):
    o=prefix()
    o[0]['foe']['hp']=2500
    assert not any(guide.choices(o,3).values())
    for key,v in [('gap',True), ('h',12)]:
        o=prefix()
        o[2][key]=v
        assert not any(guide.choices(o,3).values())
    o=prefix()
    o[2]['me']['id']=LIGHT
    assert not any(guide.choices(o,3).values())
    assert not any(guide.choices(prefix(LIGHT,5204),3).values())


def test_neutral_direct_calls_reproduce_the_frozen_guide(guide):
    old=FirstLightGuide()
    assert guide.parent_digest==old.digest and guide.digest!=old.digest
    for move in (LIGHT,RUN_H,27111):
        o=prefix()
        o[-1]['me'].update(id=10000000,f=0.)
        o[-1]['foe'].update(id=move,f=1.)
        assert guide.scan(o,3)==old.scan(o,3)
        assert guide.opener(o,3)==old.opener(o,3)


def test_conditioned_rear_roll_isolated(guide):
    custom=LightPrebuffer25()
    assert custom.choices_digest==guide.digest!=custom.digest
    old=guide.ph.roll.curves.copy()
    assert HEAVY_BACKROLL[18]==pytest.approx(2.8134)
    o=prefix()
    before=guide.choices(o,1,guard_walk=True)
    out=custom.choices(o[:2],1,guard_walk=True)
    assert out['retreat']==before['retreat']
    assert out['guard_reset']==before['guard_reset']
    assert out['walk_catch']['buffered']['roll_curve']=='host_foe_after_running_heavy'
    assert out['walk_catch']['plans']!=before['walk_catch']['plans']
    for aid in (27110,27112,27113):
        assert custom.choices(o,1,roll_id=aid)==guide.choices(o,1,roll_id=aid)
    assert custom.ph.roll.curves==guide.ph.roll.curves==old
    assert guide.choices(o,1,guard_walk=True)==before
    # An early valid observation may be analysed even if a later one is
    # invalid. That later observation itself must not issue a fresh plan.
    o[3]['foe'].update(valid=False,f=None,id=None)
    assert custom.choices(o,1,guard_walk=True)==out
    assert custom.scan(o,3,buffered='roll',guard_walk=True) is None
    o[3]['foe'].update(valid=True,id=27111,f=1.)
    o[3]['me'].update(id=10000000,f=1.)
    assert custom.scan(o,3)==guide.scan(o,3)
