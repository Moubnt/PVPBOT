from copy import deepcopy
import pytest
from pvpbot2.first_light_guide import FirstLightGuide, IDLE, RUN_H, LIGHT


def state(a=LIGHT, d=4.6, f=0., h=0):
    def body(k, x, face):
        return dict(id=k, f=f, x=x, z=-8., fx=face, fz=0., y=-2.562, valid=True,
                    hp=2000, lock=True, actor=face)
    return dict(me=body(IDLE,0.,1), foe=body(a,d,-1), mode='combat',
                t=h/30, h=h, gap=False, held=[])


@pytest.fixture
def g():
    return FirstLightGuide()


def test_half_open_gates(g):
    for a,lo,hi in ((LIGHT,17,22),(RUN_H,19,32),(27110,16.5,20),(27111,16.5,20)):
        z=g.scan([state(a)],0)
        assert z['opportunity']==[lo,hi] and z['attack']==LIGHT and z['advisory']
        assert all(lo<=t<hi for p in z['plans'] for t in p['contact_phase'])
        assert all(p['overlap']>0 and (p['clearance'] is None or p['clearance']>0)
                   for p in z['plans'] if p['feasible'])
    assert g.scan([state(a=LIGHT,f=22)],0) is None


def test_defer_unknown_and_out_of_scope(g):
    for aid in (27032010,27032200,27033240,27032300,777):
        assert g.scan([state(aid)],0) is None
    for key in ('gap','commit'):
        assert g.scan([dict(state(),**{key:True})],0) is None
    s=state()
    s['me']['lock']=False
    assert g.scan([s],0) is None
    s=state()
    s['foe']['f']=float('nan')
    assert g.scan([s],0) is None


def test_reaction_and_cold_use_separate_clocks(g):
    obs=[state(IDLE,d=2.4)]
    a,b=(g.opener(obs,0,reaction_ms=k)for k in (0,150))
    assert b['command_delay']-a['command_delay']==4.5
    assert b['margin']>a['margin']
    assert g.opener(obs,0,motion='cold')['route_wait']==b['route_wait']+2
    assert g.opener([state(27110)],0) is None


def test_direction_and_wall(g):
    front=g.scan([state(27110,4.)],0,routes=('hold',))
    back=g.scan([state(27111,4.)],0,routes=('hold',))
    assert any(u['feasible']for u in front['plans'])
    assert not any(u['feasible']for u in back['plans'])
    s=state(27111,8.7)
    assert 'wall' in g.scan([s],0)['flags']


def test_hurt_requires_evidence_and_uses_two_gates(g):
    o=[state(IDLE,1.,0.,0),state(5000,1.,0.,1),state(5000,1.1,1.,2)]
    for j,v in enumerate(o):
        v['me'].update(id=LIGHT,f=14+j)
    assert not g.followup(o,2,'roll')
    for v in o[1:]:
        v['foe']['hp']=1750
    early=g.scan(o,2,buffered='r1')
    late=g.scan(o,2,buffered='roll')
    assert early['buffered']['advantage']<late['buffered']['advantage']
    assert early['earliest_movement']==late['earliest_movement']==6.
    assert all(p['request']>=6 for p in late['plans'])
    o[1]['gap']=True
    assert g.scan(o,2,buffered='roll') is None


def test_prefix_only_no_actions(g):
    o=[state(LIGHT,4.55,.5,0)]
    prev=deepcopy(o)
    result=g.scan(o,0)
    assert result['plans'] and o==prev
    assert result==g.scan(o+[{'not_a_frame':True}],0)
    assert not any(k in result for k in ('mask','tactic','decision','reward'))


def test_release_s_is_not_a_cold_tap(g):
    assert not g.scan([state()],0,routes=('release_s',))['plans']
    s=state()
    s['me'].update(id=10020210,f=9.)
    s['held']=['space','s']
    o=[deepcopy(s),deepcopy(s)]
    o[1].update(h=1,t=1/30)
    o[1]['me']['x']=-.19
    a=g.scan(o,1,routes=('release_s',))['plans']
    assert a and a[0]['light_command']==a[0]['request']+1
    assert g.scan(o,1,routes=('hold',))['plans'][0]['style']=='sustained_back'

def test_prepared_early_reply_is_conditional(g):
    from pvpbot2.first_light_buffer import immediate_reply
    o=[state(IDLE,2.5,0.,0),state(5000,2.55,0.,1),state(5000,2.6,1.,2),state(5000,2.7,2.,3)]
    for j,v in enumerate(o):
        v['me'].update(id=LIGHT,f=16+j)
        if j:v['foe']['hp']=1750
    r=immediate_reply(g,o,3)
    assert r==immediate_reply(g,o+[{}],3)
    assert immediate_reply(g,o,1) is None
    assert r['advisory'] and all(m['start_phase']==m['release_phase']+2 for m in r['rows'])
    assert all(m['tested_scenarios']==12 for m in r['rows'])
    assert any(m['uncertain'] for m in r['rows'])
    assert immediate_reply(g,[state()],0) is None
