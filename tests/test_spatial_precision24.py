from pvpbot2.spatial_precision import PhysicalTable, LIGHT, RUN, IDLE
import pytest


def row(k,f=0,x=3.5,j=0):
    def actor(a,b):
        return dict(id=a,f=f,x=b,z=-8.,fx=1 if b==0 else -1,fz=0.,y=-2.562,
                    valid=True,actor=int(bool(b)))
    return dict(me=actor(IDLE,0.),foe=actor(k,x),h=j,t=j/30,gap=False,mode='combat')


def test_warm_and_cold_are_distinct():
    t=PhysicalTable()
    o=[row(LIGHT,22.)]
    hot=t.route(o,0)
    assert abs(hot.displacement(7)-.6159)<1e-5
    assert abs(hot.displacement(11)-1.3861)<1e-5
    assert hot.displacement(16)-hot.displacement(15)==pytest.approx(.1915)
    assert t.route(o,0,mode='cold').displacement(7)<hot.displacement(7)
    assert t.route([row(LIGHT,17.)],0).wait==5.
    assert t.route([row(999999)],0) is None


def test_roll_and_wall_prefix():
    t=PhysicalTable();o=[row(27111,3,8.7)]
    p=t.attack(o,0,'me',LIGHT,roll=True,start=2.)
    assert 'wall'in p['flags']
    assert all(16.5<=v['t']+3<20 for v in p['samples'])
    o.append(row(27111,15.,3.1,1))
    assert p==t.attack(o,0,'me',LIGHT,roll=True,start=2.)
    assert t.attack(o,0,'me',LIGHT,start=2.) is None
    assert t.route([row(IDLE,0,8.7)],0).at(25).real==pytest.approx(9.34)


def test_active_and_lateral():
    t=PhysicalTable()
    assert t.margin(LIGHT,16,2.4+0j,1+0j)>0
    assert t.margin(LIGHT,16,2.4+1.3j,1+0j)<0
    with pytest.raises(ValueError):
        t.margin(LIGHT,17,2+0j,1+0j)
    with pytest.raises(ValueError):
        t.catch_windows([row(27111)],0,'me',LIGHT,earliest=0,lag=1.5,interval=0)
