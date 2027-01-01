"""Prefix and timing checks. No live game required."""
from pvpbot2.roll_motion24 import RollMotion
import math

def sample(x=0,z=-8,a=27111,f=2,t=2,heading=(1.,0.)):
    def actor(x,z,i,a):
        return dict(x=x,y=-2.562,z=z,id=a,f=f,fx=heading[0],fz=heading[1],
                    actor=i,valid=True)
    return dict(me=actor(0,-5,1,10000000),foe=actor(x,z,2,a),
                h=t,t=t/30,mode='combat',gap=False)

def test_admission():
    tab=RollMotion()
    assert tab.predict([],0) is None
    assert tab.predict([sample()],-1) is None
    for v in [sample(a=27032000),sample(f=math.nan),sample(heading=(0.,0.)),sample(f=20)]:
        assert tab.predict([v],0) is None
    assert tab.predict([sample()],0,target_f=22) is None

def test_side():
    tab=RollMotion()
    for k,(u,w)in enumerate(((1,0),(-1,0),(0,1),(0,-1))):
        obs=[sample(a=27110+k,t=t,f=t)for t in (0,1,2)]
        v=tab.predict(obs,2)
        assert v['heading_x']==u and v['heading_z']==w
        assert tab.predict(obs+[sample(x=math.nan)],2)==v
        assert tab.track(obs,2).at(2)['dx']==0
        assert tab.track(obs,2).at(21)['phase']==2
        assert abs(math.hypot(v['toward'],v['lateral'])-math.hypot(v['dx'],v['dz']))<1.e-7

def test_clipping():
    obs=[sample(x=-9.2,t=t,f=t)for t in (0,1,2)]
    tab=RollMotion()
    v=tab.predict(obs,2)
    assert v['x']==-9.34 and 'wall' in v['flags']
    assert RollMotion(arena=None).predict(obs,2)['x']<-9.34
    obs[1]['gap']=True
    assert 'first_remote' in tab.predict(obs,2)['flags']
    obs[2]['gap']=True
    assert tab.predict(obs,2) is None
