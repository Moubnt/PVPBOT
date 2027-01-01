"""Regression tests for the opt-in V2169 fork. No game or hardware I/O."""
from pvpbot2.ground30 import (pursuit_contract, spacing_contract, pursuit, spacing,
                              reweight, adjust, v5)
from pvpbot2.extend27_policy import Snapshot
from pvpbot2.space_table import Scene, RUN, IDLE, LIGHT, ROLL_L
import torch


CFG = dict(edge_m=3.3,drive=6.,entry=.5,carry=.98,brake=.8,neutral=7.)


def case(d, us=RUN, enemy=IDLE, *, f=4., keys=('w','space'), **kw):
    return Snapshot(Scene(d,us,enemy,7.,f,**kw),0.,frozenset(keys)),.74,False


def test_conditional_pressure():
    x=case(5.,our_speed=.11)
    h=spacing(x,-.11)
    a=pursuit(x,h,-.11,CFG)
    b=pursuit(x,h,-.11,CFG,sustained=True)
    assert a[0]>0 and 0<a[1]<b[1]<1 and a[-1]==b[-1]==0
    assert not any(pursuit(x,h,-.11,CFG,stale=True))
    x=case(3.25,our_speed=.12)
    assert pursuit(x,spacing(x,-.12),-.12,CFG)[-1]>.5
    x=case(3.25,our_speed=.11,enemy_speed=-.17)
    assert not pursuit(x,spacing(x,.06),.06,CFG)[-1]
    for x in [case(5.,keys=()),case(4.,enemy=LIGHT),case(4.,enemy=27111),
              case(3.,enemy=ROLL_L),case(4.,committed=True)]:
        assert not any(pursuit(x,spacing(x,.1),.1,CFG))


def test_roll_and_diagonal():
    assert spacing_contract()!=pursuit_contract()
    x=case(2.,us=LIGHT+10,enemy=27111)
    assert adjust(x,.1,spacing(x,.1)).first>.95
    x=case(.65,us=LIGHT+10,enemy=27111,f=8.)
    assert adjust(x,.1,spacing(x,.1))==spacing(x,.1)
    x=case(3.3,us=IDLE,enemy=RUN,enemy_cos=.3,enemy_side=.13,enemy_speed=-.05)
    assert adjust(x,.06,spacing(x,.06)).first>=.62
    assert adjust(x,.0,spacing(x,0.))==spacing(x,0.)


def test_outward_roll_requires_both_cues_and_free_actor():
    from pvpbot2.ground30 import outward_roll, outbound_contract
    assert outbound_contract()!=pursuit_contract()
    opts=dict(enemy=27110,enemy_speed=-.1,enemy_cos=-.4)
    assert outward_roll(case(5.,**opts))
    for override in (dict(enemy=27111),dict(enemy_cos=.95),dict(enemy_speed=.04),
                     dict(f=12.),dict(us=LIGHT),dict(committed=True)):
        assert not outward_roll(case(5.,**(opts|override)))
    assert not outward_roll(case(3.7,**opts))


def test_reset_risk_applies_at_choice_not_after_commitment():
    from pvpbot2.ground30 import entry_risks, entry_contract, outbound_contract
    from pvpbot2.space_table import RUN_H
    assert entry_contract()!=outbound_contract()
    assert entry_risks(case(7.5,us=RUN_H,enemy=RUN,enemy_speed=-.11))==(0.,.985)
    assert entry_risks(case(5.7,us=RUN_H,enemy=RUN,enemy_speed=-.12))==(0.,.985)
    assert entry_risks(case(5.7,enemy=27110,enemy_cos=-.6))==(.985,0.)
    for x in (case(3.7,us=RUN_H,enemy=RUN,enemy_speed=-.17),
              case(5.3,us=RUN_H,enemy=RUN,enemy_speed=-.12),
              case(7.6,us=RUN_H,enemy=RUN,enemy_speed=.11),
              case(5.7,enemy=27110,enemy_cos=.6),
              case(8.,us=RUN_H,enemy=RUN,committed=True),
              case(7.8,us=RUN_H,enemy=LIGHT)):
        assert entry_risks(x)==(0.,0.)


def test_discretionary_distance_and_late_followups():
    from pvpbot2.ground30 import open_range, reach_contract, entry_contract
    from pvpbot2.space_table import RUN_L, RUN_H
    assert reach_contract()!=entry_contract()
    for body in (RUN_H,RUN_L,884040001):
        x=case(3.55,us=body,enemy=27111,enemy_speed=-.14)
        assert open_range(x,.1)==('backroll_after_commit',.97)
        assert open_range(case(1.,us=body,enemy=27111,f=15),.04) is None
    late=case(2.84,us=RUN_L,enemy=27111,f=18.5)
    from dataclasses import replace
    snap,energy,charged=late
    row=Snapshot(replace(snap[0],our_f=25.),snap[1],snap[2]),energy,charged
    assert open_range(row,None)==('late_running_followup',.56)
    assert open_range(late,None) is None
    assert open_range(case(6.8,enemy=ROLL_L),None)[1]>.97
    assert open_range(case(4.6,enemy=ROLL_L),None) is None
    assert open_range(case(6.8,enemy=ROLL_L,committed=True),0.) is None
    assert open_range(case(4.32),0.)[1]>.95
    for gap in (None,-.07,.5):
        assert open_range(case(4.32),gap) is None
    assert open_range(case(4.32,enemy_speed=.12),0.) is None
    assert open_range(case(4.32,our_speed=.13),0.) is None


def test_public_pose_advice_is_conditional():
    from pvpbot2.ground30 import ReachAdapter,INVALID_TOKEN
    import numpy as np
    adapter=object.__new__(ReachAdapter)
    adapter.n_required=20
    adapter.start_data=22
    adapter.history_secs=1.5
    adapter.ids=(None,None,None,IDLE,10022200,LIGHT,27111)
    x=np.zeros(33)
    x[:20]=1
    x[[14,19]]=0
    x[22:]=[3,INVALID_TOKEN,0.,0.,1/3,1/3,.1,0.,1.,1.,4.36/20]
    y=np.array([1,4,1,4,4,4,4,1,1,.04,4.37/20,1,0.,0.,0.])
    assert adapter.unknown_risk(x,y)[0]=='public_ground_separation'
    for index in (0,2,7,8,11):
        z=y.copy()
        z[index]=0
        assert adapter.unknown_risk(x,z) is None
    for index in [0,3,12,14,19,20,21]:
        z=x.copy()
        z[index]=1-z[index]
        assert adapter.unknown_risk(z,y) is None
    y[[1,3,4,5,6]]=6
    x[22]=5
    y[10]=3.95/20
    assert adapter.unknown_risk(x,y)[0]=='public_roll_separation'
    y[1]=4
    assert adapter.unknown_risk(x,y) is None


def test_reweight_respects_masks_legacy_and_grad():
    torch.manual_seed(777)
    raw=torch.randn(7,16,requires_grad=True)
    masks=torch.ones_like(raw,dtype=torch.bool)
    masks[1:,1]=False
    masks[2,0]=False
    masks[3,2]=False
    masks[4,3]=False
    q=raw.masked_fill(~masks,-torch.inf).softmax(-1)
    running=torch.tensor([True]*6+[False])
    a=q.new_tensor([[0.,0.,0.,0.,0.,.98,.85]]).expand(7,-1)
    for stop in (False,True):
        assert torch.equal(v5.reweight(q,masks,a[:,:5],running,stop),reweight(q,masks,a[:,:5],running,stop))
        r=reweight(q,masks,a,running,stop)
        assert torch.allclose(r.sum(1),torch.ones(7))
        assert (r>=0).all() and not r[~masks].any()
        assert torch.equal(q[[0,2,6]],r[[0,2,6]])
        assert torch.equal(q[:,4:],r[:,4:]) and torch.equal(r[:,1],q[:,1])
        if stop:
            assert r[1,2]>q[1,2]
        else:
            assert 0<r[1,3]<q[1,3]
        r[:,0].sum().backward(retain_graph=True)
        assert torch.isfinite(raw.grad).all()
