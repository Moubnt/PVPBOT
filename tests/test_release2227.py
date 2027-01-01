import pytest
import torch
from types import SimpleNamespace
from sb3_contrib.common.maskable.distributions import MaskableCategorical
from pvpbot2.pressure29 import PressureDistribution
from pvpbot2.release2227 import ReleaseDistribution, scores
from pvpbot2.readout2227 import reset_veto
from pvpbot2.guard_reset_option import GuardResetOption, INTENT_VERSION
from pvpbot2.tactic_actions import Tactic as T

@pytest.mark.parametrize('lazy',[True,False])
@pytest.mark.parametrize('run,stop,idx',[(True,False,1),(False,False,0),(True,True,0),(False,True,0)])
def test_conditional(monkeypatch,lazy,run,stop,idx):
    def initial(self,logits,masks,**kwargs):
        return MaskableCategorical(logits=logits,masks=masks)
    monkeypatch.setattr(PressureDistribution,'_tactic_categorical',initial)
    d=object.__new__(ReleaseDistribution)
    n=10
    d.running=torch.full((n,),run)
    d.jumping=torch.zeros(n,dtype=torch.bool)
    d.lazy_conditional_inference=lazy
    z=torch.zeros((n,19))
    z[:,12:16]=1
    z[:,18]=1
    z[1,idx]=1
    z[2,1-idx]=1
    z[3,16]=1
    z[4,2]=z[4,11]=1
    z[5,12:16]=.29
    z[6,17]=1
    z[7:,0:3]=1
    z[7:,11]=1
    d.release=z,torch.zeros(7)
    mask=torch.ones((n,len(T)),dtype=torch.bool)
    mask[7:]=False
    mask[7,T.ROLL]=mask[8,T.GUARD_RELEASE]=mask[9,T.SKILL_RELEASE]=True
    q=d._tactic_categorical(torch.zeros_like(mask,dtype=torch.float32),mask,
                             defer=lazy,stop_light=stop).probs
    torch.testing.assert_close(q.sum(1),torch.ones(n))
    assert q[:,T.JUMP].eq(0).all()
    assert q[1,T.LIGHT]==0 and q[2,T.LIGHT]>0
    assert bool(q[3,T.LIGHT]==0) is stop
    assert not q[4,[3,4,6,7]].any()
    assert q[4,5]>0 and q[4,8]>0
    assert not q[6,T.GUARD_HOLD] and q[6,T.GUARD_RELEASE]>0
    torch.testing.assert_close(q[5,[2,3,4,6,7]],q[0,[2,3,4,6,7]]*.29)
    torch.testing.assert_close(q[:7,T.ROLL],q[0,T.ROLL].expand(7))
    assert q[7,1]==q[8,11]==q[9,8]==1

@pytest.mark.parametrize('d,pts,blocked',[(7.,100,True),(2.,7,True),(2.,33,False),(4.,11,False)])
def test_last_reset_choice(d,pts,blocked):
    side=dict(position_x=0.,position_z=1.,valid=True,stamina_raw=pts)
    assert bool(reset_veto({'slots':[side,dict(side,position_x=d)]})) is blocked

def test_release_readout_reserve_is_local():
    weights=[0.,0.,0.,0.,0.,-1.,3.]
    assert scores(None,75,weights)[0]==[1.,1.,1.]
    assert 0<scores(None,12,weights)[0][0]<1.
    assert 0<scores(None,12,weights)[0][1]<.10
    assert scores(None,30,weights)[0][0]==1.
    assert scores(None,30,weights)[0][2]<1.

@pytest.mark.parametrize('version,expected',[(2226,True),(2227,False)])
def test_precommit_reset_scope(monkeypatch,version,expected):
    import pvpbot2.guard_reset_option as g
    b=SimpleNamespace(policy_version=version,emit=lambda *args,**kw:None)
    opt=GuardResetOption(SimpleNamespace(backend=b,guard_active=False),version=INTENT_VERSION)
    opt.active=dict(source_started_at=4.,source_animation_id=27032000,block_s=.55,actor_id=17,
                    light_request_id=None,guard_dispatched=False)
    monkeypatch.setattr(g,'_clock',lambda *a:dict(animation_id=27032000,sample_ended=4.54,elapsed_s=.54))
    monkeypatch.setattr(opt,'prefix_due',lambda:True)
    slot=dict(position_x=0.,position_z=0.,valid=True,stamina_raw=70,local_id=17)
    row=dict(read_ended=4.54,input=dict(enabled=True),slots=[slot,dict(slot,position_x=6.)])
    opt.observe(row,True)
    assert bool(opt.active) is expected
