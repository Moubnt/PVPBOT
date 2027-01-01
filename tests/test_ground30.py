"""No game access. Check the mirror hint contract and conditional support."""
import pytest
import torch

from pvpbot2.extend27_policy import Snapshot
from pvpbot2.ground30 import (BEFORE, DISPATCH, advise, reweight,
                              verify_pre_dispatch_build)
from pvpbot2.pressure29 import Pressure
from pvpbot2.space_table import Scene, RUN, IDLE, LIGHT, ROLL_L, RUN_H


def row(d, us, foe, a=0., b=0., height=0., **kw):
    return Snapshot(Scene(d,us,foe,a,b,**kw),height,frozenset({'space'})), .8, True


def test_source_compatibility_is_exact():
    verify_pre_dispatch_build(Pressure().digest, BEFORE)
    with pytest.raises(ValueError):
        verify_pre_dispatch_build('0'*64, BEFORE)
    with pytest.raises(ValueError):
        verify_pre_dispatch_build(DISPATCH, '1'*64)


def test_only_apply_to_supported_stun_interval():
    assert advise(row(3.68,5001,5000,8,8.5),0).first > 0
    for d, a, b in [(1.7,8,8),(3.1,4,7),(3.7,7,14)]:
        assert advise(row(d,5001,5000,a,b),0).first == 0
    assert advise(row(3.68,5001,5000,8,8.5,height=.25),0).first == 0


def test_retreat_requires_visible_motion():
    outward = row(2.71,10020113,RUN,0,4.5,enemy_speed=-.10,enemy_side=.119,enemy_cos=.26)
    assert 0 < advise(outward,.07).first < .5
    assert advise(outward,-.02).first == 0
    assert advise(outward,.07,stale=True).press == 0
    assert advise(row(2.71,IDLE,IDLE),.14).first == 0
    assert advise(row(3.4,IDLE,RUN,enemy_speed=.065),.10).first == 0
    assert advise(row(3.2,IDLE,27111),.10).first == 0
    assert advise(None,.30).first == 0


@pytest.mark.parametrize('foe,near,far,frame', [(ROLL_L,3.3,4.,0.),(LIGHT,3.2,4.4,2.),(RUN_H,4.1,6.5,5.)])
def test_do_not_turn_far_punish_into_roll(foe,near,far,frame):
    assert advise(row(near,IDLE,foe,b=frame),0).exposed>0
    assert advise(row(far,IDLE,foe,b=frame),0).exposed==0
    assert advise(row(near,IDLE,foe,b=19),0).exposed==0


def test_probability_change_respects_running_and_committed_branches():
    logits = torch.randn(6,16,requires_grad=True)
    masks = torch.zeros_like(logits,dtype=torch.bool)
    masks[:,[0,2,3,10,12]]=True
    masks[0,1]=True
    masks[1]=False
    masks[1,2]=True
    probs=logits.masked_fill(~masks,-torch.inf).softmax(1)
    advice=torch.tensor([[0,.76,0,0],[.75,0,0,0],[.8,0,0,0],
                         [.8,0,0,0],[0,0,0,.6],[0,0,0,0]])
    run=torch.tensor([False,False,True,False,False,False])
    result=reweight(probs,masks,advice,run,False)
    assert torch.equal(result>0,masks)
    torch.testing.assert_close(result.sum(1),torch.ones(6))
    assert result[0,1]>probs[0,1] and result[0,2]<probs[0,2]
    torch.testing.assert_close(result[:,[3,10]],probs[:,[3,10]])
    torch.testing.assert_close(result[[1,2,5]],probs[[1,2,5]])
    assert result[3,0]>probs[3,0] and result[4,12]<probs[4,12]
    assert reweight(probs,masks,advice,run,True)[2,2]<probs[2,2]
    result[:,2].log().mean().backward()
    assert torch.isfinite(logits.grad).all()
