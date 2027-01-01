"""Verify release advice on the final tactical branch, before sampling."""
import pytest
import torch
from sb3_contrib.common.maskable.distributions import MaskableCategorical

from pvpbot2.pressure29 import PressureDistribution
from pvpbot2.release2226 import ReleaseDistribution, RISK_RETAIN
from pvpbot2.tactic_actions import Tactic as T


@pytest.fixture
def scenario(monkeypatch):
    # Use a uniform, legal starting distribution. Both generations of release
    # gates, their wait-mass transfer and their lazy evaluation stay real.
    def neutral(self, logits, masks, **kwargs):
        return MaskableCategorical(logits=logits, masks=masks)

    monkeypatch.setattr(PressureDistribution, '_tactic_categorical', neutral)
    def run(flags, *, running=False, stopped=False, lazy=False, forced=None):
        d = object.__new__(ReleaseDistribution)
        n=len(flags)
        d.running=torch.full((n,),running)
        d.jumping=torch.zeros(n,dtype=torch.bool)
        d.lazy_conditional_inference=lazy
        z=torch.zeros((n,16))
        for i,cols in enumerate(flags):
            z[i,list(cols)]=1
        d.release=(z,torch.zeros(7))
        mask=torch.ones((n,len(T)),dtype=torch.bool)
        if forced is not None:
            mask[forced]=False
            mask[forced,T.ROLL]=True
        q=d._tactic_categorical(torch.zeros_like(mask,dtype=torch.float32),mask,
                                defer=lazy,stop_light=stopped).probs
        torch.testing.assert_close(q.sum(1),torch.ones(n))
        assert q[:,T.JUMP].eq(0).all()
        return q
    return run


@pytest.mark.parametrize('lazy',[True,False])
def test_interrupt_and_fire_start_never_block_releases_or_change_legal_roll(scenario,lazy):
    clear,block,soft,forced=scenario([[],[0,1,2,11],[12,13,14,15],[0,1,2,11]],
                                      lazy=lazy,forced=3)
    attacks=[T.LIGHT,T.HEAVY_TAP,T.HEAVY_HOLD,T.SKILL_TAP,T.SKILL_HOLD]
    for column in attacks:
        assert clear[column]>0 and block[column]==0
        torch.testing.assert_close(soft[column],clear[column]*RISK_RETAIN)
    for column in (T.HEAVY_RELEASE,T.SKILL_RELEASE,T.GUARD_RELEASE,T.ROLL):
        torch.testing.assert_close(block[column],clear[column])
        torch.testing.assert_close(soft[column],clear[column])
    assert forced[T.ROLL]==1
    torch.testing.assert_close(block[T.NONE],clear[T.NONE]+clear[attacks].sum())


@pytest.mark.parametrize('running,stopped',[(True,False),(False,False),(True,True)])
def test_correct_light_branch(scenario,running,stopped):
    q=scenario([[],[0],[1],[12],[13]],running=running,stopped=stopped)
    index=2 if running and not stopped else 1
    assert q[index,T.LIGHT]==0
    torch.testing.assert_close(q[index+2,T.LIGHT],q[0,T.LIGHT]*RISK_RETAIN)
    torch.testing.assert_close(q[3-index],q[0])
    torch.testing.assert_close(q[5-index],q[0])
