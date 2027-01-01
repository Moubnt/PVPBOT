"""V2228 gates. Real decisions replayed separately in repair2228/probe.py."""
from dataclasses import replace
import pytest
import torch
from pvpbot2 import profile2228 as p
from pvpbot2.space_table import Scene, LIGHT, RUN, ROLL_L

@pytest.fixture
def first():
    return Scene(.85,LIGHT,27110,17.50,3.,.552,.456,.011,-.027,.145,.023)

def test_followup_at_first_legal_gate(first):
    assert p.opening(first,38)==p.CATCH_LIGHT
    assert p.opening(replace(first,enemy_f=6.999974),38)==0
    assert p.opening(replace(first,us=LIGHT+20,enemy_f=5.5,our_f=18.5),38)==p.CATCH_LIGHT
    assert not p.opening(first,10)

@pytest.mark.parametrize('change',[
    dict(our_f=1.),dict(distance=11.),dict(distance=float('nan')),dict(enemy=RUN),
    dict(committed=True),dict(enemy_f=-.1),dict(enemy_f=15), dict(us=0)])
def test_closed(first,change):
    assert p.opening(replace(first,**change),100)==0

def test_only_legal_choices():
    n=12
    d=object.__new__(p.catch.CatchDistribution)
    d.total_logits=28
    z=torch.zeros(n,20)
    z[:,19]=5
    z[1,0]=z[2,10]=z[3,16]=1
    z[9:,19]=7
    z[10,2]=1
    d.release=z,None
    d.running=torch.arange(n)>=9
    d.sprint_held=torch.ones(n,dtype=torch.bool)
    d.jumping=torch.arange(n)==8
    d._special=lambda u,v:u==0
    d._blocked_for=lambda u,v:torch.arange(n)==7
    d._heavy_blocked_for=lambda v:torch.arange(n)==11
    a=torch.ones(n,28,dtype=torch.bool)
    a[:,13]=False
    a[3,1:9]=False
    a[4,13]=True
    a[5,12]=False
    a[6,14]=False
    before=a.clone()
    mask=p._narrow(d,a)
    assert d.catches==(0,9)
    assert torch.equal(a,before)
    assert torch.equal(a[1:9],mask[1:9]) and torch.equal(a[10:],mask[10:])
    assert mask[0,14] and mask[9,15] and mask[[0,9],12:].sum()==2
    assert not (mask & ~before).any()
    assert torch.equal(d.release[0],z)
