"""Targeted regressions from the first six V2228 trials."""
from dataclasses import replace
import pytest
from pvpbot2.space_table import Scene,LIGHT,RUN_L,ROLL_L
from pvpbot2 import profile2228b as v

def test_displacement_does_not_double_count_an_incoming_lunge():
    s=Scene(7.708,10020110,RUN_L,7.23,2.,1.,.63,.07,.15,.15)
    assert v.brake_miss(s)
    assert not v.brake_miss(replace(s,distance=3.5))
    assert not v.brake_miss(replace(s,enemy=LIGHT,enemy_f=3.5,distance=5.341))

def test_do_not_veto_a_trade_at_equal_start():
    s=Scene(1.96,ROLL_L,LIGHT,18.5,1.)
    assert v.intercept(s)
    assert not v.intercept(replace(s,enemy=LIGHT+10))
    assert not v.intercept(replace(s,enemy_f=0))
    assert not v.intercept(replace(s,distance=5))

def test_close_threat_still_requires_a_matching_clock(monkeypatch):
    s=Scene(.89,27110,LIGHT+10,20,7.5,-.38,.83,-.01,.01,.06,0.)
    monkeypatch.setattr(v,'_consistent',lambda *args:False)
    assert not v.close_threat(s,0.,None,None)
    monkeypatch.setattr(v,'_consistent',lambda *args:True)
    assert v.close_threat(s,0.,None,None)
    assert not v.close_threat(replace(s,enemy_f=13.),0.,None,None)
    assert not v.close_threat(replace(s,distance=4.),0.,None,None)
