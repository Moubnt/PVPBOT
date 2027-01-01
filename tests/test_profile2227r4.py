from types import SimpleNamespace
import pytest
from pvpbot2.profile2227r4 import outside_at_prefix, Guard
from pvpbot2.profile2227r2 import Guard as PriorGuard
from pvpbot2.space_table import ROLL_L


def case():
    base = dict(animation_speed=1., sample_ended=1., animation_clock_observed=True,
                hp=1500, valid=True, position_z=0.)
    own = dict(base, animation_internal_id=ROLL_L, animation_elapsed_seconds=18.5/30.,
               position_x=4.374,position_y=.347,locked=True,lock_target_observed=True,
               lock_target_handle=5)
    foe = dict(base, animation_internal_id=27110, animation_elapsed_seconds=10.5/30.,
               position_x=0.,position_y=0.,facing_x=-.791,facing_z=.612,local_id=5)
    return dict(sequence=1364,read_ended=1.005,slots=[own,foe])


@pytest.mark.parametrize('role,k,v', [
    (0,'position_x',2.5),(0,'lock_target_handle',6),(0,'locked',False),
    (0,'animation_internal_id',5002),(1,'animation_internal_id',27113),
    (1,'animation_internal_id',27111),(1,'animation_elapsed_seconds',.7),
    (1,'facing_x',.791),(1,'valid',False),(1,'hp',0),
    (1,'sample_ended',.922),(1,'animation_speed',2.)
])
def test_only_outgoing_roll_before_commitment(role,k,v):
    row=case()
    assert outside_at_prefix(row)
    row['slots'][role][k]=v
    assert not outside_at_prefix(row)


def test_roll_direction_is_relative_to_the_enemy():
    row=case()
    row['slots'][1].update(animation_internal_id=27111,facing_x=.791)
    assert outside_at_prefix(row)
    row['external_gap']=True
    assert not outside_at_prefix(row)


@pytest.mark.parametrize('due,active,controlled,version',[
    (True,True,True,2227),(False,True,True,2227),(True,False,True,2227),
    (True,True,False,2227),(True,True,True,2226)])
def test_no_post_dispatch_abort(monkeypatch,due,active,controlled,version):
    monkeypatch.setattr(PriorGuard,'observe',lambda *a:None)
    o=object.__new__(Guard)
    calls=[]
    o.active=active
    o.manager=SimpleNamespace(backend=SimpleNamespace(policy_version=version,emit=lambda *a,**k:None))
    o.prefix_due=lambda:due
    o.abort=lambda reason,release:calls.append((reason,release))
    o.observe(case(),controlled)
    assert calls==([('roll_travel_outside_reset_r1',False)] if due and active and controlled and version==2227 else [])
