import numpy as np

from pvpbot2.spacing_reference import action, metadata


def choose(distance, *, mask=None, free=True, recovery=True, attack_legal=True):
    if mask is None:
        mask=np.ones(27,dtype=bool)
    return action(mask,distance_m=distance,own_free=free,enemy_recovery=recovery,
                  light_combination_allowed=lambda d,s:attack_legal)[0]


def test_inside_prefers_legal_back_roll_then_retreat_without_roll_gate():
    assert choose(2.).tolist()==[3,0,1]
    mask=np.ones(27,dtype=bool);mask[13]=False
    assert choose(2.,mask=mask).tolist()==[3,1,0]


def test_turn_guard_prevents_inventing_an_illegal_reverse():
    mask=np.ones(27,dtype=bool);mask[:9]=False;mask[[0,1,5,8]]=True
    assert choose(2.,mask=mask).tolist()==[5,0,1]


def test_recovery_punish_requires_free_body_range_and_joint_attack_legality():
    assert choose(3.4).tolist()==[0,0,2]
    assert choose(3.4,free=False).tolist()==[3,1,0]
    assert choose(3.4,recovery=False).tolist()==[3,1,0]
    assert choose(3.4,attack_legal=False).tolist()==[3,1,0]
    assert choose(4.2).tolist()==[0,0,0]
    assert choose(4.7).tolist()==[1,1,0]
    assert choose(3.17).tolist()==[3,1,0]


def test_singleton_maintenance_and_cadence_direction_preserved():
    mask=np.zeros(27,dtype=bool);mask[[0,9,12]]=True
    assert choose(1.,mask=mask).tolist()==[0,0,0]
    mask[0]=False;mask[6]=True
    assert choose(4.,mask=mask).tolist()==[6,0,0]
    assert metadata()['reference_is_training_policy'] is False
