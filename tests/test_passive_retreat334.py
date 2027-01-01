from types import SimpleNamespace
from copy import deepcopy
import numpy as np
import pytest

from pvpbot2.passive_retreat_opponent import PassiveRetreatOpponent, STYLE, VERSION
from pvpbot2.input_runtime import DIRECTIONS
from scripts.run_duel_selfplay import phase_command, phase_sequence


def choose(distance, *, roll=False, light=True, directions=range(9)):
    policy = PassiveRetreatOpponent(dict(style=STYLE, version=VERSION, attack_distance_m=4.0))
    events=[]
    policy.reset(seed=7,round_id='r',emit=events.append)
    policy.observe({'slots':[]},None)
    mask=np.zeros(28,dtype=bool);mask[list(directions)]=True;mask[[9,12]]=True
    mask[13],mask[14]=roll,light
    before=mask.copy()
    a=policy.choose(SimpleNamespace(_distance=lambda row:distance),mask,now=1.)
    assert np.array_equal(mask,before)
    assert all(mask[i] for i in (a[0],9+a[1],12+a[2]))
    return a,events


@pytest.mark.parametrize('distance',[0.2,3.99,4.0])
def test_no_close_attack_and_no_roll_without_frame_permission(distance):
    assert choose(distance,roll=False)[0]==(0,0,0)
    a,_=choose(distance,roll=True)
    assert DIRECTIONS[a[0]]==('s',) and a[2]==1


def test_far_attack_requires_strict_distance_and_original_permission():
    assert choose(4.001)[0]==(0,0,2)
    assert choose(4.001,light=False)[0]==(0,0,0)
    assert choose(7.,roll=True)[0]==(0,0,2)
    assert choose(4.)[0]==(0,0,0)


def test_only_legal_back_diagonals_and_no_forward_roll_fallback():
    for legal,expected in [([0,6],6),([0,7],7),([0,1],0)]:
        a,_=choose(2.,roll=True,directions=legal)
        assert a==(expected,0,1 if expected else 0)


def test_pending_direction_owner_is_kept_without_new_tactic():
    assert choose(2.,roll=False,light=False,directions=[3])[0]==(3,0,0)


def test_unknown_distance_is_not_a_safe_zero():
    with pytest.raises(ValueError): choose(float('nan'))


def test_rule_phase_is_separate_from_frozen_pool_and_other_learner():
    plan=dict(configuration='cfg',roll_timing_configuration='roll',handoff='handoff',
        anchor_bundle='anchor',attack_whiff_cost_hp=80,
        updates=dict(adversary=2,main_anchor=4,main_adversary=4,main_rule=2),
        rule_opponent=dict(style=STYLE,bundle='immutable_rule'))
    ledger=dict(main_checkpoint='main1176',adversary_checkpoint='adv1101',adversary_bundle='peer')
    before=deepcopy(ledger)
    _,role,args=phase_command(plan,ledger,'main_rule',19,1800)
    assert role=='main' and args[args.index('--source')+1]=='main1176'
    assert args[args.index('--opponent-rotation')+1]==STYLE
    assert args[args.index('--frozen-opponent-bundle')+1]=='immutable_rule'
    assert args[args.index('--opponent-update-counts')+1]=='2'
    assert phase_sequence(plan)==('adversary','main_anchor','main_adversary','main_rule')
    assert phase_sequence({})==('adversary','main_anchor','main_adversary')
    assert ledger==before
