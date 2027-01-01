import pytest

from test_roll_timing_gate import frames, source, slot, NOW
from pvpbot2.roll_timing_gate import (
    THRUST_JUMP_CONTACT_VERSION, LONG_ATTACK_CONTACT_VERSION, evaluate_roll_timing,
)


@pytest.mark.parametrize('animation,phase',[(27033030,.06),(27033050,.10),
                                            (27033230,.20),(27033250,.20)])
def test_only_new_branch_admits_early_jump_contact(frames,animation,phase):
    row=source(slot(10000000,.1),slot(animation,phase))
    old=dict(long_attack_contact_version=LONG_ATTACK_CONTACT_VERSION)
    assert not evaluate_roll_timing(frames,row,NOW,old)['allowed']
    cfg=dict(old,jump_contact_version=THRUST_JUMP_CONTACT_VERSION)
    proof=evaluate_roll_timing(frames,row,NOW,cfg)
    assert proof['allowed'] and proof['requires_outer_mechanical_mask']
    attack,=proof['eligible_target_attack_windows']
    assert attack['first_contact_allowed'] and not attack['whole_segment_coverage']
    assert not attack['predicted_guaranteed_coverage']
    assert not evaluate_roll_timing(frames,source(slot(10000000,.1),slot(animation,phase,observed=False)),NOW,cfg)['allowed']


def test_jump_does_not_open_on_lift_or_change_regular_attacks(frames):
    cfg=dict(jump_contact_version=THRUST_JUMP_CONTACT_VERSION)
    for anim in (10202021,27033070,27032000,884040001,27033250):
        row=source(slot(10000000,.1),slot(anim,.001))
        before=evaluate_roll_timing(frames,row,NOW)
        after=evaluate_roll_timing(frames,row,NOW,cfg)
        assert before['allowed']==after['allowed']
        if anim in (10202021,27033250):
            assert not after['allowed']


def test_coverage_flask_respects_held_direction_and_sprint():
    import numpy as np
    from pvpbot2.frame_coverage_opponent import FrameCoverageOpponent
    controller=FrameCoverageOpponent({'plans':[]})
    logs=[]
    controller.reset(seed=1,round_id=1,emit=logs.append)
    mask=np.zeros(28,dtype=bool)
    mask[[3,10,12,27]]=True
    assert controller.choose(None,mask,now=1.)==(3,1,0)
    mask[0]=True
    assert controller.choose(None,mask,now=1.1)==(0,1,0)
    mask[9]=True
    assert controller.choose(None,mask,now=1.2)==(0,0,15)
    assert [e['event'] for e in logs][-3:]==['coverage_resource_wait']*2+['coverage_resource_choice']
