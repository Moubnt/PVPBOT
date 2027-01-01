import copy
import pytest
from pvpbot2.extended_frames25 import alternatives, proposal, RUN_H, LIGHT, IDLE
from tests.test_light_routes25 import frame, impact


def test_branch_replacement_uses_only_what_was_visible():
    rows=impact()
    old=copy.deepcopy(rows)
    forecast=alternatives(rows,9)
    assert rows==old
    assert {'light.pre_roll','running_heavy.pre_roll','light.pre_punish'} <= set(forecast)
    for k,v in forecast.items():
        if '.pre_' in k:
            assert v['hypothetical'] and v['advisory'] and not v['validated']
    rows.append(frame(27111,.5,1.,h=10))
    assert forecast==alternatives(rows,9)
    assert set(alternatives(rows,10))=={'light.roll','running_heavy.roll'}
    rows[-1]['foe']['id']=27112
    assert set(alternatives(rows,10))=={'light.roll'}


@pytest.mark.parametrize('extra',[
    dict(held=['guard']),dict(guard_reset_commitment={'active':True}),
    dict(pending=True),dict(commit=True),dict(guard_reset_light=True),
    dict(enabled=False),dict(stop_light_pending=True),dict(maintenance=True),
    dict(gap=True)])
def test_no_interruption(extra):
    row=dict(frame(LIGHT,0.,4.8),**extra)
    assert alternatives([row],0)=={}
    assert proposal([row],0)['best'] is None


def test_open_and_attack_branches_distinct():
    assert set(alternatives([frame(IDLE)],0))=={'light.open','running_heavy.open'}
    q=alternatives([frame(RUN_H)],0)
    assert 'light.punish' in q and 'light.open' not in q
    assert q['light.punish']['strength']=='observed'


def test_direct_choice_not_rounded_from_an_unreachable_time():
    row=frame(LIGHT,0.,4.75)
    opt=proposal([row],0)
    assert opt==proposal([row,None],0)
    assert opt['best'] and opt['best']['across_lags']
    assert opt['best']['intent_f']==opt['best']['release']
    assert opt['advisory'] and not opt['validated']
    for label in ('action','reward','mask','bonus'):
        assert label not in opt


def test_wall_risk_considers_blade_laterally_not_only_running_actor():
    from pvpbot2.frame_review25 import context
    a=frame(LIGHT,0.,3.46)
    assert not context(a)['uncertain']
    a['foe']['z']=a['me']['z']=-17.31
    b=copy.deepcopy(a)
    note=context(a)
    assert note['uncertain'] and note['reason']=='weapon_near_boundary'
    assert a==b
    a['foe']['y']+=.34
    assert context(a)['reason']=='unverified_map_or_height'


def test_earlier_reply_changes_backrun_room_but_not_past_inputs():
    from pvpbot2.advantage_window25 import reversal_band
    rows=impact()
    # At h8 the original hit is already observed and recovery is not over.
    assessment=reversal_band(rows,8)
    assert assessment is not None
    assert assessment['distance_m'][0]<assessment['distance_m'][1]
    assert not assessment['validated'] and assessment['advisory']
    assert assessment==reversal_band(rows[:9],8)
    assert reversal_band(rows,7) is None
    rows[8]['commit']=True
    assert reversal_band(rows,8) is None
