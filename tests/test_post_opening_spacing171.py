from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from pvpbot2.full_pvp_env import FullPVPBackend
from pvpbot2.boundary_ppo import ExternalInterruption
from tests.test_opening_flame_spear import row


@pytest.mark.parametrize('target', [4., 6.])
@pytest.mark.parametrize('changed_hp,distance,buff,held,ok', [
    (False, 3.9, 30., [], True),
    (True, 3.9, 30., [], False),
    (False, 2., 30., [], False),
    (False, 3.9, 0., [], False),
    (False, 3.9, 30., ['s'], False),
])
def test_post_buff_placement_preserves_damage_and_requires_real_ready_state(target,changed_hp,distance,buff,held,ok):
    b=object.__new__(FullPVPBackend)
    before=row(0,hp=(70,100));before['test_distance']=2.
    before['slots'][1]['fire_spear_buff_remaining']=35.
    after=deepcopy(before);after['test_distance']=distance+target-4.
    after['slots'][1]['fire_spear_buff_remaining']=buff
    after['input']['held']=held
    if changed_hp:after['slots'][0]['hp']=100
    b.local=SimpleNamespace(row=before, start_maintenance=Mock(),
        maintenance_done=Mock(return_value=True),finish_maintenance=Mock(return_value={'success':True}))
    b.defense_start_distance=target
    b._distance=lambda r:r['test_distance']
    b._wait=lambda condition,timeout:condition()
    b._settle_defense_positioning=lambda:setattr(b.local,'row',after)
    b.emit=Mock()
    with patch('pvpbot2.full_pvp_env.time.perf_counter',return_value=before['read_ended']):
        if ok:
            p=b._prepare_post_opening_spacing()
            assert p['hp_before']==p['hp_after']==[70,100]
            assert not p['reset_or_heal_called'] and not p['trainable']
        else:
            with pytest.raises(ExternalInterruption,match='post_opening_spacing'):
                b._prepare_post_opening_spacing()
    b.local.start_maintenance.assert_called_once_with('prepare_spacing',target_distance=target)


def test_cli_optin_no_silent_change_to_old_comparisons():
    from scripts.train_live import parser
    assert not parser().parse_args([]).post_opening_spacing
    assert parser().parse_args(['--post-opening-spacing']).post_opening_spacing


@pytest.mark.parametrize('second_distance,changed_hp,ok', [(3.55,False,True),(3.76,False,False),(3.55,True,False)])
def test_small_settled_drift_has_one_bounded_correction_without_loosening_tolerance(second_distance,changed_hp,ok):
    b=object.__new__(FullPVPBackend)
    before=row(0,hp=(70,100));before['test_distance']=2.
    before['slots'][1]['fire_spear_buff_remaining']=35.
    first=deepcopy(before);first['test_distance']=3.76
    second=deepcopy(first);second['test_distance']=second_distance
    if changed_hp:second['slots'][0]['hp']=69
    b.local=SimpleNamespace(row=before,start_maintenance=Mock(),maintenance_done=Mock(return_value=True),
                           finish_maintenance=Mock(return_value={'success':True}))
    b.defense_start_distance=3.5;b._distance=lambda r:r['test_distance']
    b._wait=lambda condition,timeout:condition();b.emit=Mock()
    observations=iter([first,second])
    b._settle_defense_positioning=lambda:setattr(b.local,'row',next(observations))
    with patch('pvpbot2.full_pvp_env.time.perf_counter',return_value=before['read_ended']):
        if ok:
            proof=b._prepare_post_opening_spacing()
            assert proof['tolerance_m']==.25 and len(proof['attempts'])==2
            assert proof['hp_before']==proof['hp_after']==[70,100]
            assert not proof['trainable'] and not proof['reset_or_heal_called']
        else:
            with pytest.raises(ExternalInterruption,match='post_opening_spacing'):
                b._prepare_post_opening_spacing()
    assert b.local.start_maintenance.call_count==2
