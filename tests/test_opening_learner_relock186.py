"""The already confirmed opening is not repeated when the learner loses lock."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock, patch
import threading
import pytest
from pvpbot2.full_pvp_env import FullPVPBackend
from pvpbot2.live_env import ExternalInterruption
from tests.test_opening_flame_spear import row, run, success_rows


@pytest.mark.parametrize('case', ['success','still_unlocked','changed_before','changed_after',
                                  'stale_before','user_stop','buff_expired','peer_changed'])
def test_one_post_opening_relock_preserves_identity_effect_and_stop(case):
    b=object.__new__(FullPVPBackend)
    b.local=SimpleNamespace(row=row(0),start_maintenance=Mock(),
        maintenance_done=Mock(return_value=True),finish_maintenance=Mock(return_value={'success':True}))
    peer=row(0)
    for s,name in zip(peer['slots'],['peer','learner']):s['name']=name
    proof,_,_=run(success_rows())
    proof.update(command_seq=1,round_id=0,identities=[11,12],inputs_released=True)
    b.partner=SimpleNamespace(round=0,condition=threading.Condition(),last_received_at=1.,
        latest=dict(opening_flame_spear_proof=proof,latest_observation=peer,
                    updated_monotonic=1.,phase='ready',round_id=0),
        command=Mock(return_value=1),reached=Mock(return_value=True))
    b.emit,b.stop=Mock(),Mock()
    calls=[]
    def wait(condition, timeout):
        calls.append(timeout)
        if len(calls)==1:
            current=row(2,hp=(70,100));current['slots'][0]['lock_target_handle']=None
            current['slots'][1]['fire_spear_buff_remaining']=39.
            if case=='changed_before':current['slots'][0]['local_id']=99
            if case=='stale_before':current['slots'][0]['sample_ended']-=1.
            b.local.row=current
            assert condition()
            return current
        if len(calls)==2:
            assert timeout==12.
            if case=='user_stop':raise ExternalInterruption('operator_stop_F10')
            current=deepcopy(b.local.row)
            if case!='still_unlocked':current['slots'][0]['lock_target_handle']=12
            if case=='changed_after':current['slots'][0]['local_id']=99
            if case=='peer_changed':b.partner.latest['latest_observation']['slots'][0]['local_id']=99
            b.local.row=current
            assert condition()
            return current
        for n in range(3,9):
            current=row(n,hp=(70,100))
            current['slots'][1]['fire_spear_buff_remaining']=0. if case=='buff_expired' else 38.
            b.local.row=current
            if condition():return current
        raise TimeoutError('opening_effect_not_stable')
    b._wait=wait
    with patch('pvpbot2.full_pvp_env.time.perf_counter',side_effect=lambda:b.local.row['read_ended']):
        if case=='success':
            actual=b._prepare_opponent_opening_flame_spear()
            assert actual['learner_opening_damage']==[30,0]
            assert actual['learner_initial_hp']==[70,100]
            b.stop.assert_not_called()
        else:
            with pytest.raises((RuntimeError,ExternalInterruption,TimeoutError)):
                b._prepare_opponent_opening_flame_spear()
            b.stop.assert_called_once_with('opponent_opening_flame_spear_failed')
    b.partner.command.assert_called_once_with('opening_flame_spear',{'expected_identities':[11,12]})
    if case in ('changed_before','stale_before'):b.local.start_maintenance.assert_not_called()
    else:b.local.start_maintenance.assert_called_once_with('prepare')
