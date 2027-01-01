"""Simulated partner packets. No game imports and no field recordings needed."""
from pathlib import Path

import pytest

from scripts.desk import audit_frozen_heavy as audit


def frame(seq, anim, t, *, mode='opponent', hits=()):
    return dict(sequence=seq,read_ended=seq*.03,mode=mode,
                slots=[dict(valid=True,animation_clock_observed=anim is not None,
                            animation_internal_id=anim,animation_elapsed_seconds=t,local_id=1,
                            position_x=0,position_z=1),
                       dict(visible=True,local_id=2,position_x=4,position_z=1)],
                hp_micro=dict(complete=True,events=list(hits)),
                input=dict(held=['space','w']))


def packet(*, origin='frozen_policy', tactic=3, allow=True, aim=27032210):
    decision=dict(event='frozen_model_decision',decision_id='d',observation_sequence=1,
                  observation_at=.03,round_id=1,run_id='demo',policy_version=125,
                  decision_origin=origin,opponent_style='frozen_model',learning=False,
                  actual_mask=[True]*15+[allow]+[False]*12,sampled_action=[0,0,tactic],
                  request=dict(action_id='d'),cancelled=False)
    proof=dict(event='full_tactic_decision',action_id='d',
               heavy_tap_scope_proof=dict(source_sequence=1,source_at=.03,
                                          kind='running' if aim==27032210 else 'jumping',
                                          expected_animation_id=aim,heavy_tap_allowed=allow,
                                          reason='ok' if allow else 'unreliable_source'))
    physical=dict(event='actuator_decision',action_id='d',physical_action=[0,0,tactic])
    return [proof,decision,physical]


def run(monkeypatch,events,frames):
    sources={'samples.jsonl':frames,'opponent_private.jsonl':events}
    monkeypatch.setattr(audit,'_lines',lambda path:iter(sources[path.name]))
    return audit.audit(Path('test_packet'),1)


def confirmation():
    return dict(event='full_tactic_confirmation',record=dict(
        action_id='d',source_at=.03,observed_at=.06,event='attack_animation_confirmed',
        status='attack_animation_confirmed',onset_kind='animation_id_entry',
        result_clock=dict(animation_id=27032210),expected_match=True,tactic=3))


def test_real_open_request_confirmation_and_local_damage(monkeypatch):
    hit=dict(kind='damage',actor='enemy',identity=2,event_seq=42,at=.11,
             reliable_interval=True,old=800,new=540)
    frames=[frame(1,10020210,.3),frame(2,27032210,.02),frame(3,27032210,.55),
            frame(4,27032210,.6,hits=[hit]),frame(5,10000000,0)]
    result=run(monkeypatch,packet()+[confirmation()],frames)
    counts=result['counts']
    for k in ('running_open','heavy_requested','physical_heavy','running_requested',
              'running_heavy_actual','running_heavy_active_seen','running_heavy_confirmed'):
        assert counts[k]==1
    swing,=result['games'][0]['swings']
    assert swing['origin']=='frozen_policy' and swing['decision_sequence']==1
    assert swing['dealt_during']==260 and swing['taken_during']==0
    assert swing['active_sequences']==[3,4] and swing['start_distance_m']==4


def test_missing_end_and_confirmation_do_not_hide_actual_heavy(monkeypatch):
    result=run(monkeypatch,packet(),[frame(1,10020210,.3),frame(2,27032210,.01)])
    swing,=result['games'][0]['swings']
    assert result['counts']['running_heavy_actual']==1 and not swing['ended']
    assert swing['decision_sequence'] is None and not swing['confirmed_request']
    assert swing['dealt_during'] is None and swing['origin']=='unattributed'


def test_legacy_closed_mask_running_light_is_not_heavy(monkeypatch):
    r=run(monkeypatch,packet(tactic=2,allow=False),[
        frame(1,10020210,.3),frame(2,27032200,.1),frame(3,27032200,.2),
        frame(4,10000000,.01),frame(5,27032210,.1,mode='resetting')])
    c=r['counts']
    assert c['run_with_space_and_direction']==1 and r['reasons']=={'unreliable_source':1}
    assert c['running_light_actual']==1 and c['mask15_open']==c['running_heavy_actual']==0


def test_jump_and_script_are_separate_from_running_policy(monkeypatch):
    result=run(monkeypatch,packet(aim=27033230),[
        frame(1,10202000,.01),frame(2,27033230,.01),frame(3,27033270,.03)])
    counts=result['counts']
    assert counts['jumping_open']==counts['jumping_requested']==counts['jumping_heavy_actual']==1
    assert counts['running_open']==counts['running_requested']==0
    result=run(monkeypatch,packet(origin='coverage_script')+[confirmation()],
               [frame(1,10020210,.2),frame(2,27032210,.01)])
    assert result['counts']['non_frozen_decisions']==1
    assert result['counts']['running_heavy_confirmed']==0
    assert result['games'][0]['swings'][0]['origin']=='coverage_script'


def test_missing_read_phase_restart_and_cancelled_request(monkeypatch):
    events=packet()
    events[1].update(cancelled=True,request=None)
    result=run(monkeypatch,events[:2],[frame(1,10020210,.2),frame(2,27032210,.1),
              frame(3,None,None),frame(4,27032210,.5),frame(5,27032210,.01)])
    assert result['counts']['running_heavy_actual']==2
    assert result['counts']['heavy_sampled']==1 and result['counts']['heavy_requested']==0
    assert not result['games'][0]['swings'][0]['hp_interval_verified']


def test_mismatched_clock_and_duplicate_source_rejected(monkeypatch):
    events=packet()
    with pytest.raises(ValueError,match='clock mismatch'):
        run(monkeypatch,events,[frame(2,10020210,.2)])
    with pytest.raises(ValueError,match='duplicate decision'):
        run(monkeypatch,events+[events[1]],[frame(1,10020210,.2)])
