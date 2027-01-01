from copy import deepcopy

import pytest

from pvpbot2.movement_feedback import MovementFeedback


def row(t, *, x=0., z=0., enemy_x=3., aid=10000000, phase=.1, held=('s','space')):
    def slot(px, pz, identifier):
        return dict(valid=True, sample_ended=t, position_x=px, position_z=pz,
            animation_internal_id=identifier, animation_elapsed_seconds=phase,
            animation_duration_seconds=2., animation_clock_observed=True, stamina_raw=100,
            animation_speed=1.)
    own, enemy = slot(x,z,aid), slot(enemy_x,0.,10000000)
    own['local_id'], enemy['local_id'] = 7, 8
    return dict(read_ended=t, mode='combat', slots=[own, enemy],
                input=dict(enabled=True,held=list(held)))


def test_continuous_ground_command_without_motion_exposes_obstruction():
    f=MovementFeedback()
    for i in range(14): result=f.observe(row(i*.05),control_available=True)
    assert result == [1.,0.,1.,0.]
    assert f.last_proof['eligible_voluntary_motion']


@pytest.mark.parametrize('aid,held',[(5002,('s',)),(27032000,('s',)),(27110,('s',)),(10000000,())])
def test_still_hurt_attack_roll_or_no_command_is_not_a_wall(aid,held):
    f=MovementFeedback()
    for i in range(14): result=f.observe(row(i*.05,aid=aid,phase=.1+i*.05,held=held),control_available=True)
    assert result[2] == 0


def test_own_radial_speed_does_not_confuse_enemy_motion_or_sprint_key_with_actual_speed():
    f=MovementFeedback();f.observe(row(0.),control_available=True)
    result=f.observe(row(.05,enemy_x=2.),control_available=True)
    assert result[1] == 0
    result=f.observe(row(.1,x=.1,enemy_x=1.),control_available=True)
    assert result[1] == pytest.approx(.4)  # own2m/s toward; independent of enemy-20m/s
    assert result[2] == 0


def test_gaps_disabled_and_direction_change_clear_stall_evidence():
    f=MovementFeedback()
    for i in range(14):f.observe(row(i*.05),control_available=True)
    assert f.observe(row(.7,held=('w','space')),control_available=True)[2] == 0
    assert f.observe(row(.9),control_available=True)==[0.,0.,0.,0.]
    assert f.observe(row(.95),control_available=False)==[0.,0.,0.,0.]


@pytest.mark.parametrize('path,exit_id,expected',[(0.,10000000,1.),(.3,10000000,0.),(0.,5002,0.)])
def test_roll_requires_complete_observed_path_and_not_hurt(path,exit_id,expected):
    f=MovementFeedback();f.observe(row(0.),control_available=True)
    for i in range(1,16):
        f.observe(row(i*.05,x=path,aid=27110,phase=i*.05),control_available=True)
    result=f.observe(row(.8,x=path,aid=exit_id),control_available=True)
    assert result[3] == expected


def test_malformed_or_stale_clock_does_not_report_obstruction():
    f=MovementFeedback();f.observe(row(0.),control_available=True)
    bad=deepcopy(row(.05));bad['slots'][0]['animation_clock_observed']=False
    assert f.observe(bad,control_available=True)==[0.,0.,0.,0.]


def blocked_roll():
    f=MovementFeedback(); f.observe(row(0.),control_available=True)
    for i in range(1,16):
        f.observe(row(i*.05,aid=27110,phase=i*.05),control_available=True)
    assert f.observe(row(.8),control_available=True)[3] == 1
    return f


@pytest.mark.parametrize('fault', ['duplicate_row', 'duplicate_self', 'duplicate_enemy',
    'reversed_self', 'self_identity', 'enemy_identity', 'missing_identity', 'ambiguous_identity',
    'stale_self', 'future_self', 'long_raw_interval', 'gap', 'clock_gap', 'maintenance', 'held_unknown'])
def test_bad_source_boundaries_clear_both_stall_and_recent_roll(fault):
    f=blocked_roll()
    bad=row(.85)
    if fault == 'duplicate_row': bad=row(.8)
    elif fault == 'duplicate_self': bad['slots'][0]['sample_ended']=.8
    elif fault == 'duplicate_enemy': bad['slots'][1]['sample_ended']=.8
    elif fault == 'reversed_self': bad['slots'][0]['sample_ended']=.79
    elif fault == 'self_identity': bad['slots'][0]['local_id']=9
    elif fault == 'enemy_identity': bad['slots'][1]['local_id']=9
    elif fault == 'missing_identity': bad['slots'][0].pop('local_id')
    elif fault == 'ambiguous_identity': bad['slots'][0]['local_id']=8
    elif fault == 'stale_self': bad['slots'][0]['sample_ended']=.7
    elif fault == 'future_self': bad['slots'][0]['sample_ended']=.86
    elif fault == 'long_raw_interval':
        f.previous['stamps']=(.77,.8)
    elif fault == 'gap': bad['external_gap']=True
    elif fault == 'clock_gap': bad['slots'][0]['animation_clock_observed']=False
    elif fault == 'maintenance': bad['mode']='maintenance'
    elif fault == 'held_unknown': bad['input'].pop('held')
    assert f.observe(bad,control_available=True)==[0.,0.,0.,0.]
    assert f.stall_s==0 and f.roll is None
    assert f.blocked_roll_until == -float('inf')


def test_speed_and_stall_use_actual_raw_self_sample_interval():
    f=MovementFeedback()
    first=row(.1); first['slots'][0]['sample_ended']=.05
    f.observe(first,control_available=True)
    second=row(.15,x=.05); second['slots'][0]['sample_ended']=.075
    result=f.observe(second,control_available=True)
    assert result[0] == 1
    assert result[1] == pytest.approx(.4)  # .05m/.025s, not row .05s
    assert f.last_proof['dt_s'] == pytest.approx(.025)
    assert f.last_proof['row_dt_s'] == pytest.approx(.05)


@pytest.mark.parametrize('fault', ['opposite_ws', 'opposite_ad', 'pending', 'stamina_error', 'stamina_unobserved', 'paused_animation'])
def test_unreliable_or_cancelled_actual_command_does_not_accumulate_stall(fault):
    f=MovementFeedback()
    for i in range(14):
        r=row(i*.05)
        if fault == 'opposite_ws': r['input']['held']=['w','s']
        elif fault == 'opposite_ad': r['input']['held']=['a','d']
        elif fault == 'pending': r['input']['pending']={'lbutton':'unconfirmed'}
        elif fault == 'stamina_error': r['slots'][0]['read_errors']={'stamina_raw':'unavailable'}
        elif fault == 'stamina_unobserved': r['slots'][0]['stamina_raw_observed']=False
        elif fault == 'paused_animation': r['slots'][0]['animation_speed']=0.
        result=f.observe(r,control_available=True)
    assert result[2]==0 and not f.last_proof['eligible_voluntary_motion']


@pytest.mark.parametrize('fault', ['phase_jump', 'duration_change', 'phase_freeze', 'small_restart', 'restart'])
def test_anomalous_or_restarted_roll_does_not_merge_with_previous_instance(fault):
    f=MovementFeedback(); f.observe(row(0.),control_available=True)
    for i in range(1,11):
        f.observe(row(i*.05,aid=27110,phase=i*.05),control_available=True)
    bad=row(.55,aid=27110,phase=.55)
    if fault=='phase_jump': bad['slots'][0]['animation_elapsed_seconds']=.9
    elif fault=='duration_change': bad['slots'][0]['animation_duration_seconds']=1.
    elif fault=='phase_freeze': bad['slots'][0]['animation_elapsed_seconds']=.5
    elif fault=='small_restart': bad['slots'][0]['animation_elapsed_seconds']=.49
    elif fault=='restart': bad['slots'][0]['animation_elapsed_seconds']=.02
    f.observe(bad,control_available=True)
    assert f.observe(row(.6),control_available=True)[3] == 0


@pytest.mark.parametrize('exit_id', [27032001,27032500,5002])
def test_unknown_heavy_or_hurt_exit_cannot_prove_a_roll_with_no_translation(exit_id):
    f=MovementFeedback(); f.observe(row(0.),control_available=True)
    for i in range(1,16):
        f.observe(row(i*.05,aid=27110,phase=i*.05),control_available=True)
    assert f.observe(row(.8,aid=exit_id),control_available=True)[3]==0
    assert f.observe(row(.85),control_available=True)[3]==0


@pytest.mark.parametrize('phase,exit_id,expected', [(.45,27032300,0),(.6,10000000,0),
                                                  (.65,27032300,1),(.7,10000000,1)])
def test_exit_must_reach_its_specific_static_cancel_start(phase,exit_id,expected):
    f=MovementFeedback();f.observe(row(0.),control_available=True)
    count=round(phase/.05)
    for i in range(1,count+1):
        f.observe(row(i*.05,aid=27110,phase=i*.05),control_available=True)
    assert f.observe(row((count+1)*.05,aid=exit_id),control_available=True)[3]==expected


def test_after_a_clock_hole_late_roll_phase_has_no_observed_onset():
    f=MovementFeedback();f.observe(row(0.),control_available=True)
    f.observe(row(.05,aid=27110,phase=.05),control_available=True)
    gap=row(.1,aid=27110,phase=.1);gap['slots'][0]['animation_clock_observed']=False
    f.observe(gap,control_available=True)
    for i in range(3,16):
        f.observe(row(i*.05,aid=27110,phase=i*.05),control_available=True)
    assert f.observe(row(.8),control_available=True)[3]==0


def test_exact_exit_ids_and_medium_roll_cancel_constants_match_static_catalog():
    from pvpbot2.frame_data import FrameData
    from pvpbot2.movement_feedback import ROLL_IDS, LIGHT_EXIT_IDS, ROLL_LIGHT_CANCEL_S, ROLL_MOVE_CANCEL_S
    frames=FrameData.load()
    for identity in ROLL_IDS:
        cancels={entry['kind']:entry['regular']['start_seconds']
                 for entry in frames.describe(identity, None)['cancels']}
        assert cancels['RightAttack']==ROLL_LIGHT_CANCEL_S
        assert cancels['Move']==ROLL_MOVE_CANCEL_S
    assert LIGHT_EXIT_IDS==frozenset((27032000,27032010,27032020,27032030,27032040,27032050,27032300))
    assert all(frames.describe(identity,None)['attack_windows'] for identity in LIGHT_EXIT_IDS)
