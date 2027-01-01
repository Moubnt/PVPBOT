"""No devices, network, models or native memory; exact-ID counting regression."""
import importlib.util
from pathlib import Path

PATH = Path(__file__).resolve().parents[1]/'runs/analysis/roll_pending_frozen_protocol_001/analyze_joint.py'
SPEC = importlib.util.spec_from_file_location('joint_roll_counts_under_test', PATH)
joint = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(joint)


def row(sequence, identifier, phase, *, at=None, known=True):
    at = 10.+sequence*.05 if at is None else at
    return {'sequence':sequence,'read_ended':at,'monotonic':at-.001,
            'slots':[{'valid':True,'local_id':123,'animation_internal_id':identifier,
                      'animation_clock_observed':known,'animation_clock_status':'observed',
                      'animation_elapsed_seconds':phase,'animation_duration_seconds':3.,
                      'sample_ended':at,'read_started':at-.001,
                      'animation_a':identifier,'animation_b':identifier}]}


def test_exact_left_and_right_rolls_count_but_unidentified_recovery_does_not():
    onsets, unknown = joint.observe_internal_onsets([
        row(0,10000000,.2),row(1,27110,0.),row(2,27112,0.),
        row(3,27113,0.),row(4,27500,0.)])
    assert [o['internal_id'] for o in onsets if o['actual_new_roll']] == [27110,27112,27113]
    assert onsets[-1]['internal_id']==27500 and not onsets[-1]['actual_new_roll']
    assert unknown==[]


def test_same_side_roll_clock_restart_is_a_second_instance_not_each_row():
    onsets, _ = joint.observe_internal_onsets([
        row(0,10000000,.2),row(1,27113,0.),row(2,27113,.5),
        row(3,27113,0.),row(4,27113,.05)])
    assert [o['kind'] for o in onsets]==['animation_entry','same_id_restart']
    assert all(o['actual_new_roll'] for o in onsets)


def test_unknown_or_timing_gap_does_not_invent_a_roll_onset():
    onsets, unknown = joint.observe_internal_onsets([
        row(0,10000000,.2),row(1,27112,0.,known=False),row(2,27112,.05),
        row(3,27113,0.,at=10.3),row(4,27113,.05,at=10.35)])
    assert onsets==[]
    assert unknown==[1]
