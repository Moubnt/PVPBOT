"""Optional local diagnostics cannot become attack outcomes or cache proof."""
from copy import deepcopy
import inspect
import pytest
from pvpbot2.reactive_roll_metric import (summarize_bout_roll_support,analyze_files,
    classify_evidence)
from tests.test_reactive_roll_metric import fixture,evidence

def source(*,roll=False):
    _,rows,edges,inputs,_=fixture()
    if not roll:
        for row in rows:row['slots'][0]['animation_internal_id']=10000000
    return rows,inputs,edges

def analyze(data,**kwargs):
    return summarize_bout_roll_support(*data,episode_id='ep',**kwargs)

def test_zero_observed_roll_with_physical_press_and_clock_hole_is_not_proven_absence():
    data=source();data[0][5]['slots'][0]['animation_clock_observed']=False
    original=deepcopy(data);r=analyze(data)
    assert r['observed_roll_onsets_lower_bound']==r['raw_roll_ID_row_count']==0
    assert r['sampled_roll_requests']==r['physical_Space_press_count']==1
    assert r['no_observed_roll_support_in_bout'] and not r['absence_of_any_actual_roll_proven']
    assert r['own_clock_coverage']['unknown_sequences']==[5]
    w=r['own_clock_coverage']['unknown_windows'][0]
    assert w['previous_sequence']==4 and w['next_reliable_sequence']==6 and not w['phase_filled']
    assert data==original

def test_one_actual_roll_prevents_round_zero_support_without_certifying_reaction():
    r=analyze(source(roll=True))
    assert r['observed_roll_onsets_lower_bound']==1 and not r['no_observed_roll_support_in_bout']
    assert not r['confirmed_success_count_modified'] and not r['absence_of_any_actual_roll_proven']
    ev=evidence();ev['rolls'][0]['cache_excluded']=False
    assert classify_evidence(ev)['bucket']=='unknown_cached_input'

def test_baseline_already_rolling_has_support_but_no_observed_new_onset():
    data=source(roll=True)
    for i,row in enumerate(data[0]):
        row['slots'][0].update(animation_internal_id=27110,animation_elapsed_seconds=.1+i*.05)
    r=analyze(data)
    assert r['observed_roll_onsets_lower_bound']==0 and not r['no_observed_roll_support_in_bout']
    assert r['roll_clock_censored_entries'][0]['at_bout_baseline']

def test_clock_reentry_is_not_counted_as_second_roll():
    data=source(roll=True);data[0][9]['slots'][0]['animation_clock_observed']=False
    r=analyze(data)
    assert r['observed_roll_onsets_lower_bound']==1
    assert len(r['roll_clock_censored_entries'])==1
    assert not r['roll_clock_censored_entries'][0]['added_to_onset_count']

def test_reliable_same_ID_restart_counts_new_observation():
    data=source(roll=True)
    for i,row in enumerate(data[0][15:]):row['slots'][0]['animation_elapsed_seconds']=i*.05
    r=analyze(data)
    assert r['observed_roll_onsets_lower_bound']==2
    assert r['observed_roll_onsets'][-1]['kind']=='same_id_restart'

def test_leading_trailing_unknown_windows_and_control_gaps_are_retained():
    data=source();rows=data[0]
    rows[0]['slots'][0]['animation_clock_observed']=False
    rows[-1]['slots'][0]['animation_clock_observed']=False
    rows[10]['external_gap']=True
    r=analyze(data);c=r['own_clock_coverage']
    assert c['unknown_windows'][0]['left_censored']
    assert c['unknown_windows'][-1]['right_censored']
    assert c['control_gap_windows'][0]['sequence']==10 and not c['sampled_clock_complete']

def test_foreign_or_outside_bout_and_nonSpace_presses_do_not_inflate_count():
    data=source();inputs=data[1]
    press=next(x for x in inputs if x['operation']=='press')
    inputs.extend([dict(press,request_id='foreign'),dict(press,monotonic=1.),dict(press,key='light')])
    assert analyze(data)['physical_Space_press_count']==1

@pytest.mark.parametrize('flag',[dict(dodging_action_flag=True),
    dict(roll_iframe_effect_observed=True,roll_iframe_effect_present=True)])
def test_other_observed_dodge_state_prevents_zero_support_claim(flag):
    data=source();data[0][6]['slots'][0].update(flag)
    r=analyze(data)
    assert r['other_roll_state_sequences']==[6] and not r['no_observed_roll_support_in_bout']

def test_out_of_A_profile_directional_roll_is_visible_without_new_formal_A_semantics():
    data=source();data[0][6]['slots'][0]['animation_internal_id']=27111
    r=analyze(data,roll_ids=(27110,))
    assert r['observed_roll_onsets_lower_bound']==0 and r['raw_roll_ID_row_count']==1
    assert r['out_of_profile_directional_roll_sequences']==[6] and not r['no_observed_roll_support_in_bout']

def test_optional_flag_defaults_off_and_empty_observation_is_rejected():
    assert inspect.signature(analyze_files).parameters['include_bout_roll_support'].default is False
    with pytest.raises(ValueError):summarize_bout_roll_support([],[],[],episode_id='ep')
