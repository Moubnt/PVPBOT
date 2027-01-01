"""Finite reversed-input diagnostics, with no device/network/GPU access."""
from pathlib import Path
import json
import subprocess
import sys

import pytest

from pvpbot2.light_roll_probe import LightRollProbe
from tests.test_roll_light_probe import row, advance


def beginning(phase=.2, follow=None):
    probe=LightRollProbe(row(0),now=.005,roll_phase_s=phase,followup_light_delay_s=follow)
    actions=[advance(probe,row(i)) for i in range(1,5)]
    assert [a[2] for a in actions]==[0,0,0,2]
    return probe,actions


def reach_roll(probe,actions):
    for i in range(5,10):actions.append(advance(probe,row(i,27032000,.033+(i-5)*.05)))
    assert actions[-1][1:]==(1,1)


def test_one_light_one_roll_none_tracks_side_roll_and_actual_exit_without_buffer_claim():
    probe,actions=beginning()
    reach_roll(probe,actions)
    for i in range(10,20):
        sample=row(i,27112,.01+(i-10)*.05)
        sample['slots'][0].update(stamina_raw=-3,hp=2250,position_x=.4+(i-10)*.1)
        sample['slots'][1]['hp']=2126
        actions.append(advance(probe,sample))
    for i in range(20,121):actions.append(advance(probe,row(i)))
    result=probe.summary()
    assert [r['role'] for r in result['requests']]==['initial_light','roll']
    assert sum(a[2]==1 for a in actions)==1 and sum(a[2]==2 for a in actions)==1
    assert actions[-1][1:]==(0,0)
    assert result['requests'][1]['actual_phase_s']==pytest.approx(.233)
    assert result['strict_new_roll_lower_bound']==1 and result['strict_new_rolls_by_id']['27112']==1
    assert result['action_chain_exit_observed'] and result['final_self_reliable_idle']
    assert result['observations'][10]['slots'][0]['stamina_raw']==-3
    assert not result['mapping_verified'] and not result['cache_clear_proof_generated']
    assert result['optimizer_steps']==0
    json.dumps(result,allow_nan=False)


def test_optional_light_once_submit_clock_and_physical_offsets_separate_no_W_extension():
    probe,actions=beginning(follow=.1)
    reach_roll(probe,actions)
    deadline=probe.hold_deadline
    for i in range(10,19):actions.append(advance(probe,row(i,27032000,.033+(i-5)*.05)))
    assert [r['role'] for r in probe.requests]==['initial_light','roll','followup_light']
    follow=probe.requests[2];roll=probe.requests[1]
    assert .1<=follow['actual_submit_after_roll_s']<=.176
    assert follow['actual_internal_id']==27032000
    assert probe.hold_deadline is None
    release=next(e for e in probe.events if e['event']=='light_roll_direction_release_decision')
    assert release['deadline']==deadline and 0<=release['at']-deadline<=.05
    probe.record_input_events([
        dict(event='key_event',request_id=roll['request_id'],operation='press',key='space',monotonic=roll['submit_started_at']+.008),
        dict(event='key_event',request_id=follow['request_id'],operation='press',key='light',monotonic=follow['submit_started_at']+.003)])
    timing=probe.summary()['followup_timing']
    assert timing['roll_submit_to_runtime_space_s']==pytest.approx(.008)
    assert timing['runtime_press_delay_s']==pytest.approx(follow['actual_submit_after_roll_s']-.005)
    assert timing['scheduled_from']=='roll_submit_started_at_not_physical_Space'


@pytest.mark.parametrize('fault',['unknown','restart','exit','non1x','duration','late_entry','wrong_R1'])
def test_invalid_original_light_instance_never_fires_roll_or_followup(fault):
    probe,actions=beginning(.45,.1)
    for i in range(5,25):
        sample=row(i,27032000,.033+(i-5)*.05)
        if fault=='late_entry':sample['slots'][0]['animation_elapsed_seconds']+=.6
        if fault=='wrong_R1':sample['slots'][0]['animation_internal_id']=27032001
        if i==7:
            if fault=='unknown':sample['slots'][0]['animation_clock_observed']=False
            if fault=='restart':sample['slots'][0]['animation_elapsed_seconds']=.001
            if fault=='exit':sample['slots'][0]['animation_internal_id']=10000000
            if fault=='non1x':sample['slots'][0]['animation_speed']=2.
            if fault=='duration':sample['slots'][0]['animation_duration_seconds']=3.
        actions.append(advance(probe,sample))
    assert not any(a[2]==1 for a in actions)
    assert len(probe.requests)==1 and not probe.summary()['roll_submitted']
    assert probe.summary()['outcome']=='roll_phase_not_tested'


def test_startup_unknown_does_not_poison_later_real_idle_phase_trial():
    probe=LightRollProbe(row(0),now=.005,roll_phase_s=.2)
    advance(probe,row(1,observed=False))
    for i in range(2,5):advance(probe,row(i))
    actions=[];reach_roll(probe,actions)
    assert probe.phase_chain_valid and probe.summary()['roll_submitted']
    assert len(probe.unknown_clocks)==1 and probe.observation_chain_valid


@pytest.mark.parametrize('fault',['sequence','gap','stale','identity','dead'])
def test_actual_data_fault_never_issues_a_roll(fault):
    probe,_=beginning()
    sample=row(5,27032000,.033);now=.255
    if fault=='sequence':sample['sequence']=6
    if fault=='gap':sample['external_gap']=True
    if fault=='stale':now=.326
    if fault=='identity':sample['slots'][1]['local_id']=99
    if fault=='dead':sample['slots'][1]['hp']=0
    with pytest.raises(RuntimeError):probe.observe(sample,now=now)
    assert len(probe.requests)==1


def test_clock_hole_after_roll_suppresses_followup_but_observations_and_HP_continue():
    probe,actions=beginning(follow=.1);reach_roll(probe,actions)
    advance(probe,row(10,27032000,.283,observed=False))
    sample=row(11,5001,.01);sample['slots'][0]['hp']=2200
    advance(probe,sample)
    for i in range(12,20):advance(probe,row(i))
    report=probe.summary()
    assert report['followup_light_suppressed'] and len(report['requests'])==2
    assert report['observations'][11]['slots'][0]['hp']==2200
    assert not report['post_request_observation_chain_valid'] and not report['action_chain_exit_observed']


def test_same_id_roll_restart_counts_but_27500_and_clock_hole_never_count_as_roll():
    probe,actions=beginning();reach_roll(probe,actions)
    samples=[row(10,27110,.01),row(11,27110,.06),row(12,27110,.11),row(13,27110,.01),
             row(14,27110,.06,observed=False),row(15,27113,.01),row(16,27500,.01)]
    for sample in samples:advance(probe,sample)
    result=probe.summary()
    assert result['strict_new_roll_lower_bound']==2
    assert result['strict_new_rolls_by_id']['27110']==2 and result['strict_new_rolls_by_id']['27113']==0
    assert any(a['internal_id']==27500 for a in result['animation_instances'])


def test_stop_cancels_pending_followup_and_submitted_duplicate_rejected():
    probe,actions=beginning(follow=.1);reach_roll(probe,actions)
    roll=probe.requests[-1]
    with pytest.raises(RuntimeError,match='duplicate'):
        probe.submitted(roll['request_id'],started_at=.46,returned_at=.461)
    probe.stop('lease_expired',at=.48)
    for i in range(10,15):assert advance(probe,row(i,27032000,.4))[1:]==(0,0)
    assert len(probe.requests)==2 and probe.hold_deadline is None


@pytest.mark.parametrize('change',[('stamina_raw',0),('locked',False),('animation_clock_observed',False)])
def test_invalid_initial_condition_does_not_start(change):
    sample=row(0);sample['slots'][0][change[0]]=change[1]
    with pytest.raises(RuntimeError):LightRollProbe(sample,now=.005,roll_phase_s=.2)


def test_new_cli_help_and_invalid_phase_stop_before_device_or_network_import():
    root=Path(__file__).resolve().parents[1]
    for script in ('scripts/p0_worker.py','scripts/run_p0_pair.py'):
        help_result=subprocess.run([sys.executable,script,'--help'],cwd=root,capture_output=True,text=True,timeout=5)
        assert help_result.returncode==0 and '--roll-light-phase-s' in help_result.stdout
        assert '--light-roll-phase-s' in help_result.stdout
    cases=[['scripts/p0_worker.py','light_roll','--output','UNUSED'],
        ['scripts/p0_worker.py','pulse','--output','UNUSED','--roll-light-phase-s','.2'],
        ['scripts/run_p0_pair.py','--local','light_roll','--name','UNUSED','--roll-light-phase-s','nan'],
        ['scripts/run_p0_pair.py','--local','light_roll','--name','UNUSED','--roll-light-phase-s','.2','--followup-light-delay-s','0']]
    for args in cases:
        result=subprocess.run([sys.executable,*args],cwd=root,capture_output=True,text=True,timeout=5)
        assert result.returncode==2 and 'error:' in result.stderr


def test_two_hand_right_p0_cli_is_exposed_but_invalid_duration_stops_before_live_entry():
    root = Path(__file__).resolve().parents[1]
    for script in ('scripts/p0_worker.py', 'scripts/run_p0_pair.py'):
        help_result = subprocess.run([sys.executable, script, '--help'], cwd=root,
                                     capture_output=True, text=True, timeout=5)
        assert help_result.returncode == 0 and 'two_hand_right' in help_result.stdout
    commands = [
        ['scripts/p0_worker.py', 'pulse', '--output', 'UNUSED', '--seconds', '2', '--tactic', '0',
         '--direction', '0', '--script-key', 'two_hand_right', '--script-duration-s', '.04'],
        ['scripts/run_p0_pair.py', '--local', 'release', '--remote', 'pulse', '--name', 'UNUSED',
         '--seconds', '2', '--tactic', '0', '--direction', '0', '--script-key', 'two_hand_right',
         '--script-duration-s', '.04'],
    ]
    for command in commands:
        result = subprocess.run([sys.executable, *command], cwd=root, capture_output=True, text=True, timeout=5)
        assert result.returncode == 2 and 'error:' in result.stderr
    assert not (root / 'UNUSED').exists()
    assert not (root / 'runs/p0/UNUSED').exists()
