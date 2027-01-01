from copy import deepcopy

import pytest

from pvpbot2.owner_death_completion import prove_owner_exit


def history():
    result = []
    for i, (anim, phase) in enumerate(((60502, 5.9), (60502, 5.96), (10000000, .03))):
        stamp = 800 + i * .05
        slot = dict(valid=True, local_id=99, sample_ended=stamp-.001,
                    animation_clock_observed=True, animation_internal_id=anim,
                    animation_a=anim, animation_b=anim, animation_elapsed_seconds=phase,
                    animation_duration_seconds=6. if anim==60502 else 3.)
        status = dict(run_id='r', round_id=2, node_id='partner', phase='death_draining',
            require_terminal_receipt=True, terminal=dict(kind='death', dead_slots=[0],
                observation_sequence=10, observed_at=795.), latest_observation_sequence=100+i,
            latest_observation=dict(sequence=100+i, read_ended=stamp, slots=[slot, deepcopy(slot)]),
            updated_monotonic=stamp+.001, death_complete=i==2, inputs_disabled=True,
            maintenance_disabled=True, os_keys=[], runtime=dict(enabled=False,held=[],pending={}))
        result.append((20+i*.05,status))
    return result


def prove(rows):
    return prove_owner_exit(rows,run_id='r',round_id=2,local_now=20.11,duration=6.,
                            expected_dead_slots={0},quiet_ids={10000000})


def test_two_owner_phase_samples_and_exit_without_reconstructing_local_phase():
    p=prove(history())
    assert p and p['local_phase_reconstructed'] is False and p['HP_inferred'] is False
    assert [x['observation_sequence'] for x in p['samples']]==[100,101,102]


@pytest.mark.parametrize('mutation',[
    lambda r:r[-1][1].update(round_id=3),
    lambda r:r[-1][1].update(run_id='previous'),
    lambda r:r[-1][1].update(death_complete=False),
    lambda r:r[-1][1].update(os_keys=['light']),
    lambda r:r[-1][1]['terminal'].update(dead_slots=[0,1]),
    lambda r:r[-1][1]['runtime'].update(pending={'light':{}}),
    lambda r:r[-1][1]['latest_observation']['slots'][0].update(animation_a=60502),
    lambda r:r[-1][1]['latest_observation']['slots'][0].update(local_id=100),
    lambda r:r[-1][1]['latest_observation']['slots'][0].update(animation_clock_observed=False),
    lambda r:r[-1][1]['terminal'].update(observation_sequence=20),
    lambda r:r[-1][1].update(updated_monotonic=900.),
    lambda r:r[1][1]['latest_observation']['slots'][0].update(animation_elapsed_seconds=5.84),
    lambda r:r[0][1]['latest_observation']['slots'][0].update(animation_duration_seconds=5.),
    lambda r:r.pop(0),
    lambda r:r.__setitem__(-1,(19.,r[-1][1])),
])
def test_incomplete_stale_or_mismatched_owner_evidence_cannot_close(mutation):
    rows=history();mutation(rows)
    assert prove(rows) is None


def test_remote_clock_does_not_need_to_match_local_clock():
    rows=history()
    for _,s in rows:
        s['latest_observation']['read_ended']+=50000
        s['updated_monotonic']+=50000
        for a in s['latest_observation']['slots']:a['sample_ended']+=50000
    assert prove(rows)


def test_public_death_blend_must_really_exit_after_internal_clock_changes():
    rows=history()[:2]
    base=history()[-1][1]
    for i in range(9):
        status=deepcopy(base);seq=102+i;stamp=800.1+i*.04
        status.update(latest_observation_sequence=seq,updated_monotonic=stamp+.001,death_complete=i==8)
        status['latest_observation'].update(sequence=seq,read_ended=stamp)
        slot=status['latest_observation']['slots'][0]
        slot.update(sample_ended=stamp-.001,animation_elapsed_seconds=.03+i*.04,
                    animation_a=10000000 if i==8 else 60502)
        rows.append((20.1+i*.04,status))
    assert prove_owner_exit(rows[:-1],run_id='r',round_id=2,local_now=20.42,duration=6.,
                            expected_dead_slots={0},quiet_ids={10000000}) is None
    assert prove_owner_exit(rows,run_id='r',round_id=2,local_now=20.43,duration=6.,
                            expected_dead_slots={0},quiet_ids={10000000})


def test_duplicate_phase_is_not_two_observed_advances():
    rows=history()
    rows[0][1]['latest_observation']['slots'][0]['animation_elapsed_seconds']=5.96
    assert prove(rows) is None


@pytest.mark.parametrize('animation', [10026020, 10026030])
def test_released_stop_proves_death_exit_but_not_current_pair_quiet(animation):
    rows = history()
    slot = rows[-1][1]['latest_observation']['slots'][0]
    slot.update(animation_internal_id=animation, animation_a=animation,
                animation_b=animation, animation_duration_seconds=2 / 3)
    evidence = prove(rows)
    assert evidence and evidence['current_pair_quiet_still_required'] is True
    assert evidence['samples'][-1]['slot']['animation_internal_id'] == animation
    rows[-1][1]['runtime']['held'] = ['w']
    assert prove(rows) is None


def test_death_exit_with_attack_or_unknown_animation_is_not_accepted():
    for animation in (27032000, 99999999):
        rows = history()
        rows[-1][1]['latest_observation']['slots'][0].update(
            animation_internal_id=animation, animation_a=animation, animation_b=animation)
        assert prove(rows) is None


def test_nonreleased_intermediate_stop_cannot_be_hidden_by_later_release():
    rows = history()
    stop = deepcopy(rows[-1][1])
    stop.update(latest_observation_sequence=103, updated_monotonic=800.151)
    stop['latest_observation'].update(sequence=103, read_ended=800.15)
    stop['latest_observation']['slots'][0]['sample_ended'] = 800.149
    rows.append((20.15, stop))
    rows[-2][1]['runtime']['held'] = ['w']
    assert prove_owner_exit(rows, run_id='r', round_id=2, local_now=20.16,
        duration=6., expected_dead_slots={0}, quiet_ids={10000000}) is None


def test_backend_waits_for_local_exit_even_after_owner_evidence_and_keeps_real_phase():
    from types import SimpleNamespace
    from pvpbot2.full_pvp_env import FullPVPBackend
    b=object.__new__(FullPVPBackend)
    b.run_id='r';b.partner=SimpleNamespace(round=2);b._peer_history=history()
    b._death_instances={'enemy':dict(first_sequence=1, phases=176,max_phase=5.85,
        duration=6.,previous_phase=5.85,complete_ref=None)}
    b.emit=lambda *args,**kwargs:None
    own=deepcopy(history()[-1][1]['latest_observation']['slots'][0])
    own.update(sample_ended=20.109)
    enemy=deepcopy(own);enemy.update(animation_a=60502)
    row=dict(sequence=200,read_ended=20.11,slots=[own,enemy])
    assert b._observe_deaths(row,(False,True))=={}
    assert b._death_instances['enemy']['owner_exit_evidence']['HP_inferred'] is False
    b._peer_history=[]
    enemy['animation_a']=10000000
    assert 'enemy' in b._observe_deaths(row,(False,True))
    assert b._death_instances['enemy']['max_phase']==5.85
