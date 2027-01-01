"""Heavy key-up after an actual interrupted attack must not await another attack."""
import json
from pathlib import Path

import pytest

from pvpbot2.full_tactic_contract import FullTacticTracker, evaluate_gates
from tests.test_full_tactic_contract import frames, inputs, slot


FIXTURE=json.loads((Path(__file__).parent/'fixtures/heavy_release_hurt_018.json').read_text())


def tracker(hurt=(5000,5001)):
    return FullTacticTracker({3:{'family':{27032500},'charge_body':{27032500},'release_attack':{27032505}},
        4:{'family':{27032500},'charge_body':{27032500}},5:{'release_attack':{27032505}}},
        timeout_s=2.,hurt_animation_ids=hurt,
        state_flags={'charge':{27032500},'free_action_source':{10000000}})


def telemetry(row):return inputs(row['input']['held'],row['input']['pending'])


def test_actual018_interrupted_Heavy_then_hurt_release_finishes_at_first_key_up(frames):
    t=tracker();r0,r1,r2,*later=FIXTURE['rows']
    records=[e['record'] for e in FIXTURE['events'] if e['event']=='full_tactic_confirmation']
    starts=[e for e in records if e['event']=='full_tactic_started']
    t.submit(starts[0]['action_id'],3,r0['slot'],r0['read_ended'],submitted_at=starts[0]['submitted_at'])
    interrupted,=t.observe(r1['slot'],r1['read_ended'],telemetry(r1),frames=frames)
    assert interrupted['event']=='full_tactic_interrupted'
    assert interrupted['reason']=='hurt_animation_entry'
    assert not t.snapshot()['pending']
    t.submit(starts[1]['action_id'],5,r1['slot'],r1['read_ended'],submitted_at=starts[1]['submitted_at'])
    done=t.observe(r2['slot'],r2['read_ended'],telemetry(r2),frames=frames)
    assert [e['event'] for e in done]==['physical_release_confirmed','physical_request_confirmed']
    assert done[-1]['reason']=='verified_hurt_source_physical_release'
    assert done[-1]['observed_at']==37523.5580355
    assert done[-1]['release_source_proof']['source_clock']['animation_id']==5001
    assert done[-1]['does_not_claim_attack_animation']
    assert not t.snapshot()['blocks_new_tactic']
    for r in later:
        assert t.observe(r['slot'],r['read_ended'],telemetry(r),frames=frames)==[]
        assert not t.snapshot()['blocks_new_tactic']
    # Original018 did not end this release transaction until a second hurt.
    assert records[-1]['observed_at']==37524.7077861
    assert records[-1]['event']=='full_tactic_interrupted'
    assert not any(e['event']=='attack_animation_confirmed' for e in done)


def test_repeated_already_up_hurt_release_is_idempotent_and_not_an_attack(frames):
    t=tracker()
    for i in range(2):
        at=10.+i*.1
        t.submit('release-'+str(i),5,slot(5001,.1+i*.1,at=at),at)
        events=t.observe(slot(5001,.15+i*.1,at=at+.05),at+.05,inputs(),frames=frames)
        assert events[-1]['status']=='confirmed_by_release'
        assert not t.snapshot()['pending']
        assert not any(e['event']=='attack_animation_confirmed' for e in events)
        assert t.observe(slot(5001,.16+i*.1,at=at+.06),at+.06,inputs(),frames=frames)==[]
    # Repeated release is not a new policy option when its key is already up.
    assert not evaluate_gates(frames,slot(5001,.5),100.,inputs())['actions']['heavy_release']['allowed']


@pytest.mark.parametrize('state',[inputs(('heavy',)),inputs(known=False)])
def test_hurt_source_still_requires_actual_known_key_up(frames,state):
    t=tracker();t.submit('release',5,slot(5001,.1,at=10.),10.)
    assert t.observe(slot(5001,.15,at=10.05),10.05,state,frames=frames)==[]
    assert t.pending_tactic==5


@pytest.mark.parametrize('defect',['stale','unknown_clock','unconfigured_hurt'])
def test_unreliable_or_unconfigured_hurt_does_not_gain_physical_only_proof(frames,defect):
    t=tracker(() if defect=='unconfigured_hurt' else (5001,));source=slot(5001,.1,at=10.)
    if defect=='stale':source['sample_ended']=9.8
    if defect=='unknown_clock':source['animation_clock_observed']=False
    t.submit('release',5,source,10.)
    events=t.observe(slot(5001,.15,at=10.05),10.05,inputs(),frames=frames)
    assert [e['event'] for e in events]==['physical_release_confirmed']
    assert t.pending_tactic==5


def test_held_charge_release_keeps_exact_attack_confirmation_and_no_duplicate_completion(frames):
    t=tracker();t.submit('hold',4,slot(10000000,.2,at=10.),10.)
    events=t.observe(slot(27032500,.01,at=10.05),10.05,inputs(('heavy',)),frames=frames)
    assert events[-1]['event']=='physical_request_confirmed'
    assert events[-1]['status'] in ('charge_body_confirmed','derived_charge_body_confirmed')
    t.submit('release',5,slot(27032500,.2,at=10.10),10.10)
    assert [e['event'] for e in t.observe(slot(27032500,.25,at=10.15),10.15,inputs(),frames=frames)]==['physical_release_confirmed']
    assert t.pending_tactic==5
    done,=t.observe(slot(27032505,.01,at=10.20),10.20,inputs(),frames=frames)
    assert done['event']=='attack_animation_confirmed' and done['status']=='confirmed_release_attack'
    assert t.observe(slot(27032505,.06,at=10.25),10.25,inputs(),frames=frames)==[]


def test_charge_membership_takes_precedence_over_erroneously_overlapping_hurt_set(frames):
    t=tracker((27032500,));t.submit('release',5,slot(27032500,.5,at=10.),10.)
    events=t.observe(slot(27032500,.55,at=10.05),10.05,inputs(),frames=frames)
    assert [e['event'] for e in events]==['physical_release_confirmed']
    assert t.pending_tactic==5
