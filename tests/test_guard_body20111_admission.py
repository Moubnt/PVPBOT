from copy import deepcopy
from pathlib import Path
import json

import gymnasium as gym
import numpy as np
import pytest

from pvpbot2.full_tactics import FullTactics, GUARD_BODY20111_EVIDENCE, GUARD_BODY20111_SCOPE
from pvpbot2.sprint_attack_gate import conditional_sprint_attack_blocked
from tests.test_full_tactics_manager import manager, frames

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def recorded_rows():
    source=ROOT/'runs/analysis/full_tactics_001/guard_body20111_audit_001/real011_rows.json'
    rows={('011',r['sequence']):r for r in json.loads(source.read_text(encoding='utf-8'))}
    with (ROOT/'runs/live/full_tactics_guard_body20111_probe_015/learner/samples.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line)
            if row['sequence']==235:
                rows[('015',235)]=row
                break
    return rows


def construct_reviewed(existing, *, scope=None, bind=True):
    backend=existing.backend
    config=deepcopy(existing.config)
    config['guard_reset_body20111_scope']=deepcopy(GUARD_BODY20111_SCOPE if scope is None else scope)
    if bind:
        config['evidence_sha256'].update(GUARD_BODY20111_EVIDENCE)
        for relative in GUARD_BODY20111_EVIDENCE:
            target=backend.root/relative; target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes((ROOT/relative).read_bytes())
    backend.schema=deepcopy(backend.schema['prefix_schema'])
    backend.observation_space=gym.spaces.Box(-1,1,(8433,),dtype=np.float32)
    return FullTactics(backend,config)


@pytest.mark.parametrize('source',[('011',2187),('015',235)])
def test_real_011_and_015_sources_open_choice_without_forcing_Light(manager,recorded_rows,source):
    row=deepcopy(recorded_rows[source])
    if source[0]=='015':
        # The mechanical recorder labels its stream combat_probe. Check this
        # recorded physical pose under the live admission mode, without
        # changing any clocks, keys, animation fields or source timestamps.
        assert row['mode']=='combat_probe'
        row['mode']='combat'
    manager.observe(row,control_available=True)
    old=manager.mask(np.ones(16,dtype=bool))
    assert manager.gates['actions']['light']['allowed'] and not old[14]
    assert not manager.guard_reset_ready
    reviewed=construct_reviewed(manager)
    reviewed.observe(row,control_available=True)
    mask=reviewed.mask(np.ones(16,dtype=bool))
    assert mask[14] and mask[12]  # Light is a choice; None remains legal.
    assert reviewed.guard_reset_ready and not reviewed.sprint_proof['attackblocked']
    assert not conditional_sprint_attack_blocked(reviewed.sprint_proof,0,0)
    observation=reviewed.append(np.zeros(8433,dtype=np.float32),row)
    assert observation[8433+reviewed.names.index('self_guard_reset_attack_ready')]==1.
    assert reviewed.backend.tactic_confirmation.pending_tactic is None
    assert reviewed.tracker.pending_tactic is None  # No automatic technique submission.


@pytest.mark.parametrize('change',['different_body','different_guard','no_guard_layer','no_guard_key','unknown_body'])
def test_only_the_exact_measured_pair_gets_readiness(manager,recorded_rows,change):
    reviewed=construct_reviewed(manager)
    row=deepcopy(recorded_rows[('011',2187)])
    if change=='different_body': row['slots'][0]['animation_internal_id']=10020112
    elif change=='different_guard': row['slots'][0]['animation_clock_companion']['animation_id']=10019000
    elif change=='no_guard_layer': row['slots'][0]['animation_clock_companion']=None
    elif change=='no_guard_key': row['input']['held']=['space']
    elif change=='unknown_body': row['slots'][0]['animation_internal_id']=12345678
    reviewed.observe(row,control_available=True)
    assert not reviewed.guard_reset_ready
    if change=='unknown_body':
        # Unknown body cannot enter a live frame through the existing scope.
        assert reviewed.scope_reason(12345678,'unknown_scope')=='unknown_scope'
    else:
        assert not reviewed.mask(np.ones(16,dtype=bool))[14]


def test_unknown_Guard_phase_never_creates_readiness(manager,recorded_rows):
    reviewed=construct_reviewed(manager)
    row=deepcopy(recorded_rows[('011',2187)])
    row['slots'][0]['animation_clock_companion']['elapsed_seconds']=None
    reviewed.observe(row,control_available=True)
    assert not reviewed.guard_reset_ready and not reviewed.mask(np.ones(16,dtype=bool))[14]


def test_actual_running_still_requires_observed_W100_and_sampled_W(manager,recorded_rows):
    reviewed=construct_reviewed(manager)
    row=deepcopy(recorded_rows[('011',2187)])
    row['slots'][0]['animation_internal_id']=10020210
    row['input']['held']=['guard','space','w']
    reviewed.observe(row,control_available=True)
    assert reviewed.sprint_proof['observedrunning'] and not reviewed.guard_reset_ready
    assert not reviewed.sprint_proof['w_held_100ms']
    assert not reviewed.mask(np.ones(16,dtype=bool))[14]
    for tick in (1,2):
        current=deepcopy(row); current['sequence']+=tick; current['read_ended']+=tick*.05
        for slot in current['slots']: slot['sample_ended']+=tick*.05
        reviewed.observe(current,control_available=True)
    assert reviewed.sprint_proof['w_held_100ms'] and not reviewed.guard_reset_ready
    assert not conditional_sprint_attack_blocked(reviewed.sprint_proof,1,0)
    assert conditional_sprint_attack_blocked(reviewed.sprint_proof,0,0)
    assert conditional_sprint_attack_blocked(reviewed.sprint_proof,6,0)


def test_missing_evidence_binding_prevents_live_observation(manager,recorded_rows):
    reviewed=construct_reviewed(manager,bind=False)
    with pytest.raises(ValueError,match='bound 015'):
        reviewed.observe(recorded_rows[('011',2187)],control_available=True)


def test_unreviewed_pair_configuration_rejected(manager):
    altered={**GUARD_BODY20111_SCOPE,'body_animation_id':10020210}
    with pytest.raises(ValueError,match='only the measured'):
        construct_reviewed(manager,scope=altered)


def test_maintenance_still_has_only_unique_None(manager,recorded_rows):
    reviewed=construct_reviewed(manager)
    reviewed.observe(recorded_rows[('011',2187)],control_available=False)
    assert np.flatnonzero(reviewed.mask(np.ones(16,dtype=bool))).tolist()==[0,9,12]
