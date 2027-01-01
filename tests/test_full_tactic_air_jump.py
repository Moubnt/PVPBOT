"""060 ep2a685: no second Jump inside an observed air Heavy."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from pvpbot2.frame_data import FrameData
from pvpbot2.full_tactic_contract import FullTacticTracker, evaluate_gates, KNOWN_AIR_HEAVY_JUMP_GATE_VERSION
from tests.test_full_tactic_contract import slot, inputs


@pytest.fixture(scope='module')
def frames():return FrameData.load()


@pytest.mark.parametrize('air',[27033230,27033240,27033250])
def test_verified_air_heavy_missing_jump_cancel_is_not_an_extra_jump_permission(frames,air):
    proof=evaluate_gates(frames,slot(air,.05),100.,inputs(('space',)))
    gate=proof['actions']['jump']
    assert not gate['allowed'] and gate['status']=='unknown'
    assert gate['original_reason']=='cancel_track_unknown_preserve_existing_mask'
    assert gate['jump_gate_version']==KNOWN_AIR_HEAVY_JUMP_GATE_VERSION
    assert proof['actions']['light']['allowed']  # Other unknown tactics retain their old semantics.
    assert 'jump_gate_version'not in proof['actions']['light']


@pytest.mark.parametrize('source',[27033270,27033271,10202000,10202030,99999999])
def test_no_expansion_to_landing_recovery_initial_jump_or_unrelated_unknown(frames,source):
    result=evaluate_gates(frames,slot(source,.05),100.,inputs())['actions']['jump']
    assert 'jump_gate_version'not in result


def test_unknown_clock_stays_unreliable_and_known_jump_cancel_is_preserved(frames):
    s=slot(27033240,.05);s['animation_clock_observed']=False
    result=evaluate_gates(frames,s,100.,inputs())['actions']['jump']
    assert not result['allowed'] and result['status']=='source_unreliable'
    assert 'jump_gate_version'not in result
    class KnownJump:
        def describe(self,*args):
            description=deepcopy(frames.describe(27032000,0.))
            description['cancels']=[{**description['cancels'][0],'kind':'Jump'}]
            return description
    # A synthetic future known Jump track must use its window; this is not a
    # claim that the current1.17 air Heavy has such a track.
    result=evaluate_gates(KnownJump(),slot(27033240,1.1),100.,inputs())['actions']['jump']
    assert result['status']=='applicable' and result['allowed']
    assert 'jump_gate_version'not in result


def test060_real_source_closes_jump_and_natural_successors_do_not_confirm_it(frames):
    evidence=json.loads((Path(__file__).parent/'fixtures/pending060_air_heavy_jump.json').read_text(encoding='utf-8'))
    start=evidence['start'];source=evidence['samples'][0]
    gate=evaluate_gates(frames,source['slot'],source['at'],source['input'])['actions']['jump']
    assert not gate['allowed']
    assert [event['operation']for event in evidence['actual_key_events']]==['press','release']
    # Inject the historical request only to check legacy confirmation semantics;
    # the patched actual action mask now prevents this submission.
    tracker=FullTacticTracker({12:evidence['jump_candidate']},hurt_animation_ids=[5000],timeout_s=2.)
    tracker.submit(start['action_id'],12,source['slot'],start['source_at'],submitted_at=start['submitted_at'])
    observed=[]
    for row in evidence['samples'][1:]:
        observed.extend(tracker.observe(row['slot'],row['at'],row['input']))
    assert len(observed)==1 and observed[0]['status']=='interrupted'
    assert observed[0]['result_clock']['animation_id']==5000
    # It stayed in a real attack/recovery for1.45s, not1.6s of free-state blocking.
    first_free=next(row for row in evidence['samples'] if row['slot']['animation_internal_id']==10020111)
    assert 1.4<first_free['at']-start['source_at']<1.5
