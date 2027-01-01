"""Finite 004/015/042/058 Guard walking roles; never actual RUN or unknown body."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch

from pvpbot2.full_tactics import FullTactics, GUARD_WALK_RESET_EVIDENCE, GUARD_WALK_RESET_SCOPE
from pvpbot2.sprint_attack_gate import conditional_sprint_attack_blocked
from pvpbot2.sprint_attack_distribution import SprintAttackDistribution
from tests.test_full_tactics_manager import manager, frames, row

ROOT=Path(__file__).resolve().parents[1]
RECORDED={r['sequence']:r for r in json.loads((ROOT/'runs/analysis/full_tactics_001/guard_walk_reset042_audit/real042_rows.json').read_text(encoding='utf-8'))}
PROBE058=json.loads((ROOT/'runs/live/full_tactics_guard_a_body_probe_058/probe_result.json').read_text(encoding='utf-8'))


def reviewed(existing,*,bind=True,scope=None):
    backend=existing.backend;config=deepcopy(existing.config)
    config['guard_reset_walk_scope']=deepcopy(GUARD_WALK_RESET_SCOPE if scope is None else scope)
    config['guard_animation_ids']=sorted(set(config['guard_animation_ids'])|{10000100})
    config['verified_animation_ids']=sorted(set(config['verified_animation_ids'])|{10000100,10020110,10020111,10020112,10020113})
    if bind:
        config['evidence_sha256'].update(GUARD_WALK_RESET_EVIDENCE)
        for relative in GUARD_WALK_RESET_EVIDENCE:
            path=backend.root/relative;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes((ROOT/relative).read_bytes())
    backend.schema=deepcopy(backend.schema['prefix_schema'])
    backend.observation_space=gym.spaces.Box(-1,1,(8433,),dtype=np.float32)
    return FullTactics(backend,config)


def actual_source():
    result=deepcopy(RECORDED[242]);assert result['mode']=='combat_probe';result['mode']='combat';return result


def test_actual_D_Space_Guard_source_becomes_Light_choice_with_same_observation_shape(manager):
    source=actual_source();manager.observe(source,control_available=True)
    assert manager.gates['actions']['light']['allowed']
    assert not manager.guard_reset_ready and not manager.mask(np.ones(16,bool))[14]
    updated=reviewed(manager);before_shape=updated.backend.observation_space.shape
    updated.observe(source,control_available=True)
    mask=updated.mask(np.ones(16,bool))
    assert updated.guard_reset_ready and mask[14] and mask[12]
    assert not conditional_sprint_attack_blocked(updated.sprint_proof,4,0)
    obs=updated.append(np.zeros(8433,np.float32),source)
    assert obs.shape==before_shape and obs[8433+updated.names.index('self_guard_reset_attack_ready')]==1
    assert updated.backend.tactic_confirmation.pending_tactic is None and updated.tracker.pending_tactic is None
    assert RECORDED[243]['slots'][0]['animation_internal_id']==27032000
    assert set(RECORDED[243]['input']['held'])=={'d','space'}


def test_actual_probe058_A_Space_Guard_body20112_source_becomes_Light_choice(manager):
    recorded=next(case['A_Space_Guard_probe'] for case in PROBE058['cases']
                  if 'A_Space_Guard_probe' in case)
    exact=recorded['exact_source']
    assert (recorded['status'],recorded['required_source_sequence'],recorded['result_animation_id']) == (
        'observed_Light1',exact['sequence'],27032000)
    assert exact['held']==['a','guard','space'] and exact['right_attack_gate']['allowed']
    source=actual_source();own=source['slots'][0]
    body=exact['body_clock'];guard=exact['guard_clock']
    own.update(animation_internal_id=body['animation_id'],animation_elapsed_seconds=body['phase_s'],
               animation_duration_seconds=body['duration_s'],animation_speed=body['speed'])
    own['animation_clock_companion'].update(animation_id=guard['animation_id'],
        elapsed_seconds=guard['phase_s'],duration_seconds=guard['duration_s'])
    source['input']['held']=exact['held'];source['input']['pending']=exact['input_pending']
    updated=reviewed(manager);updated.observe(source,control_available=True)
    assert updated.guard_reset_ready and updated.mask(np.ones(16,bool))[14]
    admission=updated.sprint_proof['guard_reset_admission']
    assert admission['body_animation_id']==10020112
    assert admission['guard_animation_id']==10019000
    assert admission['guard_key_actually_held'] and admission['space_actually_held']
    assert admission['right_attack_allowed']


@pytest.mark.parametrize('body',[10020110,10020111,10020112,10020113])
@pytest.mark.parametrize('guard_id',[10019000,10019001,10000100])
def test_finite_measured_bodies_share_guard_layer_permission_without_pair_patches(manager,body,guard_id):
    updated=reviewed(manager);source=actual_source()
    source['slots'][0]['animation_internal_id']=body
    source['slots'][0]['animation_clock_companion']['animation_id']=guard_id
    updated.observe(source,control_available=True)
    assert updated.guard_reset_ready and updated.mask(np.ones(16,bool))[14]


@pytest.mark.parametrize('change',['unmeasured_body','actual_RUN','unknown_body','no_guard_key','no_layer','unknown_guard_phase','unknown_raw_phase','nonunit_speed','stale','control_unavailable'])
def test_no_running_or_missing_guard_unknown_source_exemption(manager,change):
    updated=reviewed(manager);source=actual_source();own=source['slots'][0]
    if change=='unmeasured_body':own['animation_internal_id']=10020114
    elif change=='actual_RUN':own['animation_internal_id']=10020210
    elif change=='unknown_body':own['animation_internal_id']=12345678
    elif change=='no_guard_key':source['input']['held']=['d','space']
    elif change=='no_layer':own['animation_clock_companion']=None
    elif change=='unknown_guard_phase':own['animation_clock_companion']['elapsed_seconds']=None
    elif change=='unknown_raw_phase':own['animation_elapsed_seconds']=None
    elif change=='nonunit_speed':own['animation_speed']=2.
    elif change=='stale':own['sample_ended']-=.2
    updated.observe(source,control_available=change!='control_unavailable')
    assert not updated.guard_reset_ready
    # An unknown body can still have an independently legal ordinary Light;
    # it must not acquire the reviewed Guard-reset admission.
    if change in ('actual_RUN','no_guard_key','no_layer','unknown_guard_phase'):
        assert not updated.mask(np.ones(16,bool))[14]
    if change=='actual_RUN':assert updated.sprint_proof['observedrunning']


def test_no_Space_legacy_guard_reset_remains_and_closed_RightAttack_does_not_open(manager):
    updated=reviewed(manager);source=actual_source();source['input']['held']=['d','guard']
    updated.observe(source,control_available=True)
    assert updated.guard_reset_ready and updated.mask(np.ones(16,bool))[14]
    source['slots'][0]['animation_clock_companion'].update(elapsed_seconds=.72,duration_seconds=1.)
    updated.observe(source,control_available=True)
    assert not updated.gates['actions']['light']['allowed'] and not updated.guard_reset_ready


def test_source_all_joint_choices_match_shared_policy_distribution(manager):
    from pvpbot2.animation_categories import AnimationVocabulary,make_animation_category_schema
    from pvpbot2.full_tactic_policy import FullTacticMaskablePolicy
    from pvpbot2.sprint_attack_distribution import sprint_attack_observation_layout
    from tests.test_sprint_attack_distribution import _observation
    # A real D body must be a categorical lookup token, never a numeric ID or
    # a substitute W token. The saved production vocabulary includes it.
    vocab=AnimationVocabulary((10000000,10020110,10020113,10020210,27032000),{})
    old_prefix=manager.backend.schema['prefix_schema']
    manager.backend.schema['prefix_schema']=make_animation_category_schema(old_prefix['prefix_schema'],vocab)
    updated=reviewed(manager);source=actual_source();updated.observe(source,control_available=True)
    p=updated.sprint_proof;mask=updated.mask(np.ones(16,bool))
    schema=updated.backend.schema;layout=sprint_attack_observation_layout(schema['prefix_schema'])
    prefix=_observation(layout,token=vocab.token(10020113),sprint=True)
    prefix[:,layout['indices']['held_d']]=1.
    obs=updated.append(prefix.numpy()[0],source)
    owner=SimpleNamespace(full_tactic_schema=schema,animation_category_schema=schema['prefix_schema'])
    FullTacticMaskablePolicy._set_sprint_attack_context(owner,torch.as_tensor(obs[None]))
    assert not owner._sprint_attack_context['locomotion'].item()
    dist=SprintAttackDistribution((9,3,15)).proba_distribution(torch.zeros(1,27))
    dist.apply_masking(mask[None]);dist.set_context(**owner._sprint_attack_context)
    for d in range(9):
        for s in range(3):
            expected=conditional_sprint_attack_blocked(p,d,s)
            assert bool(dist._blocked_for(torch.tensor([d]),torch.tensor([s]))[0])==expected
            for t in (2,3,4):
                actual=bool(dist.log_prob(torch.tensor([[d,s,t]])).exp()[0]>0)
                assert actual==bool(mask[d] and mask[9+s] and mask[12+t] and not expected)


def test_missing_bound_evidence_and_unmeasured_configuration_rejected(manager):
    updated=reviewed(manager,bind=False)
    with pytest.raises(ValueError,match='bound 004/015/042/058'):updated.observe(actual_source(),control_available=True)


def test_actual_RUN_cannot_be_added_to_scope(manager):
    scope=deepcopy(GUARD_WALK_RESET_SCOPE);scope['body_animation_ids'].append(10020210)
    with pytest.raises(ValueError,match='finite measured'):reviewed(manager,scope=scope)
