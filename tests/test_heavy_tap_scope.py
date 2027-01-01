from copy import deepcopy
import itertools,json,pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO

from pvpbot2.heavy_tap_scope import (HEAVY_TAP_SCOPE_V1 as HEAVY_TAP_SCOPE,JUMP_TARGETS,normalize_heavy_tap_scope,
                                    heavy_tap_source_proof)
from pvpbot2.attack_facing_gate import INTRINSIC_LANDRUN_RULE,LANDING_DIRECTION_RULE
from pvpbot2.full_tactic_policy import (prepare_heavy_tap_scope,prepare_attack_facing_rule,
                                      migrate_full_tactic_policy)
from pvpbot2.sprint_attack_distribution import SprintAttackDistribution
from pvpbot2.sprint_attack_gate import conditional_sprint_attack_blocked
from pvpbot2.frozen_inference import frozen_rollout_policy
from pvpbot2.model_migration import parameter_hashes,optimizer_state_hashes
from pvpbot2.checkpoint import capture_rng_state
from tests.test_full_tactics_manager import manager,frames
from test_full_tactic_policy import source,extended_schema,ENABLED_HEAVY_SOURCE
from test_guard_damage042_scope import create,CONFIG
from test_intrinsic_landrun_v4 import DATA


@pytest.fixture(autouse=True)
def one_thread():torch.set_num_threads(1)


def raw(identifier=10020210,phase=.25,held=('w','space'),dt=0):
    e=next(e for e in DATA['events']if e['event']=='full_tactic_decision')
    at=e['sprint_proof']['validity']['now']
    r=deepcopy(next(r for r in DATA['samples']if r['read_ended']==at))
    r['read_ended']+=dt;r['sequence']+=round(dt*20)
    for s in r['slots']:s['sample_ended']+=dt
    own=r['slots'][0]
    own.update(animation_internal_id=identifier,animation_a=identifier,animation_b=identifier,
               animation_elapsed_seconds=phase,animation_duration_seconds=3.,animation_speed=1.,
               animation_clock_companion=None)
    r['input'].update(held=list(held),pending={},enabled=True)
    return r


def scoped(manager):
    m=create(manager,{**deepcopy(CONFIG),'attack_facing_rule':INTRINSIC_LANDRUN_RULE,
                      'heavy_tap_scope':HEAVY_TAP_SCOPE})
    m.evidence_verified=True
    return m


def proof(r,move=False):
    return heavy_tap_source_proof(r,control_available=True,sprint_proof={'move_cancel_ready':move},
                                 jump_mapping={str(k):v for k,v in JUMP_TARGETS.items()})


@pytest.mark.parametrize('identifier',[10020210,2020210,10202125,10202126,10202127,*JUMP_TARGETS])
def test_finite_positive_sources_only(identifier):
    p=proof(raw(identifier));assert p['heavy_tap_allowed']
    assert p['kind']==('jumping'if identifier in JUMP_TARGETS else 'running')


@pytest.mark.parametrize('identifier',[10000000,10020111,10020113,10019001,27032000,
    5001,10202012,10202022,27033230,27033250,27033270,27033050,99999999])
def test_standing_walk_guard_hurt_unknown_or_already_attacking_air_not_admitted(identifier):
    assert not proof(raw(identifier))['heavy_tap_allowed']


@pytest.mark.parametrize('identifier',[10026020,10320111,10202040,27111])
def test_measured_transition_needs_actual_Space_and_late_roll_needs_Move(identifier):
    assert not proof(raw(identifier,held=('w',)),move=True)['heavy_tap_allowed']
    assert proof(raw(identifier),move=True)['heavy_tap_allowed']
    if identifier==27111:assert not proof(raw(identifier),move=False)['heavy_tap_allowed']


def test_unreliable_mapping_and_source_fail_closed():
    r=raw(10202030)
    assert not heavy_tap_source_proof(r,control_available=True,sprint_proof={},jump_mapping={})['heavy_tap_allowed']
    for change in ({'valid':False},{'animation_speed':.5},{'animation_clock_observed':False},
                   {'sample_ended':r['read_ended']-.076}):
        changed=deepcopy(r);changed['slots'][0].update(change)
        assert not proof(changed)['heavy_tap_allowed']


def test_global_mask_only_changes_Heavy_and_saved_mask_is_enforced(manager):
    cfg={**deepcopy(CONFIG),'attack_facing_rule':INTRINSIC_LANDRUN_RULE,'heavy_tap_scope':None}
    old=create(manager,cfg);old.evidence_verified=True
    new=scoped(manager)
    for identity in (10000000,10020111,10020210,10202030,27033250):
        r=raw(identity);old.reset();new.reset()
        old.observe(r,control_available=True);new.observe(r,control_available=True)
        before=old.mask(np.ones(16,bool));after=new.mask(np.ones(16,bool))
        assert np.array_equal(np.delete(before,[15,16,17]),np.delete(after,[15,16,17]))
        assert not after[16]and not after[17]
        assert after[15] == (before[15]and new.heavy_scope_proof['heavy_tap_allowed'])
        assert old.backend.schema['sha256']==new.backend.schema['sha256']
        for tactic in (4,5):
            s=SimpleNamespace(from_sample_id=new.sprint_proof['sample_id'],sampled_action=(1,0,tactic))
            with pytest.raises(RuntimeError,match='HeavyTap scope'):new.record_sample(s)
    r=raw(10000000);new.reset();new.observe(r,control_available=True)
    s=SimpleNamespace(from_sample_id=new.sprint_proof['sample_id'],sampled_action=(1,0,3))
    with pytest.raises(RuntimeError,match='HeavyTap scope'):new.record_sample(s)


@pytest.mark.parametrize('identifier,held,phase',[(10020210,('w','space'),.25),
    (10202126,('s',),.0666664),(27111,('s','space'),.73338)])
def test_real_source_manager_and_joint_PPO_scope_support_match_all27(manager,identifier,held,phase):
    m=scoped(manager);r=raw(identifier,phase,held);m.observe(r,control_available=True)
    mask=m.mask(np.ones(16,bool));assert mask[15] and not mask[16:18].any()
    p=m.sprint_proof
    d=SprintAttackDistribution((9,3,15),attack_facing_rule=INTRINSIC_LANDRUN_RULE)
    d.proba_distribution(torch.zeros(1,27)).set_context(running=p['observedrunning'],
        locomotion=p['observedlocomotion'],sprint_held=p['observedsprintheld'],
        move_cancel_ready=p['move_cancel_ready'],intrinsic_running_risk=p.get('intrinsic_running_risk',False))
    d.apply_masking(mask[None])
    for direction,sprint in itertools.product(range(9),range(3)):
        blocked=conditional_sprint_attack_blocked(p,direction,sprint)
        prob=d.log_prob(torch.tensor([[direction,sprint,3]])).exp().item()
        assert (prob==0)==blocked
        sample=SimpleNamespace(action_id='scope',from_sample_id=p['sample_id'],
            sampled_action=(direction,sprint,3),actual_mask=tuple(mask),log_probability=-1.)
        if blocked:
            with pytest.raises(RuntimeError):m.record_sample(sample)
        else:m.record_sample(sample)


@pytest.mark.parametrize('held,pending',[(('heavy',),{}),((),{'heavy':'old'} )])
def test_old_hold_or_queued_Heavy_rejected_at_first_active_source(manager,held,pending):
    m=scoped(manager);r=raw(held=held);r['input']['pending']=pending
    with pytest.raises(RuntimeError,match='new control boundary'):m.observe(r,control_available=True)
    assert not m.heavy_scope_boundary_verified
    r=raw();m.observe(r,control_available=True)
    assert m.heavy_scope_boundary_verified
    # A later finite tap keydown is not confused with a migrated persistent hold.
    r=raw(held=('heavy','w','space'),dt=.05);m.observe(r,control_available=True)
    assert not m.mask(np.ones(16,bool))[16:18].any()
    m.reset();assert not m.heavy_scope_boundary_verified


@pytest.mark.parametrize('jumping,aligned',[(False,True),(True,True),(True,False)])
def test_saved_scope_mask_with_v4_joint_all27_combinations(jumping,aligned):
    d=SprintAttackDistribution((9,3,15),attack_facing_rule=INTRINSIC_LANDRUN_RULE)
    d.proba_distribution(torch.zeros(1,27)).set_context(running=not jumping,locomotion=False,
        sprint_held=False,jumping=jumping,jumping_aligned=aligned)
    mask=np.ones((1,27),bool);mask[:,[16,17]]=False;d.apply_masking(mask)
    for direction,sprint in itertools.product(range(9),range(3)):
        allowed=aligned if jumping else direction in (1,5,8)
        assert (d.log_prob(torch.tensor([[direction,sprint,3]])).exp().item()>0)==allowed
        for tactic in (4,5):assert d.log_prob(torch.tensor([[direction,sprint,tactic]])).exp().item()==0
    assert torch.isfinite(d.entropy()).all()


def test_old_default_explicit_migration_and_synthetic_restore_same_support(source,tmp_path):
    migrate_full_tactic_policy(source,observation_schema=extended_schema(source),source_action_semantics=ENABLED_HEAVY_SOURCE)
    assert getattr(source.policy,'heavy_tap_scope',None) is None
    prepare_attack_facing_rule(source,INTRINSIC_LANDRUN_RULE,migrate=True)
    params,adam=parameter_hashes(source),optimizer_state_hashes(source)
    rng=capture_rng_state()
    with pytest.raises(ValueError,match='explicit'):prepare_heavy_tap_scope(source,HEAVY_TAP_SCOPE)
    source.rollout_buffer.pos=3;source._last_obs=np.zeros((1,source.observation_space.shape[0]))
    manifest=prepare_heavy_tap_scope(source,HEAVY_TAP_SCOPE,migrate=True)
    assert manifest['old_rollout_discarded']['pos']==3 and source.rollout_buffer.pos==0 and source._last_obs is None
    assert parameter_hashes(source)==params and optimizer_state_hashes(source)==adam
    after_rng=capture_rng_state()
    assert after_rng['python']==rng['python']
    assert pickle.dumps(after_rng['numpy'])==pickle.dumps(rng['numpy'])
    assert torch.equal(after_rng['torch_cpu'],rng['torch_cpu'])
    assert prepare_heavy_tap_scope(source,HEAVY_TAP_SCOPE) is None
    with pytest.raises(ValueError,match='explicit'):prepare_heavy_tap_scope(source,None)
    with pytest.raises(ValueError,match='v4'):prepare_attack_facing_rule(source,LANDING_DIRECTION_RULE,migrate=True)
    obs=torch.zeros(1,source.observation_space.shape[0]);mask=np.ones((1,27),bool);mask[:,[15,16,17]]=False
    action=torch.tensor([[0,0,0]])
    expected=source.policy.evaluate_actions(obs,action,action_masks=mask)
    source.save(tmp_path/'synthetic_scope')
    loaded=MaskablePPO.load(tmp_path/'synthetic_scope',device='cpu',env=None)
    frozen,_=frozen_rollout_policy(loaded,device='cpu')
    for p in (loaded.policy,frozen):
        assert p.heavy_tap_scope==HEAVY_TAP_SCOPE
        for a,b in zip(expected,p.evaluate_actions(obs,action,action_masks=mask)):torch.testing.assert_close(a,b,rtol=0,atol=0)
        for tactic in (3,4,5):assert p.get_distribution(obs,action_masks=mask).log_prob(torch.tensor([[0,0,tactic]])).exp().item()==0


def test_strict_version_and_CLI_validation():
    assert normalize_heavy_tap_scope(None) is None
    for bad in ({'enabled':True},{**HEAVY_TAP_SCOPE,'version':'unknown'},{**HEAVY_TAP_SCOPE,'enabled':1}):
        with pytest.raises(ValueError):normalize_heavy_tap_scope(bad)
    from scripts.train_live import parser,validate_full_tactics_scope
    args=parser().parse_args(['--migrate-heavy-tap-scope'])
    with pytest.raises(ValueError,match='resume'):validate_full_tactics_scope(args)
