from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from pvpbot2.full_opponent_backend import FullOpponentBackend
from pvpbot2.frozen_model_opponent import LifecycleObservation
from pvpbot2.frame_coverage_opponent import FrameCoverageOpponent, CoverageRollPrimitive
from pvpbot2.input_runtime import InputRuntime
from tests.test_input_runtime import FakeBackend, FakeLock
from tests.test_full_pvp_env import rows, own_action_row

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def manifest():
    # Exercise the frozen anchor with the reader it actually uses in the room.
    path=ROOT/'runs/training_desk/mirror_selfplay/after_human1391/trial_opponent/manifest.json'
    return json.loads(path.read_text(encoding='utf-8'))


def adapter(tmp_path, manifest, coverage=False):
    a=FullOpponentBackend(ROOT,tmp_path,manifest,
        coverage=FrameCoverageOpponent(manifest['coverage_catalog']) if coverage else None)
    runtime=InputRuntime(FakeBackend(),exclusive_lock=FakeLock(),full_tactics=True)
    a.bind(runtime,lambda event:None)
    a.reset('one',seed=123,identities=(11,12),equipment=None)
    return a


def observe(a, animation=10000000, phase=.1):
    row=own_action_row(rows(enemy_death=None,count=1)[0],animation,phase)
    row['input']=a.runtime.snapshot();row['input']['enabled']=True
    a.observe(row,round_id='one',lifecycle=LifecycleObservation(row['read_ended']))
    return row


def test_exact_current_normalization_and_shared_observation(tmp_path,manifest):
    a=adapter(tmp_path/'a',manifest)
    b=adapter(tmp_path/'b',manifest)
    row=observe(a)
    b.backend.local.row=deepcopy(row)
    direct=b.backend._frame(deepcopy(row))
    np.testing.assert_array_equal(a.current.vector,direct.observation)
    assert a.current.vector.shape==(8822,)
    assert a.backend.fixed_normalization()==manifest['normalization']
    b.backend.current=direct
    np.testing.assert_array_equal(a.backend.action_masks(),b.backend.action_masks())


def active_row(a,src,*,mode='opponent',held=('space','w'),anim=10020210):
    r=own_action_row(src,anim,.25)
    # rows() uses a 50 ms test clock. The frozen policy observes at 30 Hz.
    r['read_ended']=.011+r['sequence']/30
    for slot in r['slots']:
        slot['sample_ended']=r['read_ended']
    r['input']=dict(a.runtime.snapshot(),enabled=True,held=list(held),control_owner='policy')
    r.update(mode=mode,external_gap=False)
    return r


def test_active_worker_row_keeps_provenance_and_matches_learner_masks(tmp_path,manifest):
    peer=adapter(tmp_path/'peer',manifest)
    learner=adapter(tmp_path/'learner',manifest)
    log=[]
    peer.emit=log.append
    for src in rows(enemy_death=None,count=2):
        row=active_row(peer,src)
        before=deepcopy(row)
        lifecycle=LifecycleObservation(row['read_ended'])
        peer.observe(row,round_id='one',lifecycle=lifecycle)
        learner.observe(dict(deepcopy(row),mode='combat'),round_id='one',lifecycle=lifecycle)
        assert peer.current.combat_available and peer.backend.local.row['mode']=='combat'
        assert row==before and peer._worker_row is row and peer.backend.local.row is not row
        assert peer.backend.local.row['slots'] is row['slots']
        np.testing.assert_array_equal(peer.current.vector,learner.current.vector)
        mask=peer.backend.action_masks()
        np.testing.assert_array_equal(mask,learner.backend.action_masks())
        assert mask[15] and not mask[16] and not mask[17]
        mgr=peer.backend.full_tactic_manager
        assert mgr.heavy_scope_proof['expected_animation_id']==27032210
        assert mgr.sprint_proof['facing']['valid'] and mgr.sprint_proof['observedrunning']
    audit=[e for e in log if e['event']=='frozen_opponent_combat_view']
    assert len(audit)==1 and audit[0]['sequence']==0 and audit[0]['opponent_private']


@pytest.mark.parametrize('blocked',[
    'disabled','human','maintenance','maintenance_held','fault','gap','dead','draining','first_death'])
def test_disabled_and_nonpolicy_rows_never_open_combat_view(tmp_path,manifest,blocked):
    peer=adapter(tmp_path,manifest)
    row=active_row(peer,rows(enemy_death=None,count=1)[0])
    if blocked=='disabled':row['input']['enabled']=False
    if blocked=='human':row['input']['control_owner']='human'
    if blocked=='maintenance_held':row['input']['maintenance_held']=['e']
    if blocked=='fault':row['input']['fault_reason']='stopped'
    if blocked=='gap':row['external_gap']=True
    lc=LifecycleObservation(row['read_ended'],maintenance_active=blocked=='maintenance',
        death_draining=blocked=='draining',dead_latched=(blocked=='dead',False),
        first_death_at=row['read_ended'] if blocked=='first_death' else None)
    peer.observe(row,round_id='one',lifecycle=lc)
    assert peer.backend.local.row is row and not peer.current.combat_available
    assert peer.prepare(now=row['read_ended'],deterministic=False,blocked=False)['release_required']


def test_baseline_does_not_consume_first_live_decision(tmp_path,manifest):
    peer=adapter(tmp_path,dict(manifest,decision_period_s=.1))
    seed,live=rows(enemy_death=None,count=2)
    base=active_row(peer,seed,mode='armed',held=(),anim=10000000)
    base['input']['enabled']=False
    peer.observe(base,round_id='one',lifecycle=LifecycleObservation(base['read_ended']))
    assert peer.backend.local.row is base and not peer.current.combat_available
    row=active_row(peer,live)
    peer.observe(row,round_id='one',lifecycle=LifecycleObservation(row['read_ended']))
    assert peer.current.combat_available and peer.last_decision_at is None
    assert peer.backend.action_masks()[15]
    peer.last_decision_sequence=0
    peer.last_decision_at=base['read_ended']
    assert peer.prepare(now=row['read_ended'],deterministic=False,blocked=False)['reason']=='reaction_period'


def test_worker_rejects_reversed_identities_before_admission(tmp_path,manifest):
    peer=adapter(tmp_path,manifest)
    row=active_row(peer,rows(enemy_death=None,count=1)[0])
    row['slots'].reverse()
    with pytest.raises(ValueError,match='identity changed'):
        peer.observe(row,round_id='one',lifecycle=LifecycleObservation(row['read_ended']))


@pytest.mark.parametrize('anim,held',[(10000000,()),(10020210,('w',)),(10020210,('space',))])
def test_worker_mode_does_not_bypass_heavy_source(tmp_path,manifest,anim,held):
    peer=adapter(tmp_path,manifest)
    row=active_row(peer,rows(enemy_death=None,count=1)[0],held=held,anim=anim)
    peer.observe(row,round_id='one',lifecycle=LifecycleObservation(row['read_ended']))
    assert not peer.backend.action_masks()[15]


def test_coverage_closes_each_attack_until_its_cancel_window(tmp_path,manifest):
    a=adapter(tmp_path,manifest,coverage=True)
    row=observe(a,27032000,.1)
    mask=a.backend.action_masks()
    assert not mask[14] and not mask[15] and not mask[16]
    assert not mask[13]
    assert mask[12]
    # No release requested unless corresponding key really held/pending.
    assert not mask[17]
    assert a.backend.full_tactic_manager.gates['request_lead_s']==pytest.approx(1/30)


def test_unknown_coverage_cancel_is_closed_but_held_release_is_retained(tmp_path,manifest):
    a=adapter(tmp_path,manifest,coverage=True)
    observe(a,27033030,.1)  # airborne Light has no new attack/jump cancellation track
    mask=np.ones(27,dtype=bool)
    strict=a.coverage.action_mask(a.backend,mask)
    assert not strict[14] and not strict[15] and not strict[24]
    assert strict[12] and strict[17] and strict[20] and strict[23]


def test_coverage_only_actual_animation_counts(tmp_path,manifest):
    a=adapter(tmp_path,manifest,coverage=True)
    row=observe(a)
    c=a.coverage
    c.plan=next(p for p in c.plans if p['name']=='running_heavy')
    c.started_at=row['read_ended'];c.stage=0
    c.choose(a.backend,a.backend.action_masks(),now=row['read_ended'])
    assert c.seen[27032210]==0
    attack=own_action_row(row,27032210,.05);attack['read_ended']+=1/30
    attack['slots'][0]['sample_ended']=attack['read_ended']
    c.observe(attack,a.backend.full_tactic_manager)
    assert c.seen[27032210]==1
    c.observe(attack,a.backend.full_tactic_manager)
    assert c.seen[27032210]==1
    hurt=own_action_row(attack,10080000,.02);hurt['read_ended']+=1/30
    hurt['slots'][0]['sample_ended']=hurt['read_ended']
    c.observe(hurt,a.backend.full_tactic_manager)
    assert c.seen[27032210]==1  # Interruption does not erase observed start.


def test_slow_reaction_does_not_submit_new_action_between_decisions(tmp_path,manifest):
    m=deepcopy(manifest);m['decision_period_s']=.1
    a=adapter(tmp_path,m,coverage=True)
    row=observe(a)
    a.last_decision_at=row['read_ended']
    result=a.prepare(now=row['read_ended']+.033,deterministic=False,blocked=False)
    assert result==dict(skipped=True,reason='reaction_period',release_required=False)
    assert a.backend.sample is None
    assert a.prepare(now=row['read_ended']+.04,deterministic=False,blocked=True)['release_required']


def test_100ms_peer_executes_accepted_reset_between_decisions_without_policy_draw():
    a=FullOpponentBackend.__new__(FullOpponentBackend)
    calls=[]
    option=SimpleNamespace(prefix_due=lambda:True,advance_accepted_prefix=calls.append)
    a.backend=SimpleNamespace(full_tactic_manager=SimpleNamespace(guard_reset_option=option),sample=None)
    a.current=SimpleNamespace(sampled_at=100.033,sequence=11,combat_available=True)
    a.last_decision_at=100.;a.last_decision_sequence=10;a.period_s=.1
    a.runtime=SimpleNamespace(snapshot=lambda:dict(enabled=True,fault_reason=None))
    assert a.prepare(now=100.034,deterministic=False,blocked=False)['reason']=='reaction_period'
    assert len(calls)==1 and a.backend.sample is None and a.last_decision_sequence==10
    assert a.prepare(now=100.034,deterministic=False,blocked=True)['release_required']
    assert len(calls)==1


def test_coverage_backstep_does_not_change_learner_primitive():
    from pvpbot2.roll_primitive import FixedForwardRollPrimitive
    assert CoverageRollPrimitive().resolve(0,1,now=1).direction==0
    assert FixedForwardRollPrimitive().resolve(0,1,now=1).direction==1


def test_100ms_uses_three_fresh_samples_despite_sub_ms_jitter(tmp_path,manifest):
    from dataclasses import replace
    m=deepcopy(manifest);m['decision_period_s']=.1
    a=adapter(tmp_path,m,coverage=True)
    row=observe(a); initial=a.current
    decisions=[]
    for index in range(10):
        at=initial.sampled_at+index/30+(-.0003 if index%3==0 and index else 0)
        a.current=replace(initial,sequence=initial.sequence+index,sampled_at=at)
        result=a.prepare(now=at,deterministic=False,blocked=False)
        if not result.get('skipped'):
            decisions.append(index)
            a.backend.sample=None
    assert decisions==[0,3,6,9]
    assert a.prepare(now=at+.001,deterministic=False,blocked=True)['release_required']


def test_native_opponent_does_not_skip_fresh_frame_due_to_sub_ms_jitter(tmp_path,manifest):
    a=adapter(tmp_path,dict(manifest,decision_period_s=1/30),coverage=True)
    row=observe(a)
    a.last_decision_at=row['read_ended']-.0328
    result=a.prepare(now=row['read_ended'],deterministic=False,blocked=False)
    assert not result.get('skipped')
    assert result['decision'].observation.sampled_at==row['read_ended']


def test_coverage_charge_waits_for_actual_space_release_and_running_pose_exit(tmp_path,manifest):
    a=adapter(tmp_path,manifest,coverage=True)
    row=observe(a,10020210,.1)
    c=a.coverage
    c.plan=next(p for p in c.plans if p['name']=='early_charge_release')
    c.started_at=row['read_ended'];c.row['input']['held']=['space','w']
    mask=np.ones(27,dtype=bool)
    action=c.choose(a.backend,mask,now=row['read_ended'])
    assert action==(0,2,0) and not c.prepared
    c.row['input']['held']=[]
    assert c.choose(a.backend,mask,now=row['read_ended'])==(0,2,0)
    standing=adapter(tmp_path/'standing',manifest,coverage=True)
    stationary_row=observe(standing,10000000,.1)
    ready=standing.coverage
    ready.plan=deepcopy(c.plan);ready.started_at=stationary_row['read_ended']
    assert ready.choose(standing.backend,mask,now=stationary_row['read_ended'])==(0,2,4)
    assert ready.prepared


def test_coverage_interruption_restarts_preparation_without_erasing_actual_animation(tmp_path,manifest):
    a=adapter(tmp_path,manifest,coverage=True)
    row=observe(a)
    c=a.coverage
    c.plan=next(p for p in c.plans if p['name']=='charge_feint_second')
    c.stage=1;c.plan_seen={27032505};c.seen[27032505]=1
    hurt=own_action_row(row,5001,.05);hurt['read_ended']+=1/30
    hurt['slots'][0]['sample_ended']=hurt['read_ended']
    assert 5001 in a.backend.full_tactic_manager.tracker.hurt_ids
    c.observe(hurt,a.backend.full_tactic_manager)
    assert c.stage==0 and 27032505 not in c.plan_seen
    assert c.seen[27032505]==1
