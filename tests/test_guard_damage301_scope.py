"""Finite 19210 scope; unknown neighbors and ordinary Guard remain distinct."""
from copy import deepcopy
import json
import pytest
from pvpbot2.full_tactics import GUARD_DAMAGE19210_EVIDENCE, GUARD_DAMAGE19210_SHA, GUARD_DAMAGE_EVIDENCE
from test_guard_damage042_scope import create, CONFIG, ROOT, sample, pending_light
from tests.test_full_tactics_manager import manager, frames


def config():
    c=deepcopy(CONFIG)
    c['guard_damage19210_scope']='observed_guard_damage19210_v1'
    c['verified_animation_ids'].append(10019210)
    c['evidence_sha256'][GUARD_DAMAGE19210_EVIDENCE]=GUARD_DAMAGE19210_SHA
    current=json.loads((ROOT/'runs/analysis/full_tactics_001/spacing163/audit302/training_configuration.json').read_text())
    # The old semantic fixture predates reader15. This new contract binds reader15 explicitly.
    c['evidence_sha256']['pvpbot/memory/elden_ring.py']=current['evidence_sha256']['pvpbot/memory/elden_ring.py']
    return c


def test_real_frame_and_observation_evidence_has_same_nonemitting_effects(manager):
    m=create(manager,config());m.verify_evidence()
    evidence=json.loads((ROOT/GUARD_DAMAGE19210_EVIDENCE).read_text())
    assert len(evidence['actual_onsets'])==3
    assert {x['before']['animation_internal_id'] for x in evidence['actual_onsets']}=={10019000}
    assert all(x['current']['animation_clock_observed'] for x in evidence['actual_onsets'])
    effects=evidence['raw_entry']['events']['spEffects']
    # Reuse the already audited 19200 effect graph, not a new autonomous effect.
    old=json.loads((ROOT/GUARD_DAMAGE_EVIDENCE).read_text())
    assert '10019210' not in m.config.get('candidate_mapping',{})
    assert m.scope_reason(10019210,'unidentified_animation_semantics') is None
    assert m.scope_reason(10019211,'unidentified_animation_semantics')=='unidentified_animation_semantics'
    assert 10019210 not in m.idle_ids | m.guard_ids | m.attack_ids | set(m.category_ids)
    assert set(map(int,old['effect_graph']))=={173,174}
    assert {int(e['id']) for e in effects}=={173,174}


def test_reaction_clears_old_request_not_a_success_and_respects_cancel_phase(manager):
    m=create(manager,config());m.evidence_verified=True
    tracker=pending_light(m);r=sample(14751)
    r['slots'][0]['animation_internal_id']=10019210
    events=tracker.observe(r['slots'][0],r['read_ended'])
    assert events[0]['event']=='tactic_interrupted_before_confirmation'
    assert events[0]['result_clock']['animation_id']==10019210
    assert tracker.pending_tactic is None
    m.observe(r,control_available=True)
    assert not m.guard_active and not m.guard_reset_ready
    assert not m.gates['actions']['light']['allowed']
    assert not m.gates['actions']['roll']['allowed']


def test_current_opponent_adapter_uses_new_scope_without_observation_shape_change(tmp_path):
    from pvpbot2.full_opponent_backend import FullOpponentBackend
    from pvpbot2.frame_coverage_opponent import FrameCoverageOpponent
    manifest=json.loads((ROOT/'runs/frozen_opponents/full_v836_resource302v16/manifest.json').read_text())
    manifest['backend_options']['full_tactics_config']=json.loads(
        (ROOT/'runs/analysis/full_tactics_001/spacing163/audit302/training_configuration.json').read_text())
    a=FullOpponentBackend(ROOT,tmp_path,manifest,coverage=FrameCoverageOpponent(manifest['coverage_catalog']))
    assert a.backend.observation_space.shape==(8822,)
    assert a.backend._scope_reason(10019210) is None
    assert 10019210 in a.backend.full_tactic_manager.tracker.hurt_ids


@pytest.mark.parametrize('fault',['missing_evidence','false_idle','false_attack','unbound_id'])
def test_extension_rejects_unreviewed_or_success_like_semantics(manager,fault):
    c=config()
    if fault=='missing_evidence':c['evidence_sha256'].pop(GUARD_DAMAGE19210_EVIDENCE)
    if fault=='false_idle':c.setdefault('free_action_source_ids',[]).append(10019210)
    if fault=='false_attack':c['verified_attack_animation_ids'].append(10019210)
    if fault=='unbound_id':c['verified_animation_ids'].remove(10019210)
    with pytest.raises(ValueError,match='Guard19210 requires'):
        create(manager,c)
