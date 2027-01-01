"""Opt-in full tactic observation and admission, retaining the paired HP lifecycle.

This component does not select tactics, extend None, or execute a combo. Its
configuration binds actual observed animations and scoped mechanical evidence.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

from .full_tactic_contract import FullTacticTracker, evaluate_gates, TACTICS
from .full_tactic_policy import (make_full_tactic_schema, full_tactic_observation_space,
                                 CompiledFullTacticObservation, FP_FEATURES)
from .sprint_attack_gate import (capture_full_tactic_sprint_attack_gate,
                                  conditional_sprint_attack_blocked, move_cancel_observation)
from .tactic_confirmation import _clock
from .attack_facing_gate import normalize_rule, GUARD_ORIGIN_VERSION, INTRINSIC_RUN_SCOPE_VERSIONS
from .heavy_tap_scope import (normalize_heavy_tap_scope, heavy_tap_source_proof,
                              heavy_tap_conditional_blocked)


VERSION = 'full_tactics_observed_contract_v5_hurt_release_optin'
EXHAUSTED_ROLL_GATE_VERSION = 'observed_raw_stamina_nonpositive_blocks_new_roll_v1'
EXHAUSTED_JUMP_GATE_VERSION = 'negative_raw_stamina_blocks_new_jump_v1'
GUARD_PENDING_INDEPENDENCE_VERSION = 'held_unknown_guard_preserves_independent_light_roll_v1'
SAMPLED_GUARD_RESET_VERSION = 'sampled_light_preserves_guard_reset_v1'
SKILL_BUFF_REFRESH_GATE_VERSION = 'observed_fire_spear_buff_below_5s_new_skill_only_v1'
GUARD_DAMAGE19210_EVIDENCE='runs/analysis/full_tactics_001/spacing163/audit301/guard19210_evidence.json'
GUARD_DAMAGE19210_SHA='71656958a4f291a2c38eb2c4c22be894ff7a653b194b0570b109ce69c68f6648'
RELEASES = {5: 'heavy', 8: 'skill', 11: 'guard'}
HOLDS = {4: 'heavy', 7: 'skill', 10: 'guard'}
BASE_NAMES = ('self_w_held_100ms', 'self_control_observed', 'self_control_available',
              'self_guard_layer_valid', 'self_guard_active', 'self_guard_phase_over_3',
              'self_guard_reset_attack_ready', 'self_charge_active', 'self_charge_phase_over_3', 'self_buff_observed',
              'self_buff_active', 'self_buff_remaining_over_60')

SHORT_JUMP_LIGHT_EVIDENCE = 'runs/analysis/full_tactics_001/short_jump_light_clock_audit_001/audit_001.json'
SHORT_JUMP_LIGHT_PHASE_S = .21666884422302246
SHORT_JUMP_LIGHT_PHASE_TOLERANCE_S = 1e-4
PENDING_DIRECT_HEAVY_RELEASE_EVIDENCE = 'runs/analysis/full_tactics_001/timeout030_execution_audit/audit.json'
PENDING_DIRECT_HEAVY_RELEASE_SCOPE = dict(version='observed_short_jump_direct_Heavy_release_v1',
    source_animation_id=10202030,attack_animation_id=27033250,pending_tactic=3,
    maximum_source_interval_s=.075,keeps_original_attack_request=True)

GUARD_BODY20111_EVIDENCE = {
    'runs/live/full_tactics_guard_body20111_probe_015/probe_result.json':
        '81badad685ae0167d3148f8332b29371621ca5a7a5016fd1b3bfaf05448dbe73',
    'runs/analysis/full_tactics_001/guard_body20111_audit_001/audit.json':
        '58244b6be12cbbfad03bdf78ea2f4a41de7574758ea87eebf6e28fded0976d04',
}
GUARD_BODY20111_SCOPE = dict(version='measured_body20111_Guard19001_reset_v1',
    body_animation_id=10020111,guard_animation_id=10019001,
    required_actual_held=['guard','space'])

GUARD_WALK_RESET_EVIDENCE = {
    'runs/live/full_tactics_probe_004/probe_result.json':
        '23c2335c883f1b51db242ec2a590da66e3a78ab2bc2ec2bcc98e188115a996d0',
    'runs/live/full_tactics_guard_body20111_probe_015/probe_result.json':
        '81badad685ae0167d3148f8332b29371621ca5a7a5016fd1b3bfaf05448dbe73',
    'runs/live/full_tactics_guard_d_space_probe_042/probe_result.json':
        'ae4ba751d957a3e045fa519cf4bdfb6243f7e26af689b3eb3ba6643674bd801a',
    'runs/analysis/full_tactics_001/guard_walk_reset042_audit/audit.json':
        '856bbfec63baf5e6d2a51ebc70d9fe7c3b65c7e14b9c8a8ec4e19f7d9ef96570',
    'runs/live/full_tactics_guard_a_body_probe_058/probe_result.json':
        '635d2cbf83c054f63738f51deb5067e8459fff0b2109878eff875682c1d4a093',
}
GUARD_WALK_RESET_SCOPE = dict(version='measured_nonrunning_Guard_walk_reset_v3',
    body_animation_ids=[10020110,10020111,10020112,10020113],
    guard_animation_ids=[10000100,10019000,10019001],
    direct_guard_body_ids=[10000100,10019000],required_actual_held=['guard'],
    requires_observed_RightAttack_permission=True,actual_running_exempted=False,
    body20112_status='A_Guard_Space_direct_Light_entry_observed_probe058')

GUARD_DAMAGE_EVIDENCE = 'runs/analysis/full_tactics_001/guard_damage042_scope_audit/audit.json'
GUARD_DAMAGE_EVIDENCE_SHA256 = 'd0cf71ec2c3aa89ae28b2ae574891e88804851efdfe7eaf2b4a190708f3ae071'
GUARD_DAMAGE_SCOPE = dict(version='observed_f10_guard_damage_nonemitting_scope_v1',
    animation_ids=[10019200], pending_request_result='interrupted',
    evidence=GUARD_DAMAGE_EVIDENCE, sha256=GUARD_DAMAGE_EVIDENCE_SHA256,
    expands_guard_success_or_idle=False, reconstructs_unknown_clock=False)

RIPOSTE_EVIDENCE = 'runs/analysis/full_tactics_001/riposte053_scope/certificate.json'
RIPOSTE_EVIDENCE_SHA256 = '9aace5f4274ac3b6e7ae071d41fa029f1310a3adcad09ced5bfb6eab95468e90'
RIPOSTE_SCOPE = dict(version='observed_f27_riposte_lifecycle_v1',
    attack_ids=[27031700], receiver_ids=[70010],
    evidence=RIPOSTE_EVIDENCE, sha256=RIPOSTE_EVIDENCE_SHA256,
    receiver_pending_request_result='interrupted', reconstructs_unknown_clock=False)

def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value)

def scaled(value, divisor=1.):
    return float(np.clip(value/divisor,-1,1)) if finite(value) else 0.


def fp_observation_features(row):
    """Already-read local actor resources; unknown differs from observed empty FP."""
    values = dict.fromkeys(FP_FEATURES, 0.)
    now = row.get('read_ended')
    slots = row.get('slots', ())
    for index, actor in enumerate(('self', 'enemy')):
        if len(slots) <= index or not isinstance(slots[index], dict):
            continue
        raw = slots[index]
        current, maximum = raw.get('fp'), raw.get('max_fp')
        stamp = raw.get('sample_ended', raw.get('read_ended'))
        errors = raw.get('read_errors')
        valid = (raw.get('valid') is True and not row.get('external_gap')
                 and isinstance(errors, dict) and 'fp' not in errors and 'max_fp' not in errors
                 and finite(now) and finite(stamp) and 0 <= now-stamp <= .075
                 and finite(current) and finite(maximum) and maximum > 0 and 0 <= current <= maximum)
        if valid:
            values[actor+'_fp_fraction'] = float(current/maximum)
            values[actor+'_fp_valid'] = 1.
    return values


class FullTactics:
    def __init__(self, backend, configuration):
        self.backend = backend
        if isinstance(configuration, (str, Path)):
            configuration = json.loads((backend.root/Path(configuration)).read_text(encoding='utf-8'))
        if not isinstance(configuration, dict) or configuration.get('schema') != 'pvpbot2_full_tactics_v1':
            raise ValueError('explicit full tactics configuration required')
        self.config = deepcopy(configuration)
        from .fp_resource import VERSION as FP_RESOURCE_VERSION
        self.resource_tactics = self.config.get('fp_resource_version') is not None
        if self.resource_tactics and self.config['fp_resource_version'] != FP_RESOURCE_VERSION:
            raise ValueError('unknown FP resource action contract')
        self.tactic_count = 16 if self.resource_tactics else 15
        free_stop_version=self.config.get('free_stop_light_direction_version')
        if free_stop_version not in (None,'source_matched_free_stop_light_v1'):
            raise ValueError('unknown free stop Light direction contract')
        backend.free_stop_light_direction_version=free_stop_version
        self.curriculum_tactic_scope = self.config.get('curriculum_tactic_scope')
        self.chain_observation_supports = ()
        if self.config.get('chain_candidate_observation') is not None:
            from .observed_light_candidates import load_chain_supports
            self.chain_observation_supports = load_chain_supports(backend.root, self.config,
                backend.observer.frames.manifest['catalog']['sha256'])
        if self.curriculum_tactic_scope not in (None, 'spacing_defense_only_v1', 'spacing_movement_only_v1', 'spacing_light_combat_v1', 'small_thrust_core_combat_v1'):
            raise ValueError('unknown curriculum tactic scope')
        self.skill_buff_refresh_gate_version = self.config.get('skill_buff_refresh_gate_version')
        if self.skill_buff_refresh_gate_version not in (None, SKILL_BUFF_REFRESH_GATE_VERSION):
            raise ValueError('unknown Skill buff refresh gate')
        self.guard_pending_independence_version = self.config.get('guard_pending_independence_version')
        if self.guard_pending_independence_version not in (None, GUARD_PENDING_INDEPENDENCE_VERSION):
            raise ValueError('unknown Guard pending independence contract')
        reset_version=self.config.get('sampled_guard_reset_version')
        if reset_version not in (None,SAMPLED_GUARD_RESET_VERSION):
            raise ValueError('unknown sampled Guard reset execution contract')
        if reset_version and self.guard_pending_independence_version!=GUARD_PENDING_INDEPENDENCE_VERSION:
            raise ValueError('sampled Guard reset requires independent Light confirmation')
        from .guard_reset_option import (GuardResetOption, VERSION as OPTION_VERSION,
                                         CADENCE_VERSION, INTENT_VERSION, OUTCOME_VERSION)
        option_version=self.config.get('guard_reset_option_version')
        if option_version not in (None,OPTION_VERSION,CADENCE_VERSION,INTENT_VERSION,OUTCOME_VERSION):
            raise ValueError('unknown Guard reset option')
        if option_version and (not reset_version or self.curriculum_tactic_scope!='small_thrust_core_combat_v1'):
            raise ValueError('Guard reset option requires core scope and measured scheduler')
        self.guard_reset_option=GuardResetOption(self, version=option_version) if option_version else None
        from .combat_preferences import NEAR_BULLET_WHIFF_VERSION
        if self.config.get('near_bullet_whiff_version') not in (None,NEAR_BULLET_WHIFF_VERSION):
            raise ValueError('unknown near Bullet whiff contract')
        public_recovery_scope = self.config.get('public29108_clock_hiatus_scope')
        if public_recovery_scope is not None:
            from . import public29108_clock_scope as recovery_contract
            expected_scope = dict(version=recovery_contract.VERSION, evidence=recovery_contract.EVIDENCE,
                sha256=recovery_contract.EVIDENCE_SHA256, frame_manifest=recovery_contract.FRAME_MANIFEST,
                frame_manifest_sha256=recovery_contract.FRAME_MANIFEST_SHA256)
            bindings = self.config.get('evidence_sha256', {})
            if (public_recovery_scope != expected_scope
                    or bindings.get(recovery_contract.EVIDENCE) != recovery_contract.EVIDENCE_SHA256
                    or bindings.get(recovery_contract.FRAME_MANIFEST) != recovery_contract.FRAME_MANIFEST_SHA256):
                raise ValueError('public 29108 lifecycle scope evidence is not bound to this configuration')
        self.attack_facing_rule=normalize_rule(self.config.get('attack_facing_rule'))
        self.guard_origin_required=bool(self.attack_facing_rule and self.attack_facing_rule['version']==GUARD_ORIGIN_VERSION)
        self.heavy_tap_scope=normalize_heavy_tap_scope(self.config.get('heavy_tap_scope'))
        self.running_heavy_release_settle_s=self.config.get('running_heavy_release_settle_seconds',0.)
        if (not finite(self.running_heavy_release_settle_s)
                or not 0 <= self.running_heavy_release_settle_s <= .3):
            raise ValueError('running Heavy release settling must be finite within0..0.3seconds')
        if self.heavy_tap_scope is not None:
            if self.attack_facing_rule is None or self.attack_facing_rule['version'] not in INTRINSIC_RUN_SCOPE_VERSIONS:
                raise ValueError('HeavyTap scope requires the explicit v4 running/jumping rule')
        if backend.observation_space.shape != (8433,) or backend.light_wait.enabled:
            raise ValueError('full tactics require the preserved categorical prefix and ordinary None')
        self.verified_ids = set(int(v) for v in self.config['verified_animation_ids'])
        self._sprint_move_descriptions = {}
        self.attack_ids = set(int(v) for v in self.config['verified_attack_animation_ids'])
        self.guard_ids = set(self.config.get('guard_animation_ids', ()))
        guard_body_scope = self.config.get('guard_reset_body20111_scope')
        if guard_body_scope is not None and (guard_body_scope != GUARD_BODY20111_SCOPE
                or 10019001 not in self.guard_ids):
            raise ValueError('only the measured body10020111/Guard10019001 reset pair is supported')
        self.guard_body20111_enabled = guard_body_scope is not None
        walk_scope = self.config.get('guard_reset_walk_scope')
        if walk_scope is not None and (walk_scope != GUARD_WALK_RESET_SCOPE
                or not set(walk_scope['guard_animation_ids']) <= self.guard_ids):
            raise ValueError('only the finite measured nonrunning Guard walk reset scope is supported')
        self.guard_walk_reset_enabled = walk_scope is not None
        self.charge_ids = set(self.config.get('charge_animation_ids', ()))
        self.idle_ids = set(self.config.get('free_action_source_ids', ()))
        self.charge_evade_windows = self.config.get('charge_evade_windows', {})
        self.candidates = {int(k): v for k,v in self.config['confirmation_candidates'].items()}
        guard_damage_scope = self.config.get('guard_damage_interruption_scope')
        if guard_damage_scope is not None:
            if (guard_damage_scope != GUARD_DAMAGE_SCOPE
                    or self.config.get('evidence_sha256',{}).get(GUARD_DAMAGE_EVIDENCE) != GUARD_DAMAGE_EVIDENCE_SHA256
                    or 10019200 not in self.verified_ids
                    or 10019200 in self.attack_ids | self.guard_ids | self.charge_ids | self.idle_ids
                    or any(10019200 in ids for candidate in self.candidates.values()
                           for ids in candidate.values() if isinstance(ids,(list,tuple)))):
                raise ValueError('Guard damage interruption requires its exact finite nonattacking evidence')
            damage_desc = backend.frames.describe(10019200)
            if (damage_desc.get('animation_known') is not True
                    or damage_desc.get('labels') != ['Guard','Unidentified']
                    or any(damage_desc.get(key) for key in ('attack_windows','bullet_spawn_windows','other_event_windows'))):
                raise ValueError('Guard damage interruption must retain its reviewed nonemitting frame semantics')
        self.guard_damage_ids = frozenset((10019200,)) if guard_damage_scope is not None else frozenset()
        extension=self.config.get('guard_damage19210_scope')
        if extension is not None:
            if (extension!='observed_guard_damage19210_v1'
                    or self.config.get('evidence_sha256',{}).get(GUARD_DAMAGE19210_EVIDENCE)!=GUARD_DAMAGE19210_SHA
                    or 10019210 not in self.verified_ids
                    or 10019210 in self.attack_ids | self.guard_ids | self.charge_ids | self.idle_ids
                    or any(10019210 in ids for c in self.candidates.values()
                           for ids in c.values() if isinstance(ids,(list,tuple)))):
                raise ValueError('Guard19210 requires finite observed nonattacking evidence')
            desc=backend.frames.describe(10019210)
            if (not desc.get('animation_known') or desc.get('labels')!=['Guard','Unidentified']
                    or any(desc.get(k) for k in ('attack_windows','bullet_spawn_windows','other_event_windows'))):
                raise ValueError('Guard19210 nonemitting frame contract changed')
            self.guard_damage_ids=self.guard_damage_ids | {10019210}
        riposte_scope = self.config.get('riposte_lifecycle_scope')
        if riposte_scope is not None:
            if (riposte_scope != RIPOSTE_SCOPE
                    or self.config.get('evidence_sha256',{}).get(RIPOSTE_EVIDENCE) != RIPOSTE_EVIDENCE_SHA256
                    or not {70010,27031700} <= self.verified_ids
                    or 27031700 not in self.attack_ids
                    or 70010 in self.attack_ids | self.guard_ids | self.charge_ids | self.idle_ids
                    or any(70010 in ids for candidate in self.candidates.values()
                           for ids in candidate.values() if isinstance(ids,(list,tuple)))):
                raise ValueError('Riposte lifecycle requires its exact finite attack/receiver evidence')
            receiver, attack = (backend.frames.describe(i) for i in (70010,27031700))
            if (not receiver.get('animation_known') or not attack.get('animation_known')
                    or any(receiver.get(k) for k in ('attack_windows','bullet_spawn_windows','other_event_windows'))
                    or not attack.get('attack_windows')
                    or any(attack.get(k) for k in ('bullet_spawn_windows','other_event_windows'))):
                raise ValueError('Riposte lifecycle must retain reviewed direct Attack/nonemitting receiver semantics')
        self.riposte_receiver_ids = frozenset((70010,)) if riposte_scope is not None else frozenset()
        self.riposte_attack_ids = frozenset((27031700,)) if riposte_scope is not None else frozenset()
        interruption_ids = self.guard_damage_ids | self.riposte_receiver_ids
        release_scope = self.config.get('pending_direct_heavy_release_scope')
        if release_scope is not None and (release_scope != PENDING_DIRECT_HEAVY_RELEASE_SCOPE
                or self.config.get('candidate_mapping',{}).get('heavy',{}).get('10202030') != 27033250
                or 27033250 not in self.candidates.get(3,{}).get('family',())
                or PENDING_DIRECT_HEAVY_RELEASE_EVIDENCE not in self.config.get('evidence_sha256',{})):
            raise ValueError('direct Heavy release preservation requires the finite observed Jump mapping and evidence')
        self.pending_direct_heavy_release_enabled = release_scope is not None
        from .full_pvp_env import SHARED_HURT_LIFECYCLE_IDS, DEATH
        self.tracker = FullTacticTracker(self.candidates,
            hurt_animation_ids=SHARED_HURT_LIFECYCLE_IDS | {DEATH} | interruption_ids,
            state_flags={'guard':self.guard_ids, 'charge':self.charge_ids,
                         'free_action_source':self.idle_ids}, timeout_s=2.0,
            free_tap_settlement_version=self.config.get('free_tap_settlement_version'))
        from .hurt_interrupt_release import HurtInterruptEdges, VERSION as HURT_RELEASE_VERSION
        self.hurt_interrupt_release_version = self.config.get('hurt_interrupt_release_version')
        if self.hurt_interrupt_release_version not in (None, HURT_RELEASE_VERSION):
            raise ValueError('unknown hurt interrupt release contract')
        self.exhausted_roll_gate_version = self.config.get('exhausted_roll_gate_version')
        self.exhausted_jump_gate_version = self.config.get('exhausted_jump_gate_version')
        if self.exhausted_jump_gate_version not in (None, EXHAUSTED_JUMP_GATE_VERSION):
            raise ValueError('unknown exhausted Jump gate contract')
        if self.exhausted_roll_gate_version not in (None, EXHAUSTED_ROLL_GATE_VERSION):
            raise ValueError('unknown exhausted Roll gate contract')
        # GuardDamage and the audited critical receiver are interruptions too;
        # death itself remains exclusively owned by the paired lifecycle.
        self.hurt_interrupt_edges = HurtInterruptEdges(self.tracker.hurt_ids - {DEATH})
        light_ids = self.config.get('light_confirmation_animation_ids', ())
        if (not isinstance(light_ids, (list, tuple))
                or any(type(identity) is not int or identity < 0 for identity in light_ids)):
            raise ValueError('light_confirmation_animation_ids requires explicit integer IDs')
        self.light_confirmation_ids = frozenset(light_ids)
        light_mapping = self.config.get('candidate_mapping', {}).get('light', {})
        if light_mapping and (light_mapping != {'10202030':27033050}
                or 27033050 not in self.light_confirmation_ids
                or SHORT_JUMP_LIGHT_EVIDENCE not in self.config.get('evidence_sha256', {})):
            raise ValueError('only evidence-bound observed ShortJump Light candidate mapping is supported')
        self.short_jump_light_candidate_enabled = bool(light_mapping)
        if self.light_confirmation_ids:
            from .tactic_confirmation import TacticConfirmation
            legacy = getattr(backend, 'tactic_confirmation', None)
            if not isinstance(legacy, TacticConfirmation):
                raise ValueError('full Light family extension requires the existing animation confirmation tracker')
            if (not self.light_confirmation_ids <= self.verified_ids
                    or self.light_confirmation_ids & (legacy.roll_animation_ids | legacy.hurt_animation_ids)
                    or any(not backend.frames.describe(identity).get('animation_known')
                           for identity in self.light_confirmation_ids)):
                raise ValueError('full Light confirmation IDs must be table-known scoped IDs disjoint from Roll/hurt')
            # This is recognition of an actually observed response family, not
            # a promise that every new posture/input mapping was measured.
            # Only this opt-in manager changes the legacy tracker instance.
            legacy.light_animation_ids = legacy.light_animation_ids | self.light_confirmation_ids
        if interruption_ids:
            from .tactic_confirmation import TacticConfirmation
            legacy = getattr(backend, 'tactic_confirmation', None)
            if (not isinstance(legacy,TacticConfirmation)
                    or interruption_ids & (legacy.light_animation_ids | legacy.roll_animation_ids)):
                raise ValueError('Finite hurt interruption requires disjoint existing Light/Roll tracking')
            # Reliable entry is an interrupted request, never a successful Guard
            # or Light. Keep the shared/native tracker defaults unchanged.
            legacy.hurt_animation_ids = legacy.hurt_animation_ids | interruption_ids
        self.evidence_verified = False
        self.emitted_effect_drain = None
        if self.config.get('emitted_effect_drain') is not None:
            from .emitted_effect_drain import EmittedEffectDrain
            self.emitted_effect_drain = EmittedEffectDrain(self.config['emitted_effect_drain'])
        # Only explicit equality indicators, never numeric animation magnitudes.
        # Admission can learn an additional measured Guard variant without
        # resizing a saved policy. Existing categorical slots stay immutable;
        # new variants still expose guard state, phase and table semantics.
        self.category_ids = tuple(sorted(self.config.get('observation_animation_ids',self.verified_ids)))
        self.guard_category_ids = tuple(sorted(self.config.get('observation_guard_animation_ids',self.guard_ids)))
        if not set(self.category_ids)<=self.verified_ids or not set(self.guard_category_ids)<=self.guard_ids:
            raise ValueError('observation categories must remain admitted identities')
        names = list(BASE_NAMES)
        for key in ('heavy','skill','guard'):
            names += [f'held_{key}', f'held_{key}_age_over_3']
        for name in TACTICS[1:]:
            names += [f'{name}_pending', f'{name}_window_known', f'{name}_allowed', f'{name}_cancel_remaining_over_3']
        names += [f'self_animation_is_{i}' for i in self.category_ids]
        names += [f'self_guard_layer_is_{i}' for i in self.guard_category_ids]
        for name in ('heavy','skill','guard_reset_light'):
            names += [name+'_candidate_valid'] + [name+'_candidate_'+field for field in backend.observer.semantic_names]
        # Preserve every existing full-tactic column; resources are a suffix.
        names += list(FP_FEATURES)
        self.names = tuple(names)
        self._facing_observation_index=None
        if self.attack_facing_rule is not None:
            from .sprint_attack_distribution import sprint_attack_observation_layout
            self._facing_observation_index=sprint_attack_observation_layout(backend.schema)['indices']['facing_valid']
        self._candidate_semantics = {}
        targets = {target for mapping in self.config.get('candidate_mapping',{}).values()
                   for target in mapping.values() if isinstance(target,int)}
        for target in targets:
            desc=backend.frames.describe(target,0.)
            if desc.get('animation_known'):
                self._candidate_semantics[target] = (1., *backend.observer._semantic(desc,phase=0)[1])
        schema = make_full_tactic_schema(backend.schema, names, resource_action=self.resource_tactics)
        self._observation_appender = CompiledFullTacticObservation(schema)
        backend._normalization['schema'] = schema
        backend._normalization['action_dimensions'] = [9,3,self.tactic_count]
        backend.schema = schema
        from .punish_light_exploration import TimingPrior, validate_config
        punish = validate_config(self.config.get('punish_light_exploration'))
        if punish is not None and punish['frame_catalog_sha256'] != backend.frames.manifest['catalog']['sha256']:
            raise ValueError('punish exploration frame catalog mismatch')
        if punish and punish.get('space_fit', {}).get('feature_names', [])[-1:] == ['pressure29']:
            from .pressure29 import make_prior
            self.punish_light_prior = make_prior(schema, punish)
        else:
            self.punish_light_prior = TimingPrior(schema, punish) if punish is not None else None
        from .guard_reset_exploration import (HIT_VERSION, SOURCE_VERSION, MIX_VERSION,
            WHIFF_MIX_VERSION, OUTCOME_MIX_VERSION, RunningHeavyHitPrior, ResetMixPrior)
        self.guard_running_hit_prior = (RunningHeavyHitPrior(schema)
            if (self.config.get('guard_reset_exploration') or {}).get('version') in (HIT_VERSION, SOURCE_VERSION) else None)
        self.guard_mix_prior = (ResetMixPrior(schema)
            if (self.config.get('guard_reset_exploration') or {}).get('version') in
            (MIX_VERSION,WHIFF_MIX_VERSION,OUTCOME_MIX_VERSION) else None)
        self.guard_mix_audit = None
        from .retreat_roll_exploration import RetreatPrior, validate as validate_retreat
        self.retreat_config = validate_retreat(self.config.get('retreat_roll_exploration'))
        self.retreat_prior = RetreatPrior(schema) if self.retreat_config is not None else None
        self.retreat_audit = None
        backend.observation_space = full_tactic_observation_space(backend.observation_space, schema)
        backend.action_space = gym.spaces.MultiDiscrete([9,3,self.tactic_count])
        self.reset()

    def verify_evidence(self):
        if self.evidence_verified:return
        if self.config.get('resource_clock_hiatus_scope'):
            from .resource_clock_scope import EVIDENCE,SHA256
            if (self.config['resource_clock_hiatus_scope']!={'evidence':EVIDENCE,'sha256':SHA256}
                    or self.config['evidence_sha256'].get(EVIDENCE)!=SHA256):
                raise ValueError('resource clock scope requires its exact observed evidence')
        if not self.config.get('evidence_sha256'):
            raise ValueError('live full tactics need recorded mechanical evidence')
        if self.guard_body20111_enabled:
            if any(self.config['evidence_sha256'].get(path) != sha
                   for path,sha in GUARD_BODY20111_EVIDENCE.items()):
                raise ValueError('body20111 Guard reset requires bound 015 execution and 011 source evidence')
        if self.guard_walk_reset_enabled:
            if any(self.config['evidence_sha256'].get(path) != sha
                   for path,sha in GUARD_WALK_RESET_EVIDENCE.items()):
                raise ValueError('Guard walk reset requires bound 004/015/042/058 actual execution evidence')
        if self.config.get('guard_clock_hiatus_scope'):
            from .guard_lifecycle_scope import EVIDENCE, EVIDENCE_SHA256
            scope = self.config['guard_clock_hiatus_scope']
            if (scope.get('evidence') != EVIDENCE or scope.get('sha256') != EVIDENCE_SHA256
                    or self.config['evidence_sha256'].get(EVIDENCE) != EVIDENCE_SHA256):
                raise ValueError('Guard lifecycle scope evidence is not bound to this configuration')
        if self.config.get('heavy_charge_clock_hiatus_scope'):
            from .heavy_charge_clock_scope import EVIDENCE, EVIDENCE_SHA256
            scope = self.config['heavy_charge_clock_hiatus_scope']
            if (scope.get('evidence') != EVIDENCE or scope.get('sha256') != EVIDENCE_SHA256
                    or self.config['evidence_sha256'].get(EVIDENCE) != EVIDENCE_SHA256):
                raise ValueError('Heavy charge lifecycle evidence is not bound to this configuration')
        if self.config.get('full_skill_clock_hiatus_scope'):
            from .full_skill_clock_scope import (EVIDENCE, EVIDENCE_SHA256,
                FRAME_MANIFEST, FRAME_MANIFEST_SHA256)
            scope = self.config['full_skill_clock_hiatus_scope']
            if (scope.get('evidence') != EVIDENCE or scope.get('sha256') != EVIDENCE_SHA256
                    or scope.get('frame_manifest') != FRAME_MANIFEST
                    or scope.get('frame_manifest_sha256') != FRAME_MANIFEST_SHA256
                    or self.config['evidence_sha256'].get(EVIDENCE) != EVIDENCE_SHA256
                    or self.config['evidence_sha256'].get(FRAME_MANIFEST) != FRAME_MANIFEST_SHA256):
                raise ValueError('full Skill lifecycle scope evidence is not bound to this configuration')
        for relative, expected in self.config['evidence_sha256'].items():
            if hashlib.sha256((self.backend.root/relative).read_bytes()).hexdigest()!=expected:
                raise ValueError('full tactic evidence changed: '+relative)
        self.evidence_verified = True

    def reset(self):
        self.flask_pending = None
        if getattr(self,'guard_reset_option',None) is not None:
            self.guard_reset_option.active=None
            self.guard_reset_option.roll_cleanup=None
            self.guard_reset_option.considered_source=None
        self.tracker.reset('new_control_boundary')
        self.hurt_interrupt_edges.reset()
        if self.emitted_effect_drain is not None:
            self.emitted_effect_drain.clear()
        self.last_at = self.w_since = None
        self.running_heavy_release_until = None
        self.previous_sprint_held = None
        self.facing_identities=None
        self.held_since = {}
        self.row = None
        self.control_available = False
        self.gates = self.sprint_proof = None
        self.features = {}
        self.attack_confirmations = []
        self.release_confirmations = {}
        self.heavy_scope_boundary_verified = False
        self.heavy_scope_proof = None
        self.guard_reset_origin = None
        self.guard_reset_origin_reason = 'new_control_boundary'

    def public_configuration(self):
        return dict(version=VERSION, configuration=self.config, action_dimensions=[9,3,self.tactic_count],
                    schema_sha256=self.backend.schema['sha256'], guard_combo_forced=bool(self.guard_reset_option),
                    held_release_never_blocked_by_new_action_gate=self.heavy_tap_scope is None,
                    running_attack_minimum_w_seconds=.1 if self.attack_facing_rule is None else None,
                    attack_facing_rule=self.attack_facing_rule, heavy_tap_scope=self.heavy_tap_scope,
                    hurt_interrupt_release_version=self.hurt_interrupt_release_version,
                    guard_pending_independence_version=self.guard_pending_independence_version,
                    skill_buff_refresh_gate_version=self.skill_buff_refresh_gate_version,
                    guard_reset_only_scope=self.curriculum_tactic_scope=='small_thrust_core_combat_v1',
                    heavy_release_policy_disabled=self.heavy_tap_scope is not None,
                    physical_keyup_and_stop_release_retained=True)

    def prepare_hurt_interrupt(self, row, *, control_available):
        """Release interrupted tactics before building this decision's input.

        Raw sampler/HP rows remain untouched. The returned shallow policy row
        carries the actually observed post-cleanup input snapshot, with both
        its later timestamp and original snapshot explicitly journalled.
        """
        if self.hurt_interrupt_release_version is None:
            return row
        proof = self.hurt_interrupt_edges.observe(row, control_available=control_available)
        if proof is None:
            return row
        now = row['read_ended']
        runtime = self.backend.local.runtime
        released = runtime.interrupt_tactics(
            f'{self.backend.episode_id}:hurt:{row["sequence"]}', observed_at=now)
        if released['applied']:
            if self.guard_reset_option is not None:
                self.guard_reset_option.abort('observed_hurt_interrupt',release=False)
            own = row['slots'][0]
            telemetry = dict(held_keys_observed=True, held_keys=released['input_after']['held'],
                             pending_observed=True, pending=released['input_after']['pending'])
            events = self.tracker.observe(own, now, telemetry, control_available=True,
                                          frames=self.backend.frames)
            if self.tracker.pending_tactic is not None:
                cleared = self.tracker.clear('observed_hurt_interrupt')
                if cleared: events.append(cleared)
            for event in events:
                self.backend.emit('full_tactic_confirmation', record=event)
            legacy = self.backend.tactic_confirmation
            events = legacy.observe(own, now, control_available=True)
            if legacy.pending_tactic is not None:
                cleared = legacy.clear('observed_hurt_interrupt')
                if cleared: events.append(cleared)
            self.backend._record_tactic_confirmation_events(events)
            for key, record in tuple(self.release_confirmations.items()):
                self.backend.emit('full_tactic_confirmation', record={**record,
                    'event':'full_tactic_cleared', 'observed_at':now, 'status':'cleared',
                    'reason':'observed_hurt_interrupt', 'does_not_claim_attack_animation':True})
                self.release_confirmations.pop(key)
            self.backend.roll_primitive.clear('observed_hurt_interrupt')
            self.backend._roll_input_commitment = None
            self.guard_reset_origin = None
            self.guard_reset_origin_reason = 'observed_hurt_interrupt'
        self.backend.emit('hurt_interrupt_cleanup', proof=proof, execution=released,
                          raw_input=deepcopy(row['input']), HP_row_unchanged=True)
        return {**row, 'input':released['input_after'],
                'hurt_interrupt_cleanup':dict(proof=proof, execution=released)}

    def observed_light_candidate(self, own, *, now, control):
        """The exact measured ShortJump/held/phase cell in the existing Light slot."""
        if not self.short_jump_light_candidate_enabled:
            return None
        clock = _clock(own, now)
        if (clock is None or clock['animation_id'] != 10202030
                or own.get('animation_speed') != 1. or now-clock['sample_ended'] > .075
                or abs(clock['elapsed_s']-SHORT_JUMP_LIGHT_PHASE_S) > SHORT_JUMP_LIGHT_PHASE_TOLERANCE_S
                or not finite(own.get('hp')) or own['hp'] <= 0
                or not control.held_keys_observed or not control.pending_observed
                or not control.control_available or control.maintenance_active or control.pending
                or control.held_keys != frozenset(('w','space'))):
            return None
        from .observation_runtime import CandidateBinding
        from .observed_light_candidates import ObservedLightResolution
        return ObservedLightResolution(
            CandidateBinding(27033050, True, (10202030,), evidence=SHORT_JUMP_LIGHT_EVIDENCE),
            dict(version='full_short_jump_light_observed_context_v1',mapping_valid=True,
                 source_animation_id=10202030,target_animation_id=27033050,
                 source_phase_s=clock['elapsed_s'],held_keys_required_exact=['space','w'],
                 observed_phase_s=[SHORT_JUMP_LIGHT_PHASE_S,SHORT_JUMP_LIGHT_PHASE_S],
                 phase_tolerance_s=SHORT_JUMP_LIGHT_PHASE_TOLERANCE_S,
                 evidence=SHORT_JUMP_LIGHT_EVIDENCE,
                 reason='observed_exact_context_identity',changes_action_mask=False,
                 predicts_hit_or_damage=False,future_direction_or_sprint_changes_covered=False))

    def _effective_slot(self, own):
        """Select the audited upper guard layer for cancellation, preserve raw input."""
        if (self.hurt_interrupt_release_version is not None
                and own.get('animation_internal_id') in self.hurt_interrupt_edges.hurt_ids):
            # A new hurt owns its own per-action cancellation windows. Public
            # or companion Guard remnants cannot restore the interrupted Guard.
            return own, False
        companion = own.get('animation_clock_companion')
        if (own.get('animation_clock_observed') is True and isinstance(companion,dict)
                and companion.get('animation_id') in self.guard_ids):
            effective = dict(own)
            effective.update(animation_internal_id=companion['animation_id'],
                             animation_elapsed_seconds=companion.get('elapsed_seconds'),
                             animation_duration_seconds=companion.get('duration_seconds'))
            return effective, True
        return own, bool(own.get('animation_clock_observed') is True and own.get('animation_internal_id') in self.guard_ids)

    def observe(self, row, *, control_available):
        if self.resource_tactics:
            self._observe_flask(row, control_available)
        self.verify_evidence()
        if self.emitted_effect_drain is not None and not self.emitted_effect_drain.has_observed(row):
            self.emitted_effect_drain.observe(row)
        now = row['read_ended']; state = row['input']; held = set(state.get('held', ()))
        if self.heavy_tap_scope is not None and control_available and not self.heavy_scope_boundary_verified:
            if ('heavy' in held or 'heavy' in state.get('pending', {})
                    or self.tracker.pending_tactic in (3,4,5,14)):
                raise RuntimeError('HeavyTap scope requires released Heavy and empty queue at the new control boundary')
            self.heavy_scope_boundary_verified = True
        continuous = self.last_at is not None and 0 < now-self.last_at <= .075 and not row.get('external_gap')
        if self.running_heavy_release_settle_s:
            if not control_available or row.get('external_gap') or (
                    self.last_at is not None and (now < self.last_at or now-self.last_at > .075)):
                self.running_heavy_release_until=None
                self.previous_sprint_held=None
            if continuous and control_available and self.previous_sprint_held is True and 'space' not in held:
                #305 ep12:a389: a just-released/repressed Space left a stale
                #RUN body. Heavy then started standing charge27032500/005.
                #Keep the observed keyup history across re-press; only this
                #running Heavy source is withheld, never rewrite the action.
                self.running_heavy_release_until=now+self.running_heavy_release_settle_s
            self.previous_sprint_held=('space' in held) if control_available else None
        if not continuous or not control_available:
            self.w_since = None; self.held_since.clear()
        if control_available and held.intersection('wasd')=={'w'}:
            if self.w_since is None:self.w_since=now
        else:self.w_since=None
        for key in ('heavy','skill','guard'):
            if key in held and control_available:self.held_since.setdefault(key,now)
            else:self.held_since.pop(key,None)
        own, guard_active = self._effective_slot(row['slots'][0])
        if self.guard_origin_required:
            self._observe_guard_reset_origin(row,own,guard_active,continuous,control_available)
        telemetry = dict(held_keys_observed=True, held_keys=held, pending_observed=True, pending=state.get('pending',{}))
        self.gates=evaluate_gates(self.backend.frames,own,now,telemetry,
            request_lead_s=getattr(self.backend,'action_window_lead_s',.05))
        for tactic,key in RELEASES.items():
            if key in held or key in state.get('pending', {}):
                self.gates['actions'][TACTICS[tactic]].update(allowed=True,status='applicable',
                    reason='held_or_scheduled_key_release_always_permitted')
        identifier=own.get('animation_internal_id')
        if identifier in self.idle_ids and _clock(own,now) is not None:
            # Explicit measured free-state admission; idle TAE tracks omit these inputs.
            for tactic in (3,4,6,7,9,10,12,13):
                name=TACTICS[tactic]
                if not self.gates['actions'][name].get('pending'):
                    self.gates['actions'][name].update(allowed=True,status='measured',reason='verified_free_state_input')
        window=self.charge_evade_windows.get(str(identifier))
        phase=own.get('animation_elapsed_seconds')
        if window is not None:
            permitted=bool('heavy' in held and _clock(own,now) is not None and window[0]<=phase<window[1])
            self.gates['actions']['charge_evade'].update(allowed=permitted,status='measured',
                reason='charge_specific_space_branch_not_ordinary_dodge',measured_phase_window_s=window)
        else:self.gates['actions']['charge_evade'].update(allowed=False,reason='no_verified_charge_space_source')
        # Family clocks remain exact observed identities, including the audited guard layer.
        for event in self.tracker.observe(own,now,telemetry,control_available=bool(control_available),frames=self.backend.frames):
            self.backend.emit('full_tactic_confirmation',record=event)
            if event['event']=='attack_animation_confirmed':self.attack_confirmations.append(deepcopy(event))
        for key,record in tuple(self.release_confirmations.items()):
            guard_supersession = record.get('guard_pending_independence_version') is not None
            if guard_supersession and control_available and now <= record['submitted_at']:
                continue
            if not control_available or (key not in held and key not in state.get('pending', {})):
                self.backend.emit('full_tactic_confirmation', record={**record,
                    'event':'physical_release_confirmed' if control_available else 'full_tactic_cleared',
                    'observed_at':now, 'status':'confirmed_by_release' if control_available else 'cleared',
                    'reason':'observed_key_and_pending_released' if control_available else 'control_unavailable',
                    'does_not_claim_attack_animation':True,
                    **(dict(physical_guard_release_observed=bool(control_available),
                            does_not_claim_guard_animation=True) if guard_supersession else {})})
                self.release_confirmations.pop(key)
        duration=0. if self.w_since is None else now-self.w_since
        raw_own=row['slots'][0]
        measured_guard_pair=bool(self.guard_body20111_enabled
            and (raw_own.get('animation_internal_id'),identifier)==(10020111,10019001)
            and {'guard','space'}.issubset(held) and _clock(raw_own,now) is not None)
        self.guard_reset_ready=bool(guard_active and _clock(own,now) is not None
            and (raw_own.get('animation_internal_id') in (10020110,10019000,10000100)
                 or measured_guard_pair)
            and self.gates['actions']['light']['allowed'])
        if self.guard_walk_reset_enabled:
            # The measured walking BODY remains separate from the upper Guard
            # clock that actually owns RightAttack permission. Body20112 is
            # admitted by the A+Guard+Space 058 proof; actual RUN remains out.
            # Space is optional: existing standing Guard resets remain valid.
            self.guard_reset_ready=bool(control_available and state.get('enabled') is True
                and not row.get('external_gap') and guard_active and 'guard' in held
                and raw_own.get('animation_internal_id') in (
                    *GUARD_WALK_RESET_SCOPE['body_animation_ids'],
                    *GUARD_WALK_RESET_SCOPE['direct_guard_body_ids'])
                and identifier in GUARD_WALK_RESET_SCOPE['guard_animation_ids']
                and _clock(raw_own,now) is not None and _clock(own,now) is not None
                and raw_own.get('animation_speed')==1. and own.get('animation_speed')==1.
                and self.gates['actions']['light']['allowed'])
        if self.guard_origin_required:
            self.guard_reset_ready=bool(self.guard_reset_ready and self.guard_reset_origin is not None
                and self.guard_reset_origin.get('entered_guard'))
        if guard_active and self.sampled_guard_reset_source(row=row) is not None:
            self.guard_reset_ready=bool(self.gates['actions']['light']['allowed'])
        raw_id=raw_own.get('animation_internal_id')
        if raw_id not in self._sprint_move_descriptions:
            self._sprint_move_descriptions[raw_id]=self.backend.frames.describe(raw_id if raw_id is not None else -1)
        raw_phase=raw_own.get('animation_elapsed_seconds')
        # ObservationRuntime marks phase unknown at/after actual duration.
        if not (finite(raw_phase) and finite(raw_own.get('animation_duration_seconds'))
                and 0<=raw_phase<raw_own['animation_duration_seconds']):raw_phase=None
        move_context=move_cancel_observation(self._sprint_move_descriptions[raw_id],raw_phase)
        self.sprint_proof=capture_full_tactic_sprint_attack_gate(row,now=now,held_keys=held,w_held_duration_s=duration,
            guard_reset_attack_ready=self.guard_reset_ready,move_cancel_context=move_context,
            facing_rule=self.attack_facing_rule,expected_identities=self.facing_identities,
            guard_context_active=guard_active)
        if self.guard_origin_required:
            self.sprint_proof['guard_reset_origin_proof']=dict(origin=deepcopy(self.guard_reset_origin),
                reason=self.guard_reset_origin_reason,guard_ready=self.guard_reset_ready)
        if self.attack_facing_rule is not None and self.sprint_proof['facing']['valid'] and self.facing_identities is None:
            self.facing_identities=tuple(self.sprint_proof['facing']['actor_identities'])
        self.sprint_proof['sample_id']=f'{self.backend.episode_id}:{row["sequence"]}'
        if self.guard_walk_reset_enabled:
            self.sprint_proof['guard_reset_admission']=dict(version=GUARD_WALK_RESET_SCOPE['version'],
                ready=self.guard_reset_ready,body_animation_id=raw_id,guard_animation_id=identifier,
                guard_key_actually_held='guard' in held,space_actually_held='space' in held,
                right_attack_allowed=bool(self.gates['actions']['light']['allowed']))
        self.row=row;self.effective_slot=own;self.guard_active=guard_active
        self.control_available=bool(control_available);self.last_at=now
        if self.guard_reset_option is not None:
            self.guard_reset_option.observe(row,control_available)
        if self.heavy_tap_scope is not None:
            self.heavy_scope_proof=heavy_tap_source_proof(row,control_available=self.control_available,
                sprint_proof=self.sprint_proof,jump_mapping=self.config.get('candidate_mapping',{}).get('heavy',{}),
                scope=self.heavy_tap_scope)
            if self.running_heavy_release_settle_s:
                self.heavy_scope_proof['recent_sprint_release_guard']=dict(
                    duration_s=self.running_heavy_release_settle_s,
                    until=self.running_heavy_release_until,
                    active=self.running_heavy_release_until is not None and now < self.running_heavy_release_until)
                if (self.heavy_scope_proof['kind']=='running'
                        and self.running_heavy_release_until is not None and now < self.running_heavy_release_until):
                    self.heavy_scope_proof.update(heavy_tap_allowed=False,
                        reason='recent_observed_Space_release_can_leave_residual_RUN')

    def sampled_guard_reset_source(self, sample=None, *, row=None):
        """Finite Light1 source for an independently selected Light request.

        This does not choose Light or move/hold keys. Ordinary direction
        choices keep their ordinary attack semantics.
        """
        if self.config.get('sampled_guard_reset_version') != SAMPLED_GUARD_RESET_VERSION:return None
        row=self.row if row is None else row
        if sample is not None and (sample.sampled_action[2]!=2 or sample.sampled_action[0]!=1
                                   or sample.sampled_action[1] not in (0,1)):return None
        option=getattr(self,'guard_reset_option',None)
        if option is not None:
            return option.light_source(row)
        origin=self.guard_reset_origin
        if origin is None or origin['source_clock']['animation_id']!=27032000:return None
        state=row['input'];raw=row['slots'][0];now=row['read_ended'];current=_clock(raw,now)
        held=set(state.get('held',()))
        if (not state.get('enabled') or row.get('external_gap') or current is None
                or raw.get('animation_speed')!=1. or now-current['sample_ended']>.025
                or raw.get('local_id')!=origin['actor_id']
                or held & {'w','a','s','d'} != {'w'} or not {'space','guard'}<=held
                or state.get('held_tactics',{}).get('guard')!=origin['action_id']
                or state.get('pending',{})):return None
        original=origin['source_clock'];start=original['sample_ended']-original['elapsed_s']
        age=now-start
        if not 22/30-.06 <= age <= 22/30+.12:return None
        companion=raw.get('animation_clock_companion') or {}
        same_source=(current['animation_id']==27032000
            and abs(current['sample_ended']-current['elapsed_s']-start)<=.025)
        actual_guard=(current['animation_id'] in (10020110,10020210) and companion.get('animation_id') in (10019000,10019001)
            and isinstance(companion.get('elapsed_seconds'),(int,float))
            and 0<=companion['elapsed_seconds']<=.12)
        if not (same_source or actual_guard):return None
        return dict(version=SAMPLED_GUARD_RESET_VERSION,actor_id=origin['actor_id'],
            guard_request_id=origin['action_id'],sequence=row['sequence'],sampled_at=now,
            source_animation_id=27032000,source_started_at=start)

    def _candidate(self,name):
        now=self.row['read_ended']; own=self.effective_slot; identifier=own.get('animation_internal_id')
        context='guard' if self.guard_active or (name=='guard_reset_light' and self.sampled_guard_reset_source() is not None) else str(identifier)
        mapping=self.config.get('candidate_mapping',{}).get(name,{})
        target=mapping.get(context)
        if target in self._candidate_semantics:
            return self._candidate_semantics[target]
        return [0.]*(1+len(self.backend.observer.semantic_names))

    def _observe_guard_reset_origin(self,row,effective,guard_active,continuous,control_available):
        """Retain only the continuous requested Attack -> observed Guard chain.

        A RUN body, even underneath an upper Guard, ends the exception. A later
        Guard tap/release/hold cannot turn that RUN into a reset certificate.
        """
        origin=self.guard_reset_origin
        if origin is None:return
        now=row['read_ended'];raw=row['slots'][0];clock=_clock(raw,now)
        effective_clock=_clock(effective,now)
        from .sprint_attack_gate import REVIEWED_RUNNING_ANIMATION_IDS
        reason=None
        if not continuous or not control_available or row.get('external_gap'):
            reason='Guard_origin_control_or_observation_discontinuity'
        elif clock is None or effective_clock is None or raw.get('animation_speed')!=1. or now-clock['sample_ended']>.075:
            reason='Guard_origin_clock_unreliable'
        elif raw.get('local_id')!=origin['actor_id']:
            reason='Guard_origin_actor_changed'
        elif (guard_active and self.sampled_guard_reset_source(row=row) is not None):
            origin['entered_guard']=True
            self.guard_reset_origin_reason='verified_Light1_to_RUN_Guard_reset'
        elif clock['animation_id'] in REVIEWED_RUNNING_ANIMATION_IDS:
            reason='actual_RUN_body_ends_Guard_reset_exception'
        elif guard_active:
            origin['entered_guard']=True
            self.guard_reset_origin_reason='continuous_Attack_to_observed_Guard'
        elif (origin['entered_guard'] or clock['animation_id']!=origin['source_clock']['animation_id']
              or clock['elapsed_s']<origin['source_clock']['elapsed_s']
              or abs(clock['duration_s']-origin['source_clock']['duration_s'])>1e-6):
            reason='Guard_origin_left_requested_attack_or_Guard_chain'
        if reason is not None:
            self.guard_reset_origin=None;self.guard_reset_origin_reason=reason

    def _submit_guard_reset_origin(self,sample):
        if not self.guard_origin_required or sample.sampled_action[2] not in (9,10):return
        raw=self.row['slots'][0];clock=_clock(raw,self.row['read_ended'])
        if self.guard_active and self.guard_reset_origin is not None:
            return  # Same already certified Guard lifecycle, not a new origin.
        tactic=sample.sampled_action[2]
        if (clock is not None and clock['animation_id'] in self.attack_ids
                and self.gates['actions'][TACTICS[tactic]]['allowed']
                and raw.get('local_id') is not None):
            self.guard_reset_origin=dict(action_id=sample.action_id,actor_id=raw['local_id'],
                source_at=self.row['read_ended'],source_clock=deepcopy(clock),entered_guard=False)
            self.guard_reset_origin_reason='requested_Guard_at_verified_attack_Block_window'
        else:
            self.guard_reset_origin=None
            self.guard_reset_origin_reason='Guard_request_not_from_verified_attack_Block_window'

    def append(self,vector,row):
        if self.attack_facing_rule is not None and not self.sprint_proof['facing']['valid']:
            # The existing validity feature now also rejects stale/changed actor
            # geometry for this explicit rule. Save it in the actual rollout so
            # PPO/CPU inference reconstruct the same fail-closed condition.
            vector=np.array(vector,copy=True)
            vector[self._facing_observation_index]=0.
        if self.row is None or row['sequence']!=self.row['sequence']:
            raise RuntimeError('full tactic feature source mismatch')
        own=self.effective_slot; held=set(row['input'].get('held',())); now=row['read_ended']
        pending=self.tracker.pending_tactic; identifier=own.get('animation_internal_id')
        values=dict.fromkeys(self.names,0.)
        values.update(self_w_held_100ms=float(self.sprint_proof['w_held_100ms']),
            self_control_observed=1.,self_control_available=float(self.control_available),
            self_guard_layer_valid=float(_clock(own,now) is not None),self_guard_active=float(self.guard_active),
            self_guard_reset_attack_ready=float(self.guard_reset_ready),
            self_guard_phase_over_3=scaled(own.get('animation_elapsed_seconds'),3) if self.guard_active else 0.,
            self_charge_active=float(identifier in self.charge_ids),
            self_charge_phase_over_3=scaled(own.get('animation_elapsed_seconds'),3) if identifier in self.charge_ids else 0.,
            self_buff_observed=float(own.get('fire_spear_buff_observed') is True),
            self_buff_active=float(own.get('fire_spear_buff_observed') is True and (own.get('fire_spear_buff_remaining') or 0)>0),
            self_buff_remaining_over_60=scaled(own.get('fire_spear_buff_remaining'),60) if own.get('fire_spear_buff_observed') is True else 0.)
        for key in ('heavy','skill','guard'):
            values['held_'+key]=float(key in held)
            values['held_'+key+'_age_over_3']=scaled(now-self.held_since[key],3) if key in self.held_since else 0.
        for tactic,name in enumerate(TACTICS[1:],1):
            gate=self.gates['actions'][name]
            values[name+'_pending']=float(pending==tactic)
            values[name+'_window_known']=float(gate.get('status') not in ('unknown','source_unreliable'))
            values[name+'_allowed']=float(gate['allowed'])
            values[name+'_cancel_remaining_over_3']=scaled(gate.get('remaining_s'),3)
        for i in self.category_ids:values[f'self_animation_is_{i}']=float(identifier==i and _clock(own,now) is not None)
        for i in self.guard_category_ids:values[f'self_guard_layer_is_{i}']=float(identifier==i and self.guard_active)
        for name in ('heavy','skill','guard_reset_light'):
            for key,value in zip([name+'_candidate_valid']+[name+'_candidate_'+field for field in self.backend.observer.semantic_names],self._candidate(name)):
                values[key]=value
        values.update(fp_observation_features(row))
        self.features=values
        result = self._observation_appender.append(vector,values)
        if self.guard_mix_prior is not None:
            alpha = self.guard_mix_prior._mix_context(result[None, :], self.config['guard_reset_exploration'])[0]
            self.guard_mix_audit = dict(version=self.config['guard_reset_exploration']['version'],
                sequence=row['sequence'], mixture_fraction=float(alpha), source_animation_id=identifier,
                source_phase_s=own.get('animation_elapsed_seconds'),
                interpretation='authorized exploration fraction; total Guard probability also includes policy choice')
        if self.retreat_prior is not None:
            eligible, predicted = self.retreat_prior.estimate(result[None,:], self.retreat_config)
            self.retreat_audit = dict(version=self.retreat_config['version'],sequence=row['sequence'],
                directions=[3,6,7],geometry_eligible=eligible[0].tolist(),
                predicted_distance_m=predicted[0].tolist(),mixture_fraction=self.retreat_config['mixture_fraction'],
                threshold_m=self.retreat_config['threshold_m'],existing_roll_mask_still_required=True,
                safety_or_success_guaranteed=False)
        return result

    def mask(self,legacy):
        result=np.zeros(12+self.tactic_count,dtype=bool);result[:16]=legacy
        if not self.control_available:
            result[:]=False;result[[0,9,12]]=True;return result
        held=set(self.row['input'].get('held',())); pending=self.tracker.pending_tactic
        physical_pending=self.row['input'].get('pending', {})
        independent_guard = self.guard_pending_independence_proof()['allowed']
        for tactic in range(3,15):
            result[12+tactic]=bool(self.gates['actions'][TACTICS[tactic]]['allowed'])
        # A release can retire a matching request before an animation confirms.
        if pending is not None:
            result[13:]=False
            if independent_guard:
                # Only preserve upstream permission. Current self cancellation,
                # enemy threat/iframe timing and legacy confirmation already
                # intersected these bits; an unknown Guard opens none of them.
                result[13:15]=legacy[13:15]
            for tactic,key in RELEASES.items():result[12+tactic]=key in held or key in physical_pending
            transaction=self.tracker.snapshot()['transaction']
            if pending in (3,4):
                result[26]=bool(transaction['physical_request_confirmed']
                    and self.gates['actions']['charge_evade']['allowed'])
        for tactic,key in HOLDS.items():
            if key in held:result[12+tactic]=False
        legacy_pending=getattr(self.backend.tactic_confirmation,'pending_tactic',None)
        if legacy_pending is not None:
            if independent_guard:result[13:15]=False
            for tactic in range(3,15):
                if tactic not in RELEASES:result[12+tactic]=False
        if self.guard_active:
            # The upper-layer guard animation provides its own RightAttack permission.
            state=self.row['input']; free=(not state.get('pending',{}).get('light')
                and (pending is None or independent_guard) and legacy_pending is None)
            result[14]=bool(free and self.gates['actions']['light']['allowed']
                and not (self.backend._light_exhaustion_proof or {}).get('blocked'))
            if independent_guard:
                result[14] &= bool(legacy[14])
        if self.sprint_proof['attackblocked']:
            result[[14,15,16]]=False
        if (self.backend._light_exhaustion_proof or {}).get('blocked'):
            result[[14,15,16]]=False
        if self.roll_resource_gate()['blocked']:
            result[13]=False
        if getattr(self,'exhausted_jump_gate_version',None)==EXHAUSTED_JUMP_GATE_VERSION:
            proof=self.roll_resource_gate()
            # Zero itself has produced a confirmed jump. Never suppress release.
            if proof['reliable'] and proof['stamina_raw']<0:
                result[24]=False
        if self.heavy_tap_scope is not None:
            # Final intersection follows existing pending/release overrides.
            # Physical Tap keyup and emergency release are not policy slots.
            result[[16,17]]=False
            result[15] &= bool(self.heavy_scope_proof['heavy_tap_allowed'])
        if self.skill_buff_refresh_gate()['blocked']:
            # Only new Tap/Hold requests; a held or queued Skill can still release.
            result[[18,19]]=False
        if self.curriculum_tactic_scope == 'small_thrust_core_combat_v1':
            # User285: Light/Roll, run/jump HeavyTap, Jump, buff SkillTap,
            # and GuardHold only as an attack-cancel entry to a Light reset.
            # No neutral blocking, crouch, charged Heavy or charged Skill.
            # Releases remain independent; no automatic Light is fabricated.
            result[[16,17,19,21,25,26]]=False
            result[15] &= bool(self.heavy_tap_scope is not None
                               and self.heavy_scope_proof['heavy_tap_allowed'])
            if self.guard_reset_option is not None and self.guard_reset_option.deferred_intent:
                # v3 slot10 selects a finite reset intent. It never dispatches
                # Guard until the independently checked real Block gate opens.
                result[22] = self.guard_reset_only_source()['allowed']
            else:
                result[22] &= self.guard_reset_only_source()['allowed']
            if 'guard' in held:
                # A held Guard is for Light reset or an explicit defensive
                # abort, not for beginning unrelated attacks or another jump.
                result[[15,18,19,21,22,24,25,26]]=False
        if self.curriculum_tactic_scope in ('spacing_defense_only_v1', 'spacing_movement_only_v1', 'spacing_light_combat_v1'):
            # A temporary curriculum mask, not a policy-selected retreat macro.
            # Preserve upstream Roll timing and every movement restriction.
            # Existing held/queued keys must still be releasable on resume.
            if self.curriculum_tactic_scope == 'spacing_movement_only_v1':
                # Temporary locomotion-only curriculum, at every distance.
                # A later Roll-enabled evaluation must test learned restraint.
                result[13] = False
            for tactic in range(2,15):
                if tactic == 2 and self.curriculum_tactic_scope == 'spacing_light_combat_v1':
                    continue  # Keep upstream Light cancellation/execution eligibility.
                if tactic in RELEASES:
                    result[12+tactic] &= (RELEASES[tactic] in held
                                          or RELEASES[tactic] in physical_pending)
                else:
                    result[12+tactic] = False
        if self.resource_tactics:
            fp = self.fp_resource_gate()
            if not fp['skill_allowed']:result[[18,19]]=False
            if self.effective_slot.get('animation_internal_id') in self.config.get('blue_flask_animation_ids',()):
                for tactic,name in enumerate(TACTICS):
                    if tactic==0 or tactic in RELEASES:continue
                    gate=self.gates['actions'][name]
                    result[12+tactic] &= bool(gate['allowed'] and gate['status'] not in ('unknown','source_unreliable'))
            result[27] = bool(fp['flask_allowed'] and pending is None and legacy_pending is None
                and not physical_pending and not held.intersection(('light','heavy','skill','guard','jump','crouch','e','item4'))
                and self.flask_pending is None
                and not (self.guard_reset_option is not None and self.guard_reset_option.active))
            if self.flask_pending is not None:
                # Only until the independently requested item animation is seen.
                # Its observed cancel windows govern later actions normally.
                result[13:]=False
                for tactic,key in RELEASES.items():result[12+tactic]=key in held or key in physical_pending
        return result

    def fp_resource_gate(self):
        from .fp_resource import resource_gate
        return resource_gate(self.row)

    def _observe_flask(self, row, control_available):
        pending = self.flask_pending
        if pending is None:return
        own=row['slots'][0]; now=row['read_ended']
        clock=_clock(own,now)
        identifier=clock['animation_id'] if clock is not None else None
        expected=self.config.get('blue_flask_animation_ids',())
        hurt=identifier in self.hurt_interrupt_edges.hurt_ids
        if hurt or not control_available or row.get('external_gap'):
            status='interrupted' if hurt else 'external_interruption'
        elif identifier in expected:
            status='animation_confirmed'
        elif identifier == 50050:
            self.backend.emit('blue_flask_confirmation',**pending,status='game_invalid_use',
                observed_at=now,animation_id=identifier,fp=own.get('fp'),reward_for_refill=0)
            raise RuntimeError('blue_flask_game_invalid_use_check_item_slot_and_charges')
        elif identifier in (10026020, 10026030, 10026250):
            # An admitted neutral request can be overtaken by the simultaneously
            # selected direction change/stop. The observed stop/turn animation
            # interrupts this request; it is not a successful drink and must not
            # kill the entire PPO batch or automatically retry the item input.
            status='interrupted_by_observed_locomotion_transition'
            cancel=getattr(self.backend.local.runtime,'cancel_blue_flask',None)
            if cancel is not None:cancel(pending['action_id'],reason=status)
        elif now-pending['submitted_at'] > .75:
            self.backend.emit('blue_flask_confirmation',**pending,status='animation_missing',observed_at=now)
            raise RuntimeError('blue_flask_animation_confirmation_timeout')
        else:return
        self.backend.emit('blue_flask_confirmation',**pending,status=status,observed_at=now,
            animation_id=identifier,fp=own.get('fp'),reward_for_refill=0)
        self.flask_pending=None

    def guard_reset_only_source(self):
        """Current observed attack + its own Block cancel permission only."""
        option=getattr(self,'guard_reset_option',None)
        if option is not None:return option.entry()
        active=self.curriculum_tactic_scope=='small_thrust_core_combat_v1'
        proof=dict(active=active,allowed=False,reason='scope_disabled')
        if not active:return proof
        row=self.row or {};now=row.get('read_ended');slots=row.get('slots') or []
        own=slots[0] if slots else {};clock=_clock(own,now) if finite(now) else None
        if (not self.control_available or row.get('external_gap') or clock is None
                or not 0<=now-clock['sample_ended']<=.075):
            return dict(proof,reason='source_unreliable')
        proof.update(source_animation_id=clock['animation_id'],source_phase_s=clock['elapsed_s'])
        if self.guard_active or clock['animation_id'] not in self.attack_ids:
            return dict(proof,reason='not_current_attack_cancel')
        # In this curriculum Guard is only an entry to a Light reset. Reuse
        # the observed resource gate; do not open a new Guard when that next
        # Light is already impossible. Existing holds/releases stay independent.
        resource=getattr(self.backend,'_light_exhaustion_proof',None) or {}
        proof['light_resource_gate']=deepcopy(resource)
        if resource.get('blocked'):
            return dict(proof,reason='reset_Light_resource_unavailable')
        allowed=bool(self.gates['actions']['guard_hold']['allowed'])
        return dict(proof,allowed=allowed,reason='attack_Block_window' if allowed else 'Block_window_closed')

    def skill_buff_refresh_gate(self):
        version=self.skill_buff_refresh_gate_version
        row=self.row or {}; own=(row.get('slots') or [{}])[0]
        now=row.get('read_ended'); stamp=own.get('sample_ended',own.get('read_ended'))
        remaining=own.get('fire_spear_buff_remaining')
        observed=bool(own.get('valid') is True and own.get('fire_spear_buff_observed') is True
            and not row.get('external_gap') and finite(now) and finite(stamp)
            and 0<=now-stamp<=.075 and finite(remaining) and remaining>=0)
        allowed=bool(observed and remaining<5.)
        return dict(version=version, enabled=version is not None,
            source_sequence=row.get('sequence'),source_at=now,observed=observed,
            remaining_s=float(remaining) if observed else None,threshold_s=5.,
            blocked=bool(version is not None and not allowed),
            reason=('disabled' if version is None else 'buff_unknown' if not observed else
                    'refresh_due' if allowed else 'buff_at_least_5s'),
            release_unchanged=True,observation_features_retained_for_checkpoint_compatibility=True)

    def guard_pending_independence_proof(self):
        """Unknown held Guard is its own audit, not an exclusive tactic owner."""
        row=self.row or {}; state=row.get('input',{}); pending=state.get('pending')
        transaction=self.tracker.snapshot()['transaction']
        raw=row.get('slots',[{}])[0];now=row.get('read_ended')
        allowed=bool(self.guard_pending_independence_version is not None
            and self.control_available and state.get('enabled') is True
            and row.get('external_gap') is not True and _clock(raw,now) is not None
            and transaction is not None and transaction['tactic']==10
            and not transaction['physical_request_confirmed']
            and 'guard' in state.get('held',()) and isinstance(pending,dict) and not pending)
        return dict(version=self.guard_pending_independence_version,allowed=allowed,
            source_sequence=row.get('sequence'),source_at=now,
            guard_action_id=None if transaction is None else transaction['action_id'],
            preserves_only_incoming_legacy_light_roll=True,does_not_confirm_guard=True,
            reason='actual_held_guard_has_no_queued_keys' if allowed else 'outside_optin_held_guard_scope')

    def roll_resource_gate(self):
        source = self.backend._light_exhaustion_proof or {}
        enabled = self.exhausted_roll_gate_version is not None
        raw = source.get('stamina_raw')
        reliable = source.get('reliable') is True and type(raw) in (int, float) and bool(np.isfinite(raw))
        return dict(version=self.exhausted_roll_gate_version, enabled=enabled,
            sample_id=source.get('sample_id'), stamina_raw=raw, reliable=reliable,
            blocked=bool(enabled and reliable and raw<=0),
            reason='observed_exhaustion_cannot_start_Roll; no_prediction_of_future_regeneration',
            releases_and_existing_Sprint_unchanged=True)

    def record_sample(self,sample):
        if self.sprint_proof['sample_id']!=sample.from_sample_id:raise RuntimeError('full tactic proof source mismatch')
        direction,sprint,tactic=sample.sampled_action
        if self.resource_tactics:
            fp=self.fp_resource_gate()
            if ((tactic in (6,7) and not fp['skill_allowed'])
                    or (tactic==15 and not fp['flask_allowed'])
                    or not sample.actual_mask[12+tactic]):
                raise RuntimeError('resource action differs from observed FP/neutral mask')
        if tactic in (6,7) and (self.skill_buff_refresh_gate()['blocked']
                or not sample.actual_mask[12+tactic]):
            raise RuntimeError('new Skill request violates its saved buff refresh mask')
        if self.heavy_tap_scope is not None:
            if (tactic in (4,5) or (tactic==3 and (not self.heavy_scope_proof['heavy_tap_allowed']
                    or heavy_tap_conditional_blocked(self.heavy_scope_proof,sprint)))):
                raise RuntimeError('full tactic policy sampled outside the HeavyTap scope')
            if tactic in (3,4,5) and not sample.actual_mask[12+tactic]:
                raise RuntimeError('HeavyTap policy sample differs from its saved actual mask')
        blocked=conditional_sprint_attack_blocked(self.sprint_proof,direction,sprint)
        stop_light = bool(tactic == 2 and direction == 0 and sprint == 0
            and getattr(self.backend, '_punish_light_source', None) is not None)
        if tactic in (2,3,4) and (blocked or self.sprint_proof['attackblocked']) and not stop_light:
            raise RuntimeError('full tactic policy sampled forbidden running attack' if self.attack_facing_rule is None
                               else 'full tactic policy sampled attack forbidden by its versioned facing gate')
        conditional_mask=list(sample.actual_mask[12:])
        if heavy_tap_conditional_blocked(self.heavy_scope_proof,sprint):
            conditional_mask[3]=False
        if blocked:
            for i in (2,3,4):conditional_mask[i]=False
        if stop_light:conditional_mask[2]=bool(sample.actual_mask[14])
        from .sprint_attack_gate import conditional_facing_decision
        self.backend.emit('full_tactic_decision',action_id=sample.action_id,action=sample.sampled_action,
            actual_mask=sample.actual_mask,log_probability=sample.log_probability,
            gates=self.gates,sprint_proof=self.sprint_proof,
            conditional_tactic_mask=conditional_mask,conditional_attack_blocked=blocked,
            neutral_stop_first_light=stop_light,
            roll_resource_gate=self.roll_resource_gate(),
            guard_pending_independence=self.guard_pending_independence_proof(),
            skill_buff_refresh_gate=self.skill_buff_refresh_gate(),
            fp_resource_gate=self.fp_resource_gate() if self.resource_tactics else None,
            guard_reset_only_source=self.guard_reset_only_source(),
            guard_reset_exploration=deepcopy(getattr(self, 'guard_mix_audit', None)),
            retreat_roll_exploration=deepcopy(getattr(self, 'retreat_audit', None)),
            guard_reset_commitment=deepcopy(self.guard_reset_option.active) if getattr(self,'guard_reset_option',None) else None,
            heavy_tap_scope_proof=deepcopy(self.heavy_scope_proof),
            conditional_facing_decision=conditional_facing_decision(self.sprint_proof,direction,sprint))

    def submit(self,sample,submitted_at):
        tactic=sample.sampled_action[2]
        if tactic==15:
            if not self.resource_tactics or self.flask_pending is not None or not sample.actual_mask[27]:
                raise RuntimeError('unadmitted blue flask request')
            self.flask_pending=dict(action_id=sample.action_id,submitted_at=submitted_at,
                source_at=self.row['read_ended'],source_fp=self.row['slots'][0].get('fp'))
            self.backend.emit('blue_flask_requested',**self.flask_pending)
            return
        if (tactic==2 and self.guard_pending_independence_proof()['allowed']
                and self.sampled_guard_reset_source(sample) is None):
            # Runtime.submit precedes us but dispatch is asynchronous. Cancel
            # only the old logical Guard transaction here; actual keyup must
            # be seen in a later input snapshot. No extra release is sampled.
            if not sample.actual_mask[14]:
                raise RuntimeError('independent Light differs from saved actual mask')
            old=self.tracker.snapshot()['transaction']
            event=self.tracker.clear('superseded_by_independently_sampled_light')
            event.update(replacement_action_id=sample.action_id,
                guard_pending_independence_version=self.guard_pending_independence_version,
                does_not_claim_guard_animation=True,physical_guard_release_observed=False)
            self.backend.emit('full_tactic_confirmation',record=event)
            record=dict(event='guard_supersession_release_started',action_id=old['action_id'],
                tactic=10,tactic_name='guard_hold',replacement_action_id=sample.action_id,
                source_at=self.row['read_ended'],submitted_at=submitted_at,
                observed_at=self.row['read_ended'],status='pending_physical_release',key='guard',
                guard_pending_independence_version=self.guard_pending_independence_version,
                does_not_claim_guard_animation=True,does_not_claim_attack_animation=True,
                physical_guard_release_observed=False)
            self.release_confirmations['guard']=record
            self.backend.emit('full_tactic_confirmation',record=record)
        if self.guard_reset_option is not None:
            if tactic==10:
                self.guard_reset_option.begin(sample)
                if self.guard_reset_option.deferred_intent:return
            else:self.guard_reset_option.selected(sample)
        if tactic<3:return
        self._submit_guard_reset_origin(sample)
        if tactic in RELEASES:
            key=RELEASES[tactic]
            transaction=self.tracker.snapshot()['transaction']
            state=self.row['input']
            queued_without_hold=key not in state.get('held',()) and key in state.get('pending',{})
            direct_attack = self._pending_direct_heavy_release_proof(transaction) if tactic==5 else None
            if queued_without_hold or direct_attack is not None or (transaction is not None and transaction['key']!=key):
                # Releasing another layer never steals the current animation
                # transaction. Cancelling an unpressed retap has no promised
                # attack animation either; acknowledge its actual key state.
                if queued_without_hold and transaction is not None and transaction['key']==key:
                    event=self.tracker.clear('queued_input_cancelled_before_repress')
                    if event is not None:self.backend.emit('full_tactic_confirmation',record=event)
                record=dict(event='full_tactic_release_started',action_id=sample.action_id,tactic=tactic,
                    tactic_name=TACTICS[tactic],source_at=self.row['read_ended'],submitted_at=submitted_at,
                    observed_at=self.row['read_ended'],status='pending_physical_release',key=key,
                    does_not_claim_attack_animation=True)
                if direct_attack is not None:
                    record.update(preserved_attack_action_id=transaction['action_id'],
                                  preserved_direct_attack_proof=direct_attack)
                self.release_confirmations[key]=record
                self.backend.emit('full_tactic_confirmation',record=record)
                return
        event=self.tracker.submit(sample.action_id,tactic,self.effective_slot,self.row['read_ended'],submitted_at=submitted_at)
        self.backend.emit('full_tactic_confirmation',record=event)

    def _pending_direct_heavy_release_proof(self, transaction):
        """A keyup must not steal the observed Jump's already issued HeavyTap.

        This finite same-source case is not a claim that Release itself caused
        the later attack. Real charge releases retain their two-stage tracker.
        """
        if (not self.pending_direct_heavy_release_enabled or not self.control_available
                or self.row.get('external_gap')
                or transaction is None or transaction['tactic']!=3
                or transaction['physical_request_confirmed']
                or self.row['input'].get('enabled') is not True
                or 'heavy' not in self.row['input'].get('held',())):
            return None
        source=transaction.get('source_window_clock');current=self.gates.get('source_clock')
        if (not source or not current or source['animation_id']!=10202030
                or current['animation_id']!=10202030 or source['speed']!=1. or current['speed']!=1.
                or abs(current['duration_s']-source['duration_s'])>1e-6
                or current['phase_s']<source['phase_s']
                or not 0 < self.row['read_ended']-transaction['source_at'] <= .075
                or 27033250 not in transaction['family']):
            return None
        return dict(version=PENDING_DIRECT_HEAVY_RELEASE_SCOPE['version'],
            original_action_id=transaction['action_id'],source_clock=deepcopy(source),
            current_clock=deepcopy(current),expected_observed_family_member=27033250,
            original_attack_still_requires_new_animation=True)

    def preference_context(self):
        return dict(confirmed_attacks=tuple(deepcopy(self.attack_confirmations)),verified_attack_animation_ids=sorted(self.attack_ids),
                    near_bullet_whiff_version=self.config.get('near_bullet_whiff_version'))

    def clear_preference_confirmations(self):self.attack_confirmations.clear()

    def emitted_effect_proof(self):
        if self.emitted_effect_drain is None:
            return dict(clear=not self.config.get('near_bullet_animation_ids'),
                        reason='no_emission_sources' if not self.config.get('near_bullet_animation_ids')
                        else 'emission_drain_not_configured')
        return self.emitted_effect_drain.proof()

    def scope_reason(self,identity,original_reason):
        self.verify_evidence()
        if identity in (10019200,10019210) and identity not in self.guard_damage_ids:return original_reason
        if identity in (70010,27031700) and not self.riposte_receiver_ids:return original_reason
        if type(identity) is not int or identity not in self.verified_ids:return original_reason
        desc=self.backend.frames.describe(identity)
        if not desc.get('animation_known'):return original_reason
        if self.resource_tactics and identity in self.config.get('blue_flask_animation_ids',()):
            # The observed item Goods event refills FP, not a damaging effect.
            # Its own cancellation tracks still gate combat decisions.
            if not desc.get('attack_windows') and not desc.get('bullet_spawn_windows'):
                return None
        if desc.get('attack_windows') and identity not in self.attack_ids:return original_reason
        if (desc.get('bullet_spawn_windows') or desc.get('other_event_windows')) and identity not in self.config.get('near_bullet_animation_ids',()):
            return original_reason
        return None
