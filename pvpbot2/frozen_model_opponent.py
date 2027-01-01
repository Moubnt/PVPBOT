"""Pure frozen-D observation/action adapter. No worker/device/network imports.

The caller owns fresh local rows, lifecycle, verified setup, actual input
submission and release. This adapter never treats a request as game execution.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from .frozen_actor_numpy import FrozenActor, json_sha, valid_sha, validate_normalization
from .observation_runtime import ControlObservation, ObservationRuntime, finite
from .live_candidates import resolve_candidates
from .roll_primitive import FixedForwardRollPrimitive
from .trajectory import observed_animation_clock, reliable_animation_clock

VERSION = 'frozen-model-opponent-D-observation-v1.1'
NONE = (0, 0, 0)
RUNTIME_KEYS = frozenset(('w', 'a', 's', 'd', 'space', 'light', 'heavy', 'mouse_left',
                          'mouse_right', 'shift', 'e', 'q'))


class FrozenOpponentInputError(ValueError):
    """Stop/release externally and establish a new round after this error."""


@dataclass(frozen=True)
class EquipmentBinding:
    configuration_id: str
    evidence_sha256: str
    fixed_setup_verified: bool
    self_light_animation: int = 27032000
    frame_version: str = '1.17'


@dataclass(frozen=True)
class LifecycleObservation:
    observed_at: float
    dead_latched: tuple[bool, bool] = (False, False)
    death_draining: bool = False
    first_death_at: float | None = None
    maintenance_active: bool = False


@dataclass(frozen=True)
class ModelObservation:
    round_id: str
    sequence: int
    sampled_at: float
    vector: np.ndarray
    combat_available: bool
    lifecycle: LifecycleObservation


@dataclass(frozen=True)
class ModelDecision:
    decision_id: str
    observation: ModelObservation
    sampled_at: float
    sampled_action: tuple[int, int, int]
    log_probability: float
    actual_mask: tuple[bool, ...]
    raw_logits: tuple[float, ...]
    probabilities: tuple[float, ...]
    policy_version: int
    combat_permitted_at_sampling: bool


def _require(condition, reason):
    if not condition:
        raise FrozenOpponentInputError(reason)


def _runtime(state):
    _require(isinstance(state, dict) and type(state.get('enabled')) is bool,
             'runtime enabled state unknown')
    _require('fault_reason' in state and state['fault_reason'] is None, 'runtime fault or unknown fault status')
    _require(isinstance(state.get('held'), (list, tuple)) and isinstance(state.get('pending'), dict),
             'actual held/pending state unknown')
    _require(all(isinstance(k, str) and k in RUNTIME_KEYS for k in state['held']), 'unknown held key')
    _require(all(k in ('space', 'light', 'heavy') for k in state['pending']), 'unknown pending key')


class FrozenModelOpponent:
    def __init__(self, actor: FrozenActor, frames, *, normalization, roll_direction_hold_s=.100):
        validate_normalization(normalization)
        _require(actor.normalization_sha256 == json_sha(normalization), 'actor normalization mismatch')
        self.actor, self.frames = actor, frames
        self.normalization = deepcopy(normalization)
        self.observer = ObservationRuntime(frames)
        # Same shape-only bootstrap as LiveBackend; no device read.
        self.observer.build([{}, {}], now=0)
        actual = self.observer.schema_manifest()
        expected = normalization['schema']['prefix_schema']
        _require(json_sha(actual) == json_sha(expected), 'actual history/frame schema differs from actor')
        self.observer.reset('before_frozen_model_round')
        self.roll_primitive = FixedForwardRollPrimitive(hold_s=roll_direction_hold_s)
        self.round_id = None
        self.current = self.pending = None
        self.failed = False
        self.last_tactic = self.last_action_at = None

    def fixed_normalization(self):
        return deepcopy(self.normalization)

    def reset(self, round_id, *, seed, identities, equipment: EquipmentBinding):
        _require(isinstance(round_id, str) and bool(round_id) and round_id != self.round_id,
                 'explicit distinct new round ID required')
        _require(type(seed) is int and seed >= 0, 'explicit nonnegative round RNG seed required')
        _require(isinstance(identities, tuple) and len(identities) == 2
                 and all(type(i) is int and 0 < i < 2**64 for i in identities)
                 and identities[0] != identities[1], 'two distinct known local identities required')
        _require(isinstance(equipment, EquipmentBinding) and equipment.fixed_setup_verified is True
                 and isinstance(equipment.configuration_id, str) and bool(equipment.configuration_id)
                 and valid_sha(equipment.evidence_sha256) and equipment.self_light_animation == 27032000
                 and equipment.frame_version == self.frames.version == '1.17',
                 'fixed equipment/stance evidence unknown or unsupported')
        self.round_id, self.identities, self.equipment = round_id, identities, equipment
        self.rng = np.random.default_rng(seed)
        self.observer.reset('fresh_D_round')
        self.roll_primitive.clear('fresh_D_round')
        self.current = self.pending = None
        self.last_tactic = self.last_action_at = None
        self.last_sequence = self.last_at = self.first_death_at = None
        self.dead_latched, self.draining = (False, False), False
        self.decision_count, self.failed = 0, False

    def _fail(self, reason):
        self.failed = True
        self.roll_primitive.clear('frozen_model_invalid_input')
        raise FrozenOpponentInputError(reason)

    def _lifecycle(self, lifecycle, now):
        _require(isinstance(lifecycle, LifecycleObservation), 'explicit observed lifecycle required')
        _require(finite(lifecycle.observed_at) and -.005 <= now-lifecycle.observed_at <= .075,
                 'lifecycle observation is stale/future')
        _require(isinstance(lifecycle.dead_latched, tuple) and len(lifecycle.dead_latched) == 2
                 and all(type(x) is bool for x in lifecycle.dead_latched)
                 and type(lifecycle.death_draining) is bool and type(lifecycle.maintenance_active) is bool,
                 'lifecycle flags unknown')
        _require(all(not old or new for old, new in zip(self.dead_latched, lifecycle.dead_latched)),
                 'original-life death latch cleared inside round')
        _require(not self.draining or lifecycle.death_draining, 'death drain cleared inside round')
        if any(lifecycle.dead_latched):
            _require(lifecycle.death_draining and finite(lifecycle.first_death_at)
                     and lifecycle.first_death_at <= now, 'dead latch needs observed first-death time/drain')
        else:
            _require(lifecycle.first_death_at is None, 'first-death time without original-life death')
        if self.first_death_at is not None:
            _require(lifecycle.first_death_at == self.first_death_at, 'first-death time changed')

    def observe(self, row, *, round_id, lifecycle, configuration_id, equipment_still_verified):
        """Build once per continuous actual local row. Any hole fails the round.

Runtime state here is the state recorded with the row. The separate live
snapshot used for action masks belongs to decide(), just as in FullPVP.
"""
        try:
            _require(not self.failed and self.round_id is not None and round_id == self.round_id,
                     'round inactive, failed, or mismatched')
            _require(self.pending is None, 'unconsumed policy decision')
            _require(equipment_still_verified is True and configuration_id == self.equipment.configuration_id,
                     'equipment evidence revoked, unknown, or changed')
            _require(isinstance(row, dict) and finite(row.get('read_ended')), 'row time unknown')
            now, seq = row['read_ended'], row.get('sequence')
            _require(type(seq) is int and seq >= 0 and row.get('external_gap') is False, 'row sequence/gap unknown')
            _require(self.last_sequence is None or seq == self.last_sequence+1, 'missing or repeated control row')
            _require(self.last_at is None or 0 < now-self.last_at <= .075, 'noncontinuous control clock')
            slots = row.get('slots')
            _require(isinstance(slots, (list, tuple)) and len(slots) == 2, 'local self/enemy slots required')
            for index, slot in enumerate(slots):
                _require(isinstance(slot, dict) and slot.get('valid') is True
                         and slot.get('local_id') == self.identities[index], 'slot invalid/identity changed')
                _require(finite(slot.get('sample_ended')) and -.005 <= now-slot['sample_ended'] <= .1,
                         'slot timestamp stale/future')
            state = row.get('input')
            _runtime(state)
            self._lifecycle(lifecycle, now)
            # Same authority as CombatFrame: B can retain an old death after
            # revive, and an invalid/stale internal clock cannot confirm one.
            # The caller additionally owns validated micro-HP original lives.
            clocks = tuple(observed_animation_clock(s) for s in slots)
            raw_dead = any((finite(s.get('hp')) and s['hp'] <= 0)
                           or s.get('animation_a') == 60502
                           or (reliable_animation_clock(clock, now) and clock['internal_id'] == 60502)
                           for s, clock in zip(slots, clocks))
            _require(not raw_dead or lifecycle.death_draining,
                     'observed death has not been processed by owning lifecycle')
            if lifecycle.death_draining or lifecycle.maintenance_active or not state['enabled']:
                self.roll_primitive.clear('observed_control_unavailable')
            self.dead_latched, self.draining = lifecycle.dead_latched, lifecycle.death_draining
            self.first_death_at = lifecycle.first_death_at
            pending = {'roll' if k == 'space' else k for k in state['pending']}
            primitive = self.roll_primitive.snapshot()
            if primitive['started_at'] is not None and primitive['started_at'] <= now < primitive['deadline']:
                pending.add('roll')
            available = state['enabled'] and not lifecycle.death_draining and not lifecycle.maintenance_active
            control = ControlObservation(
                held_keys=frozenset({'light': 'mouse_left', 'heavy': 'shift'}.get(k, k) for k in state['held']),
                held_keys_observed=True, pending=frozenset(pending), pending_observed=True,
                control_available=available, maintenance_active=lifecycle.maintenance_active,
                last_tactic=self.last_tactic,
                last_action_age_s=None if self.last_action_at is None else now-self.last_action_at)
            resolution = resolve_candidates(slots[0], now=now, control=control,
                configuration_matches_evidence=True, roll_execution='forward_pulse')
            observed = self.observer.build(slots, now=now, control=control, candidates=resolution.bindings)
            _require(observed.valid and not observed.external_interrupt, 'invalid history observation')
            age = 0. if lifecycle.first_death_at is None else now-lifecycle.first_death_at
            suffix = [*lifecycle.dead_latched, lifecycle.death_draining, min(1., max(0., age/20.))]
            vector = np.asarray([*observed.policy_vector(), *suffix], dtype=np.float32)
            _require(vector.shape == (7922,) and np.isfinite(vector).all(), 'policy vector shape/nonfinite')
            vector.flags.writeable = False
            self.current = ModelObservation(self.round_id, seq, now, vector, available, lifecycle)
            self.last_sequence, self.last_at = seq, now
            self.candidate_diagnostics = resolution.diagnostics
            return self.current
        except (ValueError, KeyError, TypeError) as error:
            self._fail(str(error))

    def action_masks(self, *, runtime_state, now, blocked=False):
        _require(not self.failed and self.current is not None, 'no current valid observation')
        _require(finite(now) and 0 <= now-self.current.sampled_at <= .075, 'stale/future policy decision')
        _require(type(blocked) is bool, 'control handoff state unknown')
        _runtime(runtime_state)
        mask = np.zeros(16, dtype=bool)
        mask[[0, 9, 12]] = True
        if blocked or not self.current.combat_available or not runtime_state['enabled']:
            return mask
        mask[:9] = True
        deadline = self.roll_primitive.snapshot()['deadline']
        mask[13] = 'space' not in runtime_state['pending'] and not (deadline is not None and now < deadline)
        mask[14] = 'light' not in runtime_state['pending']
        return mask

    def decide(self, *, runtime_state, now, blocked=False, deterministic=False):
        try:
            _require(self.pending is None, 'decision already awaiting execution handoff')
            mask = self.action_masks(runtime_state=runtime_state, now=now, blocked=blocked)
            output = self.actor.predict(self.current.vector, mask, rng=self.rng, deterministic=deterministic)
            self.pending = ModelDecision(f'{self.round_id}:frozen:{self.decision_count}', self.current, now,
                tuple(int(i) for i in output['action']), float(output['log_prob']), tuple(bool(i) for i in mask),
                tuple(float(i) for i in output['raw_logits']), tuple(float(i) for i in output['probabilities']),
                self.actor.manifest['source']['policy_version'],
                self.current.combat_available and runtime_state['enabled'] and not blocked)
            self.decision_count += 1
            return self.pending
        except (ValueError, KeyError, TypeError) as error:
            self._fail(str(error))

    def prepare_execution(self, decision, *, submitted_at, runtime_state, blocked=False):
        """Return request intent; the caller submits it once or fails the round.

Matches FullPVP bookkeeping immediately before runtime.submit. On submission
error the caller must release and abort/reset, not reuse this mutated state.
Never equate this intent with OS delivery or a confirmed in-game animation.
"""
        try:
            _require(not self.failed and isinstance(decision, ModelDecision) and decision is self.pending,
                     'foreign/replayed decision')
            _require(finite(submitted_at) and 0 <= submitted_at-decision.sampled_at <= .075,
                     'stale/future submission')
            _runtime(runtime_state)
            _require(type(blocked) is bool, 'submission control handoff state unknown')
            cancelled = blocked or not runtime_state['enabled'] or not decision.combat_permitted_at_sampling
            self.pending = None
            if cancelled:
                self.roll_primitive.clear('submission_control_unavailable')
                return {'decision': decision, 'request': None, 'primitive': None,
                        'cancelled': decision.sampled_action != NONE, 'release_required': True}
            direction, sprint, tactic = decision.sampled_action
            _require(sprint == 0 and tactic in (0, 1, 2), 'sample outside open D action set')
            primitive = self.roll_primitive.resolve(direction, tactic, now=submitted_at)
            if tactic:
                self.last_tactic = ('none', 'roll', 'light')[tactic]
                self.last_action_at = decision.sampled_at
            return {'decision': decision, 'request': {'action_id': decision.decision_id,
                'direction': primitive.direction, 'sprint': sprint, 'tactic': tactic,
                'policy_version': str(decision.policy_version), 'sampled_log_prob': decision.log_probability},
                'primitive': primitive.as_dict(), 'cancelled': False, 'release_required': False}
        except (ValueError, KeyError, TypeError) as error:
            self._fail(str(error))
