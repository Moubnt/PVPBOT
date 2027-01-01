"""CPU frozen opponent resources and round bridge; no input or network imports.

Loading/verification is explicit and must finish before worker sampling starts.
The tiny life observer reuses the HP micro validator but awards no reward and
creates no PPO buffer, optimizer, competing input owner or terminal receipt.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .frozen_actor_numpy import FrozenActor, valid_sha
from .frozen_model_opponent import EquipmentBinding, FrozenModelOpponent, LifecycleObservation
from .live_candidates import VERSION as CANDIDATE_VERSION, LIGHT_EVIDENCE_SHA256, ROLLING_LIGHT_EVIDENCE_SHA256
from .roll_primitive import ACTUATOR_VERSION
from .trajectory import CombatFrame, finite, micro_baseline_error, micro_hp_events

VERSION = 'frozen-model-worker-v1.3-dead-actor-retired-tail-life'
EQUIPMENT_SCHEMA = 'frozen_model_equipment_binding_v1'


def _require(condition, reason):
    if not condition:
        raise ValueError('frozen_model:' + reason)


def _read_end_damage(prev, row, frame):
    """Account for a complete HP edge when only the *end* of one read was late.

    This runs after model.ingest, before reinitializing the animation history.
    Both ordinary HP snapshots must agree with the two independently anchored
    HP streams. Never infer damage from the ordinary samples alone.
    """
    before = CombatFrame.from_sample(prev, episode_id=frame.episode_id, mode='combat')
    if not (before.valid and before.hp_valid and before.hp_micro and
            before.sampled_at == prev['read_ended'] and row['input'].get('pending') == {}
            and prev['input'].get('pending') == {} and
            prev['input'].get('held') == row['input'].get('held') and
            set(row['input'].get('held') or ()) <= {'w','a','s','d','space'}):
        return None
    events, zeros, err, keys = micro_hp_events(before, frame, scope='combat')
    raw = frame.hp_micro['events']
    if (err or any(zeros) or len(events)!=1 or len(keys)!=1 or len(raw)!=1
            or tuple(s['hp'] for s in prev['slots']) != (before.self_hp,before.enemy_hp)
            or (before.self_max_hp,before.enemy_max_hp) != (frame.self_max_hp,frame.enemy_max_hp)):
        return None
    event = raw[0]
    which = event.get('actor')
    if (which not in ('self','enemy') or event.get('kind') != 'damage'
            or event.get('reliable_interval') is not True):
        return None
    i = int(which == 'enemy')
    old = before.self_hp,before.enemy_hp
    new = frame.self_hp,frame.enemy_hp
    if not (old[1-i] == new[1-i] and old[i] == event['old'] > event['new'] == new[i] > 0
            and before.sampled_at < event['at'] <= frame.sampled_at):
        return None
    return dict(actor=which,old=old[i],new=new[i],event_seq=event['event_seq'])


def isolated_peer_jitter(core, row, now):
    """Called only after ingest verified this exact HP window on the frozen worker."""
    model, prev = core._model_script, core.latest
    barrier = core.start_barrier or {}
    if (model is None or core._script is not model or core.should_stop
            or not getattr(model.resources, 'full_tactics', False)
            or core.phase != 'opponent' or not core._receipt_pending()
            or core.terminal or core.drain_proof or core._pending_close
            or core.maintenance_active or core.lock_recovery or core._recovery_inputs_paused
            or core._arm_clock_wait is not None or core.human_controlled
            or barrier.get('state') != 'committed' or barrier.get('protocol') != 'armed_commit_v2'
            or barrier.get('first_enabled_observation_at') is None
            or model.retired or any(model.dead_latched) or now >= model.end
            or not prev or core.previous_combat is not prev or prev.get('external_gap') is not False
            or prev.get('frozen_peer_jitter') or type(row.get('external_gap')) is not bool
            or core.last_sample_seq != prev['sequence'] or row['sequence'] != prev['sequence'] + 1):
        return None
    actor = model.adapter
    desc = actor.actor.manifest
    if (desc.get('schema') != 'pvpbot2_frozen_full_policy_v1'
            or desc.get('decision_period_s') != 1/30 or desc.get('learning') is not False
            or 'paired_sampling' in desc or actor.paired is not None
            or (barrier.get('opponent_identity') or {}).get('style') != model.style):
        return None
    if model.style == 'mirror_breakaway_v1':
        if (not desc.get('script_only') or not desc.get('evaluation_only')
                or desc.get('rule_opponent', {}).get('version') != 'mirror-retreat-2229-v1'):
            return None
    elif model.style != 'frozen_model' or actor.rule is not None or actor.policy is None:
        return None
    start_gap = row['monotonic'] - prev['monotonic']
    read_gap = row['read_ended'] - prev['read_ended']
    age = now - row['read_ended']
    # Sampler uses start-to-start, observer uses read-to-read. Require
    # independent clock proof before restarting history for either one.
    late_start = (row['external_gap'] and .050 < start_gap <= .060 and row.get('missed_slots')==1)
    late_finish = (not row['external_gap'] and 0 < start_gap <= .050 and
                   .050 < read_gap <= .060 and row.get('missed_slots')==0)
    if not ((late_start or late_finish) and row.get('interval_s') == start_gap
            and 0 < read_gap <= .060 and 0 <= age <= .020
            and 0 < row.get('deadline_lateness_s', 0) <= .027):
        return None
    frame = model.previous
    micro = row.get('hp_micro') or {}
    if (not frame or frame.sampled_at != row['read_ended'] or not frame.valid or not frame.hp_valid
            or frame.hp_micro != micro or micro.get('complete') is not True
            or micro.get('from_at') != prev['read_ended'] or micro.get('through_at') != row['read_ended']
            or not 0 <= micro.get('max_gap_s', 1) <= .020):
        return None
    damage = None
    if micro.get('events') != []:
        # No skipped slot, no missing HP and no carry-over action. Never
        # take this path for a script, learning, a late start or a death.
        if (not late_finish or model.style != 'frozen_model'
                or not isinstance(micro.get('events'), list) or len(micro['events']) != 1):
            return None
        damage = _read_end_damage(prev, row, frame)
        if damage is None:
            return None
    for sample in (prev, row):
        state = sample.get('input') or {}
        slots = sample.get('slots', ())
        hp = (frame.self_hp, frame.enemy_hp)
        if damage and sample is prev:
            hp = (damage['old'], hp[1]) if damage['actor'] == 'self' else (hp[0], damage['old'])
        if (sample.get('mode') != 'opponent' or state.get('enabled') is not True
                or state.get('fault_reason') or state.get('maintenance_held')
                or state.get('control_owner') != 'policy' or len(slots) != 2
                or tuple(s.get('local_id') for s in slots) != actor.identities
                or not slots[0].get('locked') or slots[0].get('lock_target_handle') != slots[1]['local_id']
                or any(not s.get('valid') or not s.get('animation_clock_observed')
                       or not 0 <= sample['read_ended']-s['sample_ended'] <= .020
                       or not 0 < s['hp'] <= s['max_hp'] for s in slots)
                or tuple(s['hp'] for s in slots) != hp
                or tuple(s['max_hp'] for s in slots) != (frame.self_max_hp,frame.enemy_max_hp)):
            return None
    return dict(sequence=row['sequence'], previous_sequence=prev['sequence'], interval_s=start_gap,
                read_end_gap_s=read_gap, age_s=age, raw_external_gap=row['external_gap'], trainable=False,
                **({'damage_evidence': damage} if damage else {}))


def _trusted_file(root, relative, expected, max_bytes):
    root = Path(root).resolve()
    _require(isinstance(relative, str) and '\\' not in relative and ':' not in relative
             and not relative.startswith('/') and all(p not in ('', '.', '..') for p in relative.split('/')),
             'noncanonical artifact path')
    path = root.joinpath(*relative.split('/'))
    _require(path.resolve() == path and path.is_file(), 'artifact alias/missing file')
    _require(valid_sha(expected), 'trusted artifact SHA required')
    _require(path.stat().st_size <= max_bytes, 'artifact size limit')
    raw = path.read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == expected, 'artifact hash mismatch')
    return path, json.loads(raw)


class FrozenModelResources:
    """One preloaded actor/observer reused serially across explicit new rounds."""

    def __init__(self, adapter, equipment, *, manifest_sha256, equipment_sha256, verification):
        self.adapter, self.equipment = adapter, deepcopy(equipment)
        self.manifest_sha256, self.equipment_sha256 = manifest_sha256, equipment_sha256
        self.verification = deepcopy(verification)
        self.active = None
        # Construct static provenance before ownership, not on a round command.
        self._public_metadata = dict(worker_version=VERSION,
            model_manifest_sha256=self.manifest_sha256, equipment_sha256=self.equipment_sha256,
            configuration_id=self.equipment['configuration_id'],
            policy_version=self.adapter.actor.manifest['source']['policy_version'],
            actor_source=deepcopy(self.adapter.actor.manifest['source']),
            actuator=self.adapter.roll_primitive.configuration(), verification=deepcopy(self.verification))
        self._round_metadata = {k:deepcopy(v) for k,v in self._public_metadata.items() if k != 'verification'}
        self._round_metadata['startup_verification_ref'] = 'frozen_model_startup.json'

    @classmethod
    def load(cls, root, frames, *, node_id, manifest_path, manifest_sha256,
             equipment_path, equipment_sha256, game_verifier=None):
        began = time.perf_counter()
        path, manifest = _trusted_file(root, manifest_path, manifest_sha256, 8_000_000)
        _require(path.name == 'manifest.json', 'actor manifest name')
        _, equipment = _trusted_file(root, equipment_path, equipment_sha256, 2_000_000)
        expected = dict(schema=EQUIPMENT_SCHEMA, node_id=node_id, fixed_setup_verified=True,
            self_light_animation=27032000, frame_version='1.17', candidate_version=CANDIDATE_VERSION,
            candidate_evidence_sha256=LIGHT_EVIDENCE_SHA256,
            rolling_light_evidence_sha256=ROLLING_LIGHT_EVIDENCE_SHA256,
            actuator_version=ACTUATOR_VERSION, roll_direction_hold_s=.100,
            inventory_ids_verified=False, evidence_source='user_declared_and_mechanical_f27')
        _require(all(equipment.get(k) == v for k,v in expected.items()), 'equipment binding unsupported')
        _require(all(isinstance(equipment.get(k), str) and equipment[k] for k in
                     ('configuration_id', 'self_name', 'enemy_name')), 'equipment identity missing')
        _require(equipment['self_name'] != equipment['enemy_name'], 'ambiguous character names')
        sources = frames.manifest['sources']
        animations = next(s['sha256'] for s in sources if s['file'] == 'animations.json')
        _require(frames.version == '1.17' and equipment.get('frame_animations_sha256') == animations
                 and equipment.get('frame_catalog_sha256') == frames.manifest['catalog']['sha256'],
                 'frame snapshot mismatch')
        if game_verifier is None:
            from .game_semantics import verify_game_semantics
            game_verifier = verify_game_semantics
        verified = game_verifier(root)
        _require(verified.get('verified') is True and verified.get('enabled') is True
                 and valid_sha(equipment.get('game_profile_sha256'))
                 and verified.get('profile_sha256') == equipment['game_profile_sha256'],
                 'current-node game profile not verified')
        if manifest.get('schema') == 'pvpbot2_frozen_full_policy_v1':
            from .full_opponent_resources import load_full_resources
            return load_full_resources(root, path, manifest, equipment,
                manifest_sha256=manifest_sha256, equipment_sha256=equipment_sha256,
                verification=dict(game_semantics=verified, loaded_before_control=True,
                                  load_started_at=began))
        actor = FrozenActor.load(path.parent, expected_manifest_sha256=manifest_sha256,
                                 normalization=manifest['normalization'])
        adapter = FrozenModelOpponent(actor, frames, normalization=manifest['normalization'],
                                      roll_direction_hold_s=equipment['roll_direction_hold_s'])
        # np.random is lazy-loaded. Deterministic actor warmup alone does not
        # import it: the first real round would pay that cost with sampling live.
        rng_started = time.perf_counter()
        startup_rng = np.random.default_rng(0)
        rng_warmup_seconds = time.perf_counter()-rng_started
        # CPU-only shape/weights warmup, completed before input ownership.
        mask = np.zeros(16, dtype=bool); mask[[0,9,12]] = True
        actor.predict(np.zeros(7922, dtype=np.float32), mask, rng=startup_rng, deterministic=True)
        return cls(adapter, equipment, manifest_sha256=manifest_sha256, equipment_sha256=equipment_sha256,
            verification=dict(game_semantics=verified, loaded_before_control=True,
                              rng_warmup=dict(completed_before_control=True, seed=0,
                                              seconds=rng_warmup_seconds, reused_for_round=False),
                              load_seconds=time.perf_counter()-began, worker_version=VERSION))

    def new_round(self, args, *, run_id, round_id, row, now, clock=time.perf_counter):
        began = clock()
        _require(self.active is None or self.active.retired, 'previous model round still active')
        for name, expected in (('model_manifest_sha256', self.manifest_sha256),
                               ('equipment_sha256', self.equipment_sha256),
                               ('configuration_id', self.equipment['configuration_id'])):
            _require(args.get(name) == expected, 'command ' + name + ' mismatch')
        _require(args.get('require_terminal_receipt') is True, 'model D requires terminal receipt')
        _require(type(args.get('deterministic')) is bool, 'explicit sampling mode required')
        slots = row['slots']
        _require([s.get('name') for s in slots] == [self.equipment['self_name'],self.equipment['enemy_name']],
                 'actual local characters differ from equipment binding')
        binding = EquipmentBinding(self.equipment['configuration_id'], self.equipment_sha256, True)
        checked = clock()
        self.adapter.reset(f'{run_id}:opponent:{round_id}', seed=args.get('seed'),
                           identities=tuple(s['local_id'] for s in slots), equipment=binding)
        reset_at = clock()
        script = getattr(self, 'script_class', FrozenModelScript)(self, args, now)
        script.ingest(row, baseline=True)
        completed = clock()
        script.round_initialization_timing = dict(started_at=began, completed_at=completed,
            binding_check_s=checked-began, adapter_reset_s=reset_at-checked,
            script_and_hp_baseline_s=completed-reset_at)
        self.active = script
        return script

    def public_metadata(self):
        return deepcopy(self._public_metadata)


class FrozenModelScript:
    style = 'frozen_model'

    def __init__(self, resources, args, now):
        duration, tail = args.get('duration_s'), args.get('tail_s')
        _require(type(duration) in (int,float) and type(tail) in (int,float)
                 and 0 < tail <= min(10,duration) and duration <= 3600, 'finite D horizon required')
        self.resources, self.adapter, self.args = resources, resources.adapter, deepcopy(args)
        self.policy_version = f"frozen-model-v{self.adapter.actor.manifest['source']['policy_version']}"
        self.end, self.tail_end = now+duration-tail, now+duration
        self.previous = None
        self.dead_latched, self.first_death_at = (False,False), None
        self.observations = self.decisions = 0
        self.retired = False
        self.created_at = now

    def activate(self, now):
        """Arm-to-commit changes only the unused horizon, not history/RNG."""
        _require(not self.retired and self.decisions == 0, 'activation after policy decision')
        shift = now-self.created_at
        _require(0 <= shift <= 5., 'invalid armed activation delay')
        self.end += shift
        self.tail_end += shift
        self.created_at = now

    def ingest(self, row, *, baseline=False):
        _require(not self.retired, 'retired model round')
        frame = CombatFrame.from_sample(row, episode_id=self.adapter.round_id, mode='combat')
        _require(frame.hp_valid, 'invalid HP/identity frame')
        if baseline:
            _require(self.previous is None, 'duplicate model baseline')
            error = micro_baseline_error(frame)
            _require(not error, str(error))
        else:
            _require(self.previous is not None, 'model baseline missing')
            _require(0 < frame.sampled_at-self.previous.sampled_at <= .075, 'model life observation gap')
            _require(frame.hp_micro is not None, 'HP micro telemetry missing')
            _, zeros, error, _ = micro_hp_events(self.previous, frame, scope='combat')
            _require(not error, str(error))
            # Ordinary HP can see death after the last micro endpoint while
            # the current internal animation is still the interrupted attack.
            # This is a stop signal only: keep the untouched micro endpoint and
            # let its next owned window carry the real damage/refill edges.
            _require((frame.self_identity, frame.enemy_identity) == self.adapter.identities,
                     'ordinary death identity changed')
            ordinary_zero = tuple(finite(hp) and hp == 0 for hp in frame.raw_full_hp)
            for index, observed in enumerate(ordinary_zero):
                if observed:
                    maximum = frame.raw_full_max_hp[index]
                    _require(finite(maximum) and maximum > 0
                             and maximum == (frame.self_max_hp, frame.enemy_max_hp)[index],
                             'ordinary death maximum mismatch')
            found = tuple(a or b or c for a,b,c in zip(frame.dead, zeros, ordinary_zero))
            if any(found) and self.first_death_at is None:
                self.first_death_at = row['read_ended']
            self.dead_latched = tuple(a or b for a,b in zip(self.dead_latched, found))
        self.previous = frame

    def observe(self, row, *, maintenance_active=False, death_draining=False):
        """Consume an actual row once, independently of inference freshness.

        In particular the pre-resume baseline has no policy choice. It is kept
        in history with its original disabled-input state, never retimestamped.
        All following rows still require the full consecutive HP/history chain.
        """
        _require(not self.retired, 'retired model decision')
        lifecycle=LifecycleObservation(row['read_ended'], self.dead_latched,
            bool(death_draining or any(self.dead_latched)), self.first_death_at, bool(maintenance_active))
        result = self.adapter.observe(row, round_id=self.adapter.round_id, lifecycle=lifecycle,
            configuration_id=self.resources.equipment['configuration_id'], equipment_still_verified=True)
        self.observations += 1
        return result

    def execute_intent(self, row, *, runtime, clock, blocked, maintenance_active, death_draining):
        """No key output; runtime exposes snapshot only. Caller owns submission."""
        self.observe(row, maintenance_active=maintenance_active, death_draining=death_draining)
        decision=self.adapter.decide(runtime_state=runtime.snapshot(), now=clock(),
                                     blocked=bool(blocked), deterministic=self.args['deterministic'])
        self.decisions += 1
        # A fresh runtime snapshot and actual local time immediately before handoff.
        prepared_at=clock()
        result=self.adapter.prepare_execution(decision, submitted_at=prepared_at,
                                              runtime_state=runtime.snapshot(), blocked=bool(blocked))
        result['intent_prepared_at']=prepared_at
        return result

    def pause(self, reason):
        self.adapter.roll_primitive.clear(reason)

    def retire(self, reason):
        self.pause(reason)
        self.retired = True

    def retire_to_tail(self, row):
        """End this actor permanently; retain only positive life evidence."""
        _require(not self.retired and any(self.dead_latched), 'tail retirement requires confirmed death')
        _require(self.previous is not None and self.previous.sampled_at == row['read_ended'],
                 'tail retirement requires current validated model row')
        tail = FrozenModelTailLife(self, row)
        self.retire('original_life_death_inputs_quiesced')
        return tail

    def private_metadata(self):
        return dict(**deepcopy(self.resources._round_metadata), seed=self.args['seed'],
                    deterministic=self.args['deterministic'], role='frozen_opponent_only',
                    observations=self.observations, decisions=self.decisions,
                    original_life_dead_latched=self.dead_latched, first_death_at=self.first_death_at,
                    rng_state=deepcopy(self.adapter.rng.bit_generator.state),
                    learning=False, reward_computed=False)


class FrozenModelTailLife:
    """Retired actor's same-round death diagnostics, never a training input.

    Raw observations and ownership remain strict. Missing auxiliary micro HP is
    logged as unknown, not repaired. Positive zeros from a fully validated owned
    window can still latch the second death after an earlier unknown window.
    No actor, RNG, observation history, action or reward is kept here.
    """

    def __init__(self, script, row):
        self.episode_id = script.adapter.round_id
        self.identities = script.adapter.identities
        self.maxima = tuple(script.previous.raw_full_max_hp)
        self.previous = script.previous
        self.previous_sequence = row['sequence']
        self.stream_id = script.previous.hp_micro['stream_id']
        self.dead_latched = tuple(script.dead_latched)
        self.first_death_at = script.first_death_at
        self.retired_at_observation = row['read_ended']
        self.micro_unknown_windows = 0
        self.last_micro_unknown = None
        self.observations = 0

    def snapshot(self):
        return dict(actor_permanently_retired=True, episode_id=self.episode_id,
                    identities=self.identities, dead_latched=self.dead_latched,
                    first_death_at=self.first_death_at,
                    retired_at_observation=self.retired_at_observation,
                    last_sequence=self.previous_sequence,
                    last_observation_at=self.previous.sampled_at,
                    observations=self.observations,
                    auxiliary_micro_unknown_windows=self.micro_unknown_windows,
                    last_micro_unknown=deepcopy(self.last_micro_unknown),
                    proves_no_second_death=False, learning=False, reward_computed=False)

    def ingest(self, row):
        frame = CombatFrame.from_sample(row, episode_id=self.episode_id, mode='combat')
        _require(frame.valid and not frame.external_gap
                 and row['sequence'] == self.previous_sequence + 1
                 and 0 < frame.sampled_at-self.previous.sampled_at <= .075,
                 'retired life observation gap/invalid slot')
        _require((frame.self_identity, frame.enemy_identity) == self.identities,
                 'retired life identity changed')
        _require(tuple(frame.raw_full_max_hp) == self.maxima and all(
            finite(hp) and finite(maximum) and maximum > 0 and 0 <= hp <= maximum
            for hp, maximum in zip(frame.raw_full_hp, frame.raw_full_max_hp)),
            'retired life raw HP/maximum invalid')
        data = frame.hp_micro
        error, scope, zeros = None, 'continuous_owned_window', (False, False)
        if not isinstance(data, dict):
            error = 'hp_micro_missing_window'
        elif data.get('from_at') != self.previous.sampled_at or data.get('stream_id') != self.stream_id:
            error = 'hp_micro_tail_window_or_stream_mismatch'
        elif (not isinstance(data.get('end'), dict)
              or any(not isinstance(data['end'].get(actor), dict) for actor in ('self', 'enemy'))):
            error = 'hp_micro_missing_end_anchor'
        elif tuple(data['end'][actor].get('max_hp') for actor in ('self', 'enemy')) != self.maxima:
            error = 'hp_micro_tail_maximum_mismatch'
        else:
            _, zeros, error, _ = micro_hp_events(self.previous, frame, scope='retired_peer_diagnostic')
            # A prior missing endpoint cannot poison all future positive death
            # observations. Validate this actual (previous row, current row]
            # window independently, without claiming continuity over the hole.
            if error == 'hp_micro_missing_previous_anchor':
                _, zeros, isolated_error, _ = micro_hp_events(None, frame, scope='retired_peer_diagnostic')
                if isolated_error is None:
                    scope = 'owned_window_only_prior_continuity_unknown'
                    error = None
            if error is None:
                zeros = tuple(zero or hp == 0 for zero, hp in zip(zeros, (frame.self_hp, frame.enemy_hp)))
        if error is not None:
            zeros = (False, False)
            self.micro_unknown_windows += 1
            self.last_micro_unknown = dict(sequence=row['sequence'], from_at=self.previous.sampled_at,
                through_at=frame.sampled_at, reason=error,
                max_gap_s=data.get('max_gap_s') if isinstance(data, dict) else None,
                source_reasons=deepcopy(data.get('reasons')) if isinstance(data, dict) else None,
                proves_no_second_death=False, reward_computed=False)
        found = tuple(raw == 0 or animation or micro for raw, animation, micro in zip(
            frame.raw_full_hp, (frame.self_death_animation, frame.enemy_death_animation), zeros))
        additional = [i for i, (old, new) in enumerate(zip(self.dead_latched, found)) if new and not old]
        self.dead_latched = tuple(old or new for old, new in zip(self.dead_latched, found))
        self.previous, self.previous_sequence = frame, row['sequence']
        self.observations += 1
        return dict(observation_sequence=row['sequence'], observation_at=frame.sampled_at,
                    additional_dead_slots=additional, dead_latched=self.dead_latched,
                    micro_unknown=deepcopy(self.last_micro_unknown) if error is not None else None,
                    micro_validation_scope=scope if error is None else 'unknown',
                    original_HP_rows_unchanged=True, learning=False, reward_computed=False)
