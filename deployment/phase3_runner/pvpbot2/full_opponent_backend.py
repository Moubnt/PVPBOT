"""Local opponent bridge to the learner's observable action contract.

This constructs no device, sampler, network client or second input runtime.
The game worker supplies its single runtime and consecutive local observations.
"""
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np

from .full_pvp_env import FullPVPBackend
from .frozen_model_opponent import ModelObservation, ModelDecision


SCHEMA = 'pvpbot2_frozen_full_policy_v1'
COMBAT_VIEW = 'frozen_opponent_combat_view_v1'
MODEL_STYLES = frozenset(('frozen_model', 'frame_coverage_v1', 'passive_retreat4_v1', 'mirror_breakaway_v1'))


def backend_options(metadata, root):
    """Export constructor values, resolving public files into portable values."""
    import inspect
    saved = metadata['manifest']
    args = saved['arguments']
    aliases = dict(control_period_s='control_period_seconds', max_gap_s='max_step_gap_seconds',
        action_window_lead_s='action_window_lead_seconds',
        light_action_window_lead_s='light_action_window_lead_seconds',
        action_confirmation_timeout_s='action_confirmation_timeout_seconds',
        roll_retap_gap_s='learner_roll_retap_gap_seconds')
    options = {}
    for name in inspect.signature(FullPVPBackend).parameters:
        key = aliases.get(name, name)
        if key in args:
            options[name] = deepcopy(args[key])
    for key in ('root', 'output', 'run_id', 'capture', 'seed', 'frozen_model_bundle'):
        options.pop(key, None)
    for key in ('animation_vocabulary', 'roll_timing_config'):
        options[key] = json_file(Path(root)/args[key]) if args.get(key) else None
    options['full_tactics_config'] = deepcopy(saved['full_tactics_configuration']['config'])
    # These are never started: the outer worker owns all opponent lifecycle.
    options['opponent_styles'] = ['pressure']
    return options


def json_file(path):
    import json
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def coverage_options(options):
    result = deepcopy(options)
    cfg = result['full_tactics_config']
    for key in ('heavy_tap_scope', 'curriculum_tactic_scope', 'skill_buff_refresh_gate_version',
                'guard_reset_option_version', 'guard_reset_exploration'):
        cfg.pop(key, None)
    # The script uses neither learned exploration nor the taught reset option.
    cfg.pop('punish_light_exploration', None)
    cfg.pop('free_stop_light_direction_version', None)
    result['movement_decision_seconds'] = .1
    result['sprint_decision_seconds'] = 1.4
    # Coverage scripts may deliberately roll/backstep between attacks. Their
    # own Dodge cancellation gate and confirmation still apply. The learner
    # and frozen policy retain their damage-window Roll gates unchanged.
    result['roll_timing_gate'] = False
    result['roll_attack_animation_gate'] = False
    result['direction_on_roll_window'] = False
    result['sprint_guarded_neutral_roll'] = False
    # Second-charge branch: 299 noop probe verified four actual 27032955
    # attacks after requests at phases .3667/.3833; unlike ordinary Dodge.
    cfg['charge_evade_windows']['27032510'] = [.35, .40]
    return result


class FullOpponentBackend:
    def __init__(self, root, output, manifest, *, policy=None, coverage=None, rule=None):
        options = manifest['backend_options']
        if coverage is not None:
            options = coverage_options(options)
        self.backend = FullPVPBackend(root, output, 'local_full_opponent', capture=False, **options)
        self.backend.full_tactic_manager.verify_evidence()
        if coverage is not None:
            from .frame_coverage_opponent import CoverageRollPrimitive
            self.backend.roll_primitive = CoverageRollPrimitive()
            self.backend.tactic_confirmation.roll_animation_ids |= frozenset((27000,27010,10027000,10027010))
        if coverage is None and self.backend.fixed_normalization() != manifest['normalization']:
            raise ValueError('full opponent observation/normalization differs from frozen source')
        self.actor = SimpleNamespace(manifest=manifest)
        self.policy, self.coverage, self.rule = policy, coverage, rule
        self.roll_primitive = self.backend.roll_primitive
        self.runtime = None
        self.round_id = None
        self.rng = np.random.default_rng(0)
        self.last_decision_at = None
        self.last_decision_sequence = None
        self.paired = None
        self.control_unavailable_seq = None
        self.period_s = float(manifest.get('decision_period_s', 1/30))
        if not 1/30-1e-9 <= self.period_s <= 1.:
            raise ValueError('invalid full opponent decision period')
        self.emit = lambda record: None
        # Never call the training backend's start/tick/refresh/close lifecycle.
        self.backend._poll_start_commit = lambda: None
        self.backend._remote_notice = lambda: None
        self.backend.emit = lambda event, **data: self.emit(dict(event=event, **data,
            opponent_private=True, exclude_from_policy_inputs=True))

    def bind(self, runtime, emit):
        self.runtime, self.emit = runtime, emit
        self.backend.local = SimpleNamespace(runtime=runtime, row=None)

    def reset(self, round_id, *, seed, identities, equipment):
        if round_id == self.round_id:
            raise ValueError('full opponent requires distinct round ID')
        self.round_id, self.identities = round_id, tuple(identities)
        self.control_unavailable_seq = None
        self.rng = np.random.default_rng(seed)
        if self.policy is not None:
            import torch
            torch.manual_seed(int(seed))
        b = self.backend
        b._clear_round_state()
        b.observer.reset('new_frozen_full_round')
        b.roll_primitive.clear('new_frozen_full_round')
        b.episode_id = round_id
        b.policy_version = self.actor.manifest['source']['policy_version']
        b.last_tactic = b.last_action_at = b.sample = None
        b.active, b.step_count = True, 0
        b.episode_stats = defaultdict(int)
        b.ledger.dead_latched = (False, False)
        b.ledger.first_death_at = None
        if self.actor.manifest.get('paired_sampling') and self.policy is not None and not self.rule and not self.coverage:
            from .paired_rollout import PeerBout
            self.paired = PeerBout(self)
        self.current = None
        self._worker_row = None
        self._combat_view_logged = False
        self.last_decision_at = None
        self.last_decision_sequence = None
        if self.coverage is not None:
            self.coverage.reset(seed=seed, round_id=round_id, emit=self.emit)
        if self.rule is not None:
            self.rule.reset(seed=seed, round_id=round_id, emit=self.emit)

    def observe(self, row, *, round_id, lifecycle, **unused):
        if self.runtime is None or round_id != self.round_id:
            raise ValueError('unbound full opponent/runtime round')
        if self.current is not None and row['read_ended'] <= self.current.sampled_at:
            raise ValueError('full opponent repeated/nonmonotone observation')
        b = self.backend
        state = row['input']
        available = bool(state['enabled'] and not lifecycle.maintenance_active
                         and not lifecycle.death_draining)
        self._worker_row = row
        view = row
        # The worker names the fighting phase "opponent". The shared actor
        # gates (sprint, facing, HeavyTap) all expect the local "combat" view.
        # Never change a sampler row shared with logging or lifecycle checks.
        # StressOpponent also uses the real movement and attack admission proofs.
        if (self.coverage is None and (self.rule is None or getattr(self.rule, 'use_combat_view', False))
                and row.get('mode') == 'opponent'):
            available = bool(available and state.get('control_owner') == 'policy'
                             and not state.get('fault_reason') and not state.get('maintenance_held')
                             and not row.get('external_gap') and not any(lifecycle.dead_latched)
                             and lifecycle.first_death_at is None)
            if available:
                if tuple(slot.get('local_id') for slot in row['slots']) != self.identities:
                    raise ValueError('frozen opponent actor identity changed')
                view = dict(row, mode='combat')
                if not self._combat_view_logged:
                    b.emit('frozen_opponent_combat_view', version=COMBAT_VIEW, round_id=round_id,
                           sequence=row['sequence'], worker_mode=row['mode'], policy_mode=view['mode'])
                    self._combat_view_logged = True
        b.local.row = view
        b._tail_active = bool(lifecycle.death_draining)
        b._learner_recovery = {} if lifecycle.maintenance_active else None
        if self.paired is None:
            b.ledger.dead_latched = lifecycle.dead_latched
            b.ledger.first_death_at = lifecycle.first_death_at
        b.current = b._frame(view)
        self.current = ModelObservation(round_id, row['sequence'], row['read_ended'],
            b.current.observation, available, lifecycle)
        if self.coverage is not None:
            self.coverage.observe(row, b.full_tactic_manager)
        if self.rule is not None:
            self.rule.observe(row, b.full_tactic_manager)
        return self.current

    def prepare(self, *, now, deterministic, blocked):
        b, obs = self.backend, self.current
        if obs is None or not 0 <= now-obs.sampled_at <= .075:
            raise ValueError('full opponent stale observation')
        if blocked or not obs.combat_available:
            self.control_unavailable_seq = obs.sequence
            return dict(skipped=True, reason='control_unavailable', release_required=True)
        # The outer sampler already owns the native 30 Hz clock. A second
        # elapsed-wall-time gate aliases normal sub-ms jitter into skipped
        # frames (33/66 ms). Only explicitly slower opponents are throttled.
        if self.period_s > 1/30+1e-6 and self.last_decision_at is not None:
            stride = round(self.period_s / (1/30))
            if (self.last_decision_sequence is not None
                    and abs(self.period_s - stride/30) < 1e-6):
                # The worker continues observing and releasing inputs at 30Hz.
                # For 100ms, decide on every third real sample; comparing two
                # jittered wall times otherwise aliases .0998s into .133s.
                # A missing sample never creates catch-up/replayed decisions.
                waiting = obs.sequence - self.last_decision_sequence < stride
            else:
                waiting = obs.sampled_at - self.last_decision_at < self.period_s-1e-4
            if waiting:
                option=getattr(b.full_tactic_manager,'guard_reset_option',None)
                if option is not None and option.prefix_due():
                    state=self.runtime.snapshot()
                    if not state['enabled'] or state.get('fault_reason'):
                        return dict(skipped=True,reason='control_unavailable',release_required=True)
                    # No policy/RNG draw on this frame. Execute the already
                    # accepted reset at its real Block gate, independently of
                    # the 100ms cadence for selecting new actions.
                    option.advance_accepted_prefix(time.perf_counter())
                return dict(skipped=True, reason='reaction_period', release_required=False)
        mask = b.action_masks()
        if self.coverage is not None:
            mask = self.coverage.action_mask(b, mask)
        if self.policy is not None and self.coverage is None:
            import torch
            with torch.no_grad():
                tensor = torch.as_tensor(obs.vector, device='cpu').reshape(1, -1)
                action, value, logp = self.policy(tensor, deterministic=deterministic,
                                                 action_masks=mask.reshape(1, -1))
            action = tuple(int(v) for v in action.cpu().numpy()[0])
            value, logp = float(value.item()), float(logp.item())
            if self.rule is not None:
                adjusted = self.rule.adjust(b, mask, action, now=obs.sampled_at)
                if adjusted != action:
                    action, value, logp = adjusted, 0., 0.  # Peer script override, never a learner sample.
        else:
            action = (self.rule or self.coverage).choose(b, mask, now=obs.sampled_at)
            value, logp = 0., 0.  # Script choice; never an on-policy learner row.
        sampled_at = time.perf_counter()
        b.record_policy_sample(action, logp, value, mask, b.policy_version, sampled_at)
        decision = ModelDecision(b.sample.action_id, obs, sampled_at, action, logp,
            tuple(bool(v) for v in mask), (), (), b.policy_version, True)
        self.last_decision_at = obs.sampled_at
        self.last_decision_sequence = obs.sequence
        return dict(decision=decision, request={'action_id':b.sample.action_id}, primitive=None,
                    cancelled=False, release_required=False, full_backend=self,
                    intent_prepared_at=time.perf_counter())

    def submit(self):
        b = self.backend
        row, state = b.local.row, self.runtime.snapshot()
        if (not state['enabled'] or state.get('fault_reason')
                or not 0 <= time.perf_counter()-row['read_ended'] <= .075):
            raise ValueError('full opponent control/freshness changed before submit')
        b.submit_sampled_action(b.sample.sampled_action)
        if self.paired is not None:
            self.paired.capture(self._worker_row, self.current.vector, b.sample)
        b.sample = None
        b.step_count += 1
