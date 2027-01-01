"""Frozen peer-only stress scripts. No device, learner, input or timing loop."""
from collections import Counter
import math
import random

from pvpbot2.breakaway_opponent import BreakawayOpponent, ESCAPE_CONFIG as WALL, ROLL_BODIES, STYLE
from pvpbot2.guard_reset_option import INTENT_VERSION
from pvpbot2.sprint_attack_gate import conditional_sprint_attack_blocked
from pvpbot2.tactic_confirmation import _clock, _new_instance

RESET_CONFIG = dict(style=STYLE, version='mirror-stationary-reset-v1')
ESCAPE_CONFIG = dict(style=STYLE, version='mirror-escape-rolling-light-v1')
ROLL_LIGHT_PROBABILITY = .12
LIGHT_ONE = 27032000


def validate_stress(manifest):
    """Reject incompatible bundles before the peer takes ownership."""
    cfg = manifest['rule_opponent']
    b = manifest['backend_options']
    tactics = b['full_tactics_config']
    if (cfg not in (RESET_CONFIG, ESCAPE_CONFIG) or manifest.get('learning') is not False
            or manifest.get('paired_sampling') or abs(manifest['decision_period_s']-1/30) > 1e-8
            or b.get('far_forward_direction_limit') is not None
            or not b['animation_action_contract'] or not b['sprint_attack_direction_gate']):
        raise ValueError('incompatible stress opponent bundle')
    if cfg == RESET_CONFIG:
        if (tactics.get('guard_reset_option_version') != INTENT_VERSION
                or not tactics.get('sampled_guard_reset_version')
                or tactics.get('curriculum_tactic_scope') != 'small_thrust_core_combat_v1'):
            raise ValueError('stationary reset needs the verified once-per-attack option')
    elif b['roll_attack_animation_gate'] or b['roll_timing_gate']:
        raise ValueError('escape peer needs its own freely timed dodge windows')


class StressOpponent:
    use_combat_view = True

    def __init__(self, config):
        if config not in (RESET_CONFIG, ESCAPE_CONFIG):
            raise ValueError('unsupported stress script')
        self.config = dict(config)
        self.wall = BreakawayOpponent(WALL) if config == ESCAPE_CONFIG else None

    def reset(self, *, seed, round_id, emit):
        self.emit, self.round_id = emit, round_id
        self.rng = random.Random(seed)
        self.counts = Counter()
        self.row = self.clock = self.previous = self.last_reason = None
        self.drawn = False
        self.next_roll = -math.inf
        self.side = 2 if self.rng.randrange(2) else 4
        if self.wall:
            self.wall.reset(seed=seed, round_id=round_id, emit=emit)

    def observe(self, row, manager):
        self.row = row
        self.clock = _clock(row['slots'][0], row['read_ended'])
        if self.wall:
            self.wall.observe(row, manager)
            # A/B changes and a clock hole cannot produce an extra draw.
            if self.clock is not None:
                if self.previous is None or _new_instance(self.previous, self.clock):
                    self.drawn = False
                self.previous = self.clock

    @staticmethod
    def _light_allowed(backend, mask, direction):
        proof = backend.full_tactic_manager.sprint_proof or {}
        return (mask[14] and mask[direction] and mask[9]
                and proof.get('sample_id') == backend.current.sample_id
                and not proof.get('attackblocked', True)
                and not conditional_sprint_attack_blocked(proof, direction, 0))

    def _stationary(self, backend, mask, body, held):
        option = backend.full_tactic_manager.guard_reset_option
        if not option or not option.deferred_intent:
            raise ValueError('missing peer reset executor')
        # Only the accepted executor may impose W + Space + Guard. Keep its
        # restricted mask through the prefix, scheduled Light and receipt.
        direction = 0 if mask[0] else backend.cadence.direction
        if option.active:
            if option.active.get('guard_dispatched'):
                if mask[14]:
                    if not self._light_allowed(backend, mask, 1) or not option.light_source():
                        raise ValueError('reset light lost its sampled source')
                    return (1, 0, 2), 'reset_first'
                return (1, 0, 0), 'maintain_reset'
            return (direction, 0, 0), 'await_block'
        if 'guard' in held and mask[23]:
            return (direction, 0, 11), 'release_guard'
        if body == LIGHT_ONE and mask[22] and option.entry()['allowed']:
            return (direction, 0, 10), 'accept_reset'
        # No Light continuation on an attack body. If interrupted, restart
        # from idle or a verified hit-stun recovery without moving.
        if body in (10000000, 5000, 5001, 5002) and self._light_allowed(backend, mask, 0):
            return (0, 0, 2), 'start_first'
        return (direction, 2 if 'space' in held and mask[11] else 0, 0), 'hold_position'

    def _escape(self, backend, mask, body, held, distance, now):
        wall = self.wall
        if now < wall.escape_until:
            order = (6, 2, 7, 4) if wall.escape_turn == 1 else (7, 4, 6, 2)
            order = tuple(d for d in order if d != wall.blocked_direction)
        elif distance >= 6.:
            # Run across the line of sight at long range to retain lock.
            order = (self.side, 6-self.side, 6, 7)
        else:
            order = (3, 6, 7, self.side, 6-self.side)
        direction = next((d for d in order if mask[d]), 0)
        if not direction:
            direction = next(d for d in (0,3,6,7,2,4) if mask[d])
        if getattr(backend, '_roll_input_commitment', None):
            return (direction, 0, 0), 'retain_roll_direction'
        if body in ROLL_BODIES:
            # A fresh choice at the first admitted Light window of a real
            # roll. Do not start sprinting into a running Light on this body.
            if (not self.drawn and 'space' not in held
                    and self.clock['elapsed_s'] <= 22/30
                    and self._light_allowed(backend, mask, direction)):
                self.drawn = True
                self.counts['roll_light_trials'] += 1
                if self.rng.random() < ROLL_LIGHT_PROBABILITY:
                    return (direction, 0, 2), 'roll_light'
                return (direction, 0, 0), 'decline_roll_light'
            return (direction, 0, 0), 'finish_roll'
        if not direction or body is None:
            return (direction, 0, 0), 'await_direction_or_clock'
        wall.last_retreat = (direction, now)
        if mask[13] and now >= self.next_roll and distance < 6.:
            self.next_roll = now + self.rng.uniform(1.05, 1.65)
            return (direction, 0, 1), 'escape_roll'
        if 'space' not in held and mask[10]:
            return (direction, 1, 0), 'sprint'
        return (direction, 0, 0), 'continue_escape'

    def choose(self, backend, mask, *, now):
        row = self.row
        if (row is None or not math.isfinite(now) or row['read_ended'] != now
                or row.get('external_gap') or not row['input'].get('enabled')
                or row['input'].get('control_owner') != 'policy'
                or row['input'].get('fault_reason') or not mask[9]):
            raise ValueError('unavailable stress observation')
        distance = backend._distance(row)
        if not math.isfinite(distance):
            raise ValueError('invalid stress distance')
        body = self.clock['animation_id'] if self.clock is not None else None
        held = set(row['input']['held'])
        if self.wall:
            action, reason = self._escape(backend, mask, body, held, distance, now)
        else:
            action, reason = self._stationary(backend, mask, body, held)
        if not all(mask[k] for k in (action[0], 9+action[1], 12+action[2])):
            raise ValueError('stress script mask mismatch')
        self.counts[reason] += 1
        if action[2] or self.last_reason != reason:
            self.emit(dict(event='stress_decision', version=self.config['version'],
                round_id=self.round_id, sequence=row['sequence'], observed_at=now,
                action=action, reason=reason, source=body, distance_m=distance,
                opponent_private=True, learning=False, exclude_from_policy_inputs=True))
        self.last_reason = reason
        return action

    def snapshot(self):
        return dict(config=self.config, choices=dict(self.counts), learning=False,
                    roll_light_probability=ROLL_LIGHT_PROBABILITY if self.wall else None)
