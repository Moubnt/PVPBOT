"""Three peer-only practice scripts. No learner state, actor, IPC or key I/O."""
from collections import Counter, deque
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import random
from zipfile import ZIP_STORED, ZipFile, ZipInfo

from .breakaway_opponent import BreakawayOpponent, ESCAPE_CONFIG, ROLL_BODIES, RUN_BODIES, STYLE
from .sprint_attack_gate import REVIEWED_SPRINT_LOCOMOTION_IDS
from .tactic_confirmation import _clock


# Delay applies to BOTH distance and animation. Current masks, own body and
# input ownership are still checked at the actual decision time.
LAG_FRAMES = {'retreat': (3, 6), 'intercept': (3, 5), 'probe': (4, 7)}
PROFILES = tuple(LAG_FRAMES)
CONFIGS = {p: dict(style=STYLE, version=f'mirror-coach-{p}-v1') for p in PROFILES}


def script_archive(config):
    """The existing six-field transfer contract transports a zip as model.zip."""
    identity = dict(rule=config, code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    kind='peer_rule_only', learner_data=False, policy_weights=False)
    stream = BytesIO()
    with ZipFile(stream, 'w', compression=ZIP_STORED) as z:
        info = ZipInfo('rule.json')
        info.create_system = 0
        z.writestr(info, json.dumps(identity, sort_keys=True).encode())
    return stream.getvalue()


def verify_archive(manifest, archive):
    config = manifest['rule_opponent']
    b = manifest['backend_options']
    payload = script_archive(config)
    digest = hashlib.sha256(payload).hexdigest()
    if (config not in CONFIGS.values() or manifest.get('script_only') is not True
            or manifest.get('learning') is not False or 'paired_sampling' in manifest
            or manifest['decision_period_s'] != 1/30 or b['movement_decision_seconds'] != 1/30
            or b['far_forward_direction_limit'] is not None or not b['sprint_attack_direction_gate']
            or not b['animation_action_contract'] or not b['roll_timing_gate']
            or not b['roll_attack_animation_gate'] or manifest['weights_sha256'] != digest
            or manifest['source'] != dict(kind='peer_rule_only', policy_version=config['version'],
                                          model_zip_sha256=digest)
            or archive.read_bytes() != payload):
        raise ValueError('invalid script-only mirror coach contract')
    return config


class MirrorCoach:
    """Use the worker's real legal-action masks and the opponent's delayed motion."""
    use_combat_view = True

    def __init__(self, config):
        if config not in CONFIGS.values():
            raise ValueError('unknown mirror coach')
        self.config = dict(config)
        self.profile = next(k for k, v in CONFIGS.items() if v == config)
        self.wall = BreakawayOpponent(ESCAPE_CONFIG)

    def reset(self, *, seed, round_id, emit):
        self.rng = random.Random(seed)
        self.round_id, self.emit = round_id, emit
        self.counts = Counter()
        self.wall.reset(seed=seed, round_id=round_id, emit=emit)
        self.history = deque(maxlen=18)
        self.lag = self.rng.randint(*LAG_FRAMES[self.profile]) / 30
        self.range = self.rng.uniform(3.04, 3.42)
        self.probe_range = self.rng.uniform(3.7, 4.02)
        self.cooldown = self.neutral_due = self.back_until = self.counter_until = 0.
        self.attack_until = self.press_until = self.probe_request = self.probe_at = 0.
        self.row = self.last_reason = self.body = self.probe_hp = None

    def observe(self, row, manager):
        self.row = row
        self.wall.observe(row, manager)
        now = row['read_ended']
        state = row['input']
        self.body = _clock(row['slots'][0], now)
        if (row.get('external_gap') or not state.get('enabled')
                or state.get('control_owner') != 'policy' or state.get('fault_reason')
                or state.get('maintenance_held') or not all(s.get('valid') for s in row['slots'])
                or self.history and now-self.history[-1]['read_ended'] > .075):
            self.history.clear()
            self.attack_until = self.counter_until = self.back_until = self.press_until = 0.
            self.probe_request = self.probe_at = 0.
            return
        self.history.append(row)
        # Require an actual attack animation before offering the follow-up.
        if self.probe_request and self.body and self.body['animation_id'] in (27032000, 27032010, 27032020):
            if now <= self.probe_request:
                self.probe_at = now
            self.probe_request = 0.

    def _read(self, backend, now):
        delay = now-self.lag+1e-8
        row = next((r for r in reversed(self.history) if r['read_ended'] <= delay), None)
        if row is None:
            return None
        t = row['read_ended']
        prior = next((r for r in reversed(self.history) if r['read_ended'] <= t-.13), None)
        gap = backend._distance(row)
        closing = prior is not None and backend._distance(prior)-gap > .17
        enemy = _clock(row['slots'][1], t)
        if not enemy or not math.isfinite(gap):
            return None
        body = enemy['animation_id']
        desc = backend.frames.describe(body)
        windows = desc.get('attack_windows') or ()
        phase = enemy['elapsed_s']
        state = 'unknown'
        if desc.get('bullet_spawn_windows'):
            state = 'threat'
        elif windows:
            state = 'recovery' if phase > max(w['end_seconds'] for w in windows) else 'threat'
        elif body in ROLL_BODIES:
            state = 'roll'
        elif body in REVIEWED_SPRINT_LOCOMOTION_IDS:
            state = 'moving'
        return t, gap, closing, state, body

    def _choose(self, backend, mask, now, seen):
        idle = next(i for i in range(9) if mask[i])
        wait = (idle, 0, 0)
        if not seen or not self.body:
            return wait, 'observe'
        if getattr(backend, '_roll_input_commitment', None) or self.body['animation_id'] in ROLL_BODIES:
            return wait, 'finish_dodge'
        t, gap, closing, state, body = seen
        running = 'space' in self.row['input']['held']
        moving = self.body['animation_id'] in REVIEWED_SPRINT_LOCOMOTION_IDS
        release = 2 if running and mask[11] else 0
        brake = (idle, release, 0)
        wall = self.wall

        def travel(preferred, run=False):
            direction = next((d for d in preferred if mask[d]), idle)
            if direction in (3, 6, 7):
                wall.last_retreat = (direction, now)
            sprint = int(bool(run and direction and mask[10] and not running and moving))
            return direction, sprint, 0

        def strike(reason):
            direction = wall._light_direction(backend, mask)
            if direction is None or not moving or now < self.cooldown:
                return brake, 'brake_for_' + reason
            # Do not convert an intended opening Light to a running attack.
            if direction != 0 and (running or self.body['animation_id'] in RUN_BODIES):
                return brake, 'brake_for_' + reason
            self.cooldown = now+self.rng.uniform(.42, .66)
            self.neutral_due = 0.
            if reason == 'offer_whiff':
                self.probe_request, self.probe_hp = now+.48, self.row['slots'][0]['hp']
            return (direction, 0, 2), reason

        threat = state == 'threat'
        if threat:
            self.attack_until = now+.48
            self.probe_at = self.press_until = 0.
        if (state == 'recovery' or (state == 'moving' and now < self.attack_until)):
            self.counter_until = max(self.counter_until, now+.23)
            self.attack_until = 0.
        if self.probe_at:
            if self.row['slots'][0]['hp'] < self.probe_hp:
                self.probe_at = 0.
            elif t >= self.probe_at+.39:
                self.press_until, self.probe_at = now+self.rng.uniform(.85, 1.45), 0.
        if now < wall.escape_until:
            sides = (2, 5, 4, 8) if wall.escape_turn == 1 else (4, 8, 2, 5)
            return travel(sides, True), 'exit_wall'
        if not moving:
            return wait, 'recover'
        if threat and gap < 3.23 and mask[13]:
            choices = (3, 6, 7, 2, 4) if self.rng.random() < .75 else (2, 4, 3)
            direction = next((d for d in choices if mask[d]), None)
            if direction:
                wall.last_retreat = (direction, now)
                return (direction, 0, 1), 'reactive_roll'
        if not threat and now < self.counter_until:
            if gap <= self.range+.08:
                action, reason = strike('punish')
                if action[2]:
                    self.counter_until = self.back_until = 0.
                return action, reason
            return travel((1, 5, 8), gap > 4.2), 'close_for_punish'
        if self.profile == 'intercept' and gap <= self.range+.12:
            if closing or body in RUN_BODIES or (threat and gap >= 3.2):
                return strike('intercept')
        if threat:
            if gap < 3.95:
                return travel((3, 6, 7), True), 'evade'
            return brake, 'wait_for_recovery'
        if self.profile == 'retreat':
            if now >= self.back_until and closing and gap <= self.range+.3:
                self.back_until = now+self.rng.uniform(.12, .25)
            if (gap < self.range-.29 or now < self.back_until) and gap < 3.98:
                return travel((3, 6, 7), True), 'bait'
        if self.profile == 'probe' and now < self.press_until:
            if gap > self.range-.14:
                return travel((1, 5, 8), True), 'press_unanswered'
            return strike('follow_unanswered')
        if state == 'roll' and gap < 4.1:
            return brake, 'wait_for_roll'
        target = self.probe_range if self.profile == 'probe' else self.range
        if gap > target+.18:
            self.neutral_due = 0.
            return travel((1, 5, 8), gap > 4.0), 'approach'
        if not self.neutral_due:
            windows = {'retreat': (.38, .86), 'intercept': (.08, .32), 'probe': (.16, .38)}
            self.neutral_due = now+self.rng.uniform(*windows[self.profile])
        if now < self.neutral_due:
            return brake, 'watch'
        if self.profile == 'probe' and not self.probe_at and gap >= 3.28:
            return strike('offer_whiff')
        return strike('take_initiative')

    def choose(self, backend, mask, *, now):
        row = self.row
        if (not row or not math.isfinite(now) or row['read_ended'] != now
                or row.get('external_gap') or not row['input'].get('enabled')
                or row['input'].get('control_owner') != 'policy'
                or row['input'].get('fault_reason') or not (mask[9] and mask[12])):
            raise ValueError('unavailable coach observation')
        seen = self._read(backend, now)
        action, reason = self._choose(backend, mask, now, seen)
        if not all(mask[k] for k in (action[0], 9+action[1], 12+action[2])):
            raise ValueError('coach action outside current masks')
        self.counts[reason] += 1
        if self.last_reason != reason or action[2]:
            self.emit(dict(event='coach_decision', version=self.config['version'],
                round_id=self.round_id, sequence=row['sequence'], observed_at=now,
                enemy_sample_at=seen[0] if seen else None, distance_m=seen[1] if seen else None,
                enemy_phase=seen[3] if seen else None, enemy_body=seen[4] if seen else None,
                action=action, reason=reason, opponent_private=True, learning=False,
                exclude_from_policy_inputs=True))
        self.last_reason = reason
        return action

    def snapshot(self):
        return dict(config=self.config, choices=dict(self.counts), learning=False,
                    reaction_delay_s=self.lag, script_only=True)
