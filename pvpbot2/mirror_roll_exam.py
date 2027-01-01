"""Staged holdout peer. Imported only by an offline test until deliberately deployed."""
from collections import Counter
import hashlib
from io import BytesIO
import json
from pathlib import Path
import time
from zipfile import ZIP_STORED, ZipFile, ZipInfo

from pvpbot2 import mirror_coach
from pvpbot2.breakaway_opponent import STYLE, ROLL_BODIES
from pvpbot2.stress_opponent import StressOpponent
from pvpbot2.tactic_confirmation import _new_instance
from pvpbot2.sprint_attack_gate import REVIEWED_SPRINT_LOCOMOTION_IDS, REVIEWED_RUNNING_ANIMATION_IDS


EXAM = dict(style=STYLE, version='mirror-exam-backroll-mix-v1')
BACK, R1, R2_CHAIN, ROLL_LIGHT = 27111, 27032000, 27032010, 27032300
ROLL_TRIGGER = {R1, R2_CHAIN, 27032210, 27032200}
ATTACK = {R1, R2_CHAIN, 27032020, 27032030, 27032040, 27032050, 27032210,
          27032200, ROLL_LIGHT, 27032500, 27032510, 27032520, 27032530}


def archive_bytes():
    # No actor data in this transport archive. Bind both local script files.
    identity = dict(rule=EXAM, code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    common_sha256=hashlib.sha256(Path(mirror_coach.__file__).read_bytes()).hexdigest(),
                    kind='evaluation_only', learner_data=False, policy_weights=False)
    stream = BytesIO()
    with ZipFile(stream, 'w', compression=ZIP_STORED) as z:
        info = ZipInfo('rule.json')
        info.create_system = 0
        z.writestr(info, json.dumps(identity, sort_keys=True).encode())
    return stream.getvalue()


def load_exam(root, path, manifest, equipment, **kwargs):
    from pvpbot2.full_opponent_backend import FullOpponentBackend
    from pvpbot2.full_opponent_resources import FullOpponentResources
    raw = archive_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    b = manifest['backend_options']
    if (manifest.get('rule_opponent') != EXAM or manifest.get('script_only') is not True
            or manifest.get('evaluation_only') is not True or manifest.get('learning') is not False
            or 'paired_sampling' in manifest or manifest['decision_period_s'] != 1/30
            or b['movement_decision_seconds'] != 1/30 or b['far_forward_direction_limit'] is not None
            or not all(b[k] for k in ('sprint_attack_direction_gate', 'animation_action_contract',
                                      'roll_timing_gate', 'roll_attack_animation_gate'))
            or manifest['weights_sha256'] != digest or path.with_name('model.zip').read_bytes() != raw
            or manifest['source'] != dict(kind='evaluation_only', policy_version=EXAM['version'],
                                          model_zip_sha256=digest)):
        raise ValueError('unexpected holdout rule or mask contract')
    output = Path(root)/'runs/frozen_adapter_cache'/kwargs['manifest_sha256'][:16]
    adapter = FullOpponentBackend(root, output/'exam', manifest, rule=RollExam())
    if list(adapter.backend.action_space.nvec) != manifest['normalization']['action_dimensions']:
        raise ValueError('expected full peer tactic layout')
    kwargs['verification'].update(cpu_only=True, learning=False, shape_verified=True,
        normalization_verified=True, script_only=True, actor_loaded=False, evaluation_only=True,
        load_seconds=time.perf_counter()-kwargs['verification']['load_started_at'])
    resources = FullOpponentResources(adapter, equipment, **kwargs)
    resources.adapters = {STYLE:adapter}
    resources._public_metadata.update(full_policy_schema=manifest['schema'],
                                      decision_period_s=adapter.period_s, coverage_catalog={})
    return resources


class RollExam(mirror_coach.MirrorCoach):
    """Pose the same back roll, then draw once from the locally observable response."""
    def __init__(self):
        super().__init__(mirror_coach.CONFIGS['retreat'])
        self.config = dict(EXAM)

    def reset(self, *, seed, round_id, emit):
        super().reset(seed=seed, round_id=round_id, emit=emit)
        self.last_body = self.roll = self.request = None
        self.pause_until = self.roll_request_until = self.next_offer = 0.
        self.offer_distance = self.rng.uniform(2.4, 2.85)
        self.outcomes = Counter()

    def _emit(self, event, **fields):
        self.emit(dict(event=event, round_id=self.round_id, sequence=self.row['sequence'],
            observed_at=self.row['read_ended'], version=self.config['version'],
            learning=False, opponent_private=True, exclude_from_policy_inputs=True, **fields))

    def _result(self, status, actual=None):
        self._emit('exam_roll_result', status=status, actual=actual, **self.request)
        self.outcomes[self.request['intent']+'_'+status] += 1
        if status != 'requested':
            self.request = None

    def observe(self, row, manager):
        super().observe(row, manager)
        now = row['read_ended']
        if not self.history:
            if self.request:
                self._result('interrupted')
            self.last_body = self.roll = None
            self.pause_until = self.roll_request_until = self.next_offer = 0.
            return
        if not self.body:
            if self.request:
                self.request['clock_gap'] = True
            return
        body = self.body['animation_id']
        new = self.last_body is None or bool(_new_instance(self.last_body, self.body))
        self.last_body = self.body
        if self.request:
            if now-self.request['sent'] > .67:
                self._result('unresolved')
            elif new and body in ATTACK:
                if self.request['clock_gap']:
                    self._result('gap_before_attack', body)
                else:
                    self._result('confirmed' if body==self.request['expected'] else 'mismapped', body)
            elif row['slots'][0]['hp'] < self.request['hp']:
                self._result('interrupted', body)
        if new and body in ROLL_BODIES:
            self.roll = None
            if body == BACK:
                self.roll = dict(seq=row['sequence'], at=now, hp=row['slots'][0]['hp'],
                                 intent=None, ended=None, queued=now <= self.roll_request_until)
                self.outcomes['actual_backroll'] += 1
        if self.roll and body != BACK and self.roll['ended'] is None:
            self.roll['ended'] = now

    def _request(self, now, direction, expected):
        self.request = dict(roll_seq=self.roll['seq'], sent=now, intent=self.roll['intent'],
            expected=expected, source=self.body['animation_id'], hp=self.row['slots'][0]['hp'],
            phase=self.body['elapsed_s'], clock_gap=False)
        self._result('requested')
        self.roll = None
        self.next_offer = 0.
        return (direction, 0, 2), 'roll_light' if expected==ROLL_LIGHT else 'delayed_first'

    def _after_roll(self, backend, mask, now, seen, idle):
        roll = self.roll
        body = self.body['animation_id']
        phase = self.body['elapsed_s']
        holding = 'space' in self.row['input']['held']
        stay = (idle, 0, 0)
        if now-roll['at'] > 1.34 or self.row['slots'][0]['hp'] < roll['hp']:
            self.roll = None
            return stay, 'roll_interrupted_or_expired'
        if roll['intent'] is None:
            # Sample one branch on this roll. An unsuccessful request must
            # not win a second draw by waiting one sample. No current foe data.
            _, gap, _, state, enemy = seen
            if body == BACK and phase < .34:
                return (3 if mask[3] else idle, 0, 0), 'retain_backroll'
            likely_chain = enemy in (R1, R2_CHAIN)
            p = .68 if likely_chain and gap <= 4.1 else .46 if gap <= 4.3 else .14
            draw = self.rng.random()
            roll['intent'] = 'rolling' if draw < p else 'first' if draw < p+(1-p)*.55 else 'hold'
            roll['delay'] = self.rng.uniform(.07, .18)
            self.outcomes['selected_'+roll['intent']] += 1
            self._emit('exam_roll_choice', roll_seq=roll['seq'], intent=roll['intent'],
                rolling_probability=p, enemy_sample_at=seen[0], enemy_body=enemy, enemy_state=state,
                gap_m=gap, roll_requested=roll['queued'])
        if body == BACK:
            if roll['intent'] == 'rolling' and phase <= 22/30 and not holding:
                for direction in (3, 0):
                    if StressOpponent._light_allowed(backend, mask, direction):
                        return self._request(now, direction, ROLL_LIGHT)
            return (3 if mask[3] and roll['intent']=='rolling' else idle, 0, 0), 'finish_backroll'
        if roll['intent'] == 'hold':
            self.roll = None
            self.pause_until = now+self.rng.uniform(.17,.35)
            self.outcomes['held_after_roll'] += 1
            return stay, 'deliberate_hold'
        if roll['intent'] == 'rolling':
            self.roll = None
            self.outcomes['missed_roll_window'] += 1
            return stay, 'missed_roll_window'
        if (body in REVIEWED_SPRINT_LOCOMOTION_IDS and body not in REVIEWED_RUNNING_ANIMATION_IDS
                and now-roll['ended'] >= roll['delay'] and not holding and seen[1] <= 3.58
                and StressOpponent._light_allowed(backend,mask,0)):
            return self._request(now, 0, R1)
        if seen[1] > 3.58 and mask[1] and now-roll['ended'] < .29:
            return (1, 0, 0), 'advance_for_first'
        return (idle, 2 if holding and mask[11] else 0, 0), 'wait_for_first'

    def _choose(self, backend, mask, now, seen):
        idle = next(d for d in range(9) if mask[d])
        stay = (idle, 0, 0)
        if not seen or self.body is None:
            return stay, 'observe'
        if getattr(backend, '_roll_input_commitment', None):
            return stay, 'retain_committed_heading'
        if self.request:
            return stay, 'await_mapping'
        if self.roll:
            return self._after_roll(backend,mask,now,seen,idle)
        if self.body['animation_id'] not in REVIEWED_SPRINT_LOCOMOTION_IDS:
            return stay, 'recover'
        if now < self.pause_until or now < self.roll_request_until:
            return stay, 'hold'
        _, gap, _, state, enemy = seen
        if now < self.wall.escape_until:
            side = next((d for d in (2,4,5,8) if mask[d]), idle)
            return (side,0,0), 'exit_wall'
        if state=='threat' and enemy in ROLL_TRIGGER and gap <= 3.8 and mask[13] and mask[3]:
            self.wall.last_retreat = (3,now)
            self.roll_request_until = now+.40
            self.next_offer = 0.
            return (3,0,1), 'backroll_on_observed_thrust'
        holding = 'space' in self.row['input']['held']
        if gap > self.offer_distance and mask[1]:
            self.next_offer = 0.
            return (1, int(bool(gap>4.1 and not holding and mask[10])),0), 'enter_threat_range'
        if not self.next_offer:
            self.next_offer = now+self.rng.uniform(.47, 1.11)
        if now >= self.next_offer and state=='moving' and not holding:
            if StressOpponent._light_allowed(backend,mask,0):
                self.next_offer = 0.
                return (0,0,2), 'invite_retaliation'
        return (idle, 2 if holding and mask[11] else 0, 0), 'offer_opening'

    def snapshot(self):
        return dict(super().snapshot(), outcomes=dict(self.outcomes), evaluation_only=True)
