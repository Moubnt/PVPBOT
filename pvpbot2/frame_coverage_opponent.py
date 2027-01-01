"""Finite move plans selected through the shared live action masks.

Plans and future choices are private opponent data. Coverage counts observed
animation instances, independently of key submission and successful damage.
"""
from collections import Counter
from copy import deepcopy
import math

import numpy as np

from .sprint_attack_gate import conditional_sprint_attack_blocked
from .tactic_confirmation import _clock, _new_instance
from .roll_primitive import FixedForwardRollPrimitive
from dataclasses import replace


class CoverageRollPrimitive(FixedForwardRollPrimitive):
    """The script's explicit neutral Space is a backstep, never a learner action."""
    def resolve(self, direction, tactic, *, now, neutral_roll_direction=None):
        if direction == 0 and tactic == 1:
            self.clear('coverage_neutral_backstep')
            result = super().resolve(1, tactic, now=now)
            return replace(result, raw_direction=0, direction=0, source='coverage_neutral_backstep')
        return super().resolve(direction, tactic, now=now, neutral_roll_direction=neutral_roll_direction)


def current_thrust_catalog(frames, *, exclude_empty_fp=False):
    """Current verified two-hand small-thrust setup; not a weapon census."""
    plans = [dict(name='light_chain', kind='chain', targets=list(range(27032000,27032051,10))),
        dict(name='running_light', kind='run', tactic=2, targets=[27032200]),
        dict(name='running_heavy', kind='run', tactic=3, targets=[27032210]),
        dict(name='rolling_light', kind='roll', tactic=2, targets=[27032300]),
        dict(name='crouching_light', kind='crouch', tactic=2, targets=[27032310]),
        dict(name='backstep_light', kind='backstep', tactic=2, targets=[27032400]),
        dict(name='heavy_release_chain', kind='heavy_chain', targets=[27032505,27032515]),
        dict(name='charged_heavy_chain', kind='charge_chain', targets=[27032500,27032510]),
        dict(name='early_charge_release', kind='charge_release', release_phase_s=.30, targets=[27032505]),
        dict(name='late_charge_release', kind='charge_release', release_phase_s=.65, targets=[27032505]),
        dict(name='charge_feint_first', kind='feint', targets=[27032950]),
        dict(name='charge_feint_second', kind='feint_second', targets=[27032955]),
        dict(name='guard_counter', kind='guard_counter', targets=[27032700]),
        dict(name='jumping_light', kind='jump', tactic=2, direction=1, run=True,
             targets=[27033030,27033040,27033050,27033060,27033070]),
        dict(name='jumping_heavy', kind='jump', tactic=3, direction=1, run=True,
             targets=[27033230,27033240,27033250,27033260,27033270]),
        dict(name='flame_spear', kind='skill', targets=[884040000,884040001,884040005,884040006])]
    for tactic, label, base in ((2, 'light', 27033000), (3, 'heavy', 27033200)):
        for direction, label2 in ((0, 'standing'), (1, 'walking')):
            plans.append(dict(name=f'{label2}_jumping_{label}', kind='jump', tactic=tactic,
                direction=direction, run=False, targets=[base+30,base+40,base+60,base+70]))
    if exclude_empty_fp:
        for plan in plans:
            plan['targets']=[i for i in plan['targets'] if i not in (884040005,884040006)]
    ids = sorted({i for p in plans for i in p['targets']})
    descriptions = {str(i):dict(name=frames.describe(i).get('name'),
        attack_windows=frames.describe(i)['attack_windows'],
        bullet_spawn_windows=frames.describe(i)['bullet_spawn_windows']) for i in ids}
    return dict(schema='current_thrust_coverage_v1', grip='verified_current_twohand_f27',
        plans=plans, animation_catalog=descriptions,
        excluded_by_user_FP_rule=[884040005,884040006] if exclude_empty_fp else [],
        conditional_not_ordinary_attack_plans=dict(critical=[27031700,27031710,27031719],
            reason='critical geometry requires separate context; not claimed covered'),
        variant_note='Air/hang/landing and Skill variants counted separately when observed; no key-only credit')


class FrameCoverageOpponent:
    def __init__(self, catalog, learning_policy=None):
        self.catalog = deepcopy(catalog)
        self.plans = self.catalog['plans']
        self.learning_policy = deepcopy(learning_policy)
        if learning_policy is not None:
            from .coverage_learning import validate_policy
            validate_policy(learning_policy,[p['name'] for p in self.plans])
        self.seen = Counter()
        self.active_windows = Counter()
        self.attempts = Counter()
        self.completed = Counter()
        self.failed = Counter()
        self.previous = None
        self.rng = np.random.default_rng(0)

    def reset(self, *, seed, round_id, emit):
        self.rng, self.round_id, self.emit = np.random.default_rng(seed), round_id, emit
        self.previous = None
        self.instance = 0
        self.active_seen = set()
        self.plan = None
        self.stage = 0
        self.last_submitted = None
        self.prepared = False
        self.started_at = None
        self.plan_seen = set()
        self.idle_until = 0.
        self.row = self.manager = None
        self.position_choice = None
        self.positioning_done = True

    def snapshot(self):
        return dict(seen=dict(self.seen), active_windows=dict(self.active_windows),
            plan_attempts=dict(self.attempts), completed=dict(self.completed), failed=dict(self.failed),
            missing_animation_ids=[int(i) for i in self.catalog['animation_catalog'] if not self.seen[int(i)]],
            observed_is_not_damage=True, key_only_is_not_coverage=True,
            learning_policy_version=None if self.learning_policy is None else self.learning_policy['version'],
            coverage_rng_state=deepcopy(self.rng.bit_generator.state),
            active_plan=None if self.plan is None else self.plan['name'],stage=self.stage,
            recovery='new round with recorded seed; interrupted combat is not spliced')

    def action_mask(self, backend, mask):
        """No new coverage request based on an unknown cancellation window."""
        result=mask.copy()
        manager=backend.full_tactic_manager
        free=manager.effective_slot.get('animation_internal_id') in manager.idle_ids
        if not free:
            from .full_tactic_contract import TACTICS, RELEASE_TACTICS
            for index,name in enumerate(TACTICS):
                if index==0 or index in RELEASE_TACTICS:continue
                gate=manager.gates['actions'][name]
                result[12+index] &= gate['status'] not in ('unknown','source_unreliable')
        return result

    def observe(self, row, manager):
        self.row, self.manager = row, manager
        own = row['slots'][0]
        clock = _clock(own, row['read_ended'])
        if clock is None:
            return
        if self.previous is None or _new_instance(self.previous, clock):
            self.instance += 1
            self.active_seen.clear()
            identifier = clock['animation_id']
            if self.plan is not None and identifier in manager.tracker.hurt_ids:
                # An interrupted jump/roll/first Heavy cannot remain the
                # preparation for its follow-up. Actual coverage is retained;
                # the shared hurt clock now determines the next legal input.
                self.stage = 0
                if self.plan['kind'] == 'feint_second':
                    self.plan_seen.discard(27032505)
                self.emit(dict(event='coverage_preparation_interrupted', plan=self.plan['name'],
                    animation_id=identifier, source_at=row['read_ended'],
                    actual_animation_coverage_retained=True))
            if str(identifier) in self.catalog['animation_catalog']:
                self.seen[identifier] += 1
                self.plan_seen.add(identifier)
                self.emit(dict(event='coverage_animation_observed', round_id=self.round_id,
                    animation_id=identifier, instance=self.instance, source_at=row['read_ended'],
                    phase_s=clock['elapsed_s'], plan=None if self.plan is None else self.plan['name'],
                    counts_as_attempt=True, damage_not_required=True))
        identifier = clock['animation_id']
        desc = self.catalog['animation_catalog'].get(str(identifier))
        if desc and identifier not in self.active_seen:
            windows = desc['attack_windows'] + desc['bullet_spawn_windows']
            if any(clock['elapsed_s'] >= w['start_seconds'] for w in windows):
                self.active_seen.add(identifier)
                self.active_windows[identifier] += 1
                self.emit(dict(event='coverage_attack_phase_observed', animation_id=identifier,
                               instance=self.instance, source_at=row['read_ended']))
        self.previous = clock

    def _finish(self, reason):
        if self.plan is None:
            return
        hit = set(self.plan['targets']) & self.plan_seen
        if hit:self.completed[self.plan['name']] += 1
        else:self.failed[self.plan['name']] += 1
        self.emit(dict(event='coverage_plan_finished', name=self.plan['name'], reason=reason,
            observed_targets=sorted(hit), no_animation=not bool(hit), source_at=self.row['read_ended']))
        self.plan = None
        self.idle_until = self.row['read_ended'] + float(self.rng.uniform(.10, .35))

    def _choose_plan(self, now):
        # Rotate least-attempted plans first. Impossible plans cannot starve
        # every other move; their explicit missing animation remains visible.
        minimum=min(self.attempts[p['name']] for p in self.plans)
        candidates=[p for p in self.plans if self.attempts[p['name']]==minimum]
        self.plan = candidates[int(self.rng.integers(len(candidates)))]
        self.attempts[self.plan['name']] += 1
        self.stage, self.plan_seen = 0, set()
        self.prepared = False
        self.started_at = now
        if self.plan.get('approach_profile')=='thrust_human_1220':
            # A private exercise, not an input to the learner. The contact
            # distance is the observed starting point, never a hit label.
            jump=self.plan['kind']=='jump'
            self.setup_distance=float(self.rng.uniform(8.,9.6) if jump else self.rng.uniform(9.,12.))
            self.launch_distance=float(self.rng.uniform(5.7,7.7))
            if self.plan['name']=='running_heavy':
                # Frozen assessment only. Match the human approach rather
                # than using the first running animation while still receding.
                self.launch_distance=float(self.rng.uniform(4.8,6.4))
            self.side_step=int(self.rng.choice([6,7]))
            self.setup_complete=False
            self.closing_since=None
            self.last_distance=None
        self.emit(dict(event='coverage_plan_started', name=self.plan['name'], targets=self.plan['targets'],
                       source_at=now, private_future=True))
        if self.learning_policy is not None:
            from .coverage_learning import sample
            # Row distance uses the same observable geometry as the backend.
            distance=self.current_distance
            self.position_choice=sample(self.learning_policy,self.plan['name'],distance,self.rng)
            self.positioning_done=self.position_choice['variant']==0
            self.emit(dict(event='coverage_learning_choice',round_id=self.round_id,
                plan=self.plan['name'],source_at=now,**self.position_choice,
                private_future=True,learner_input=False))

    def choose(self, backend, mask, *, now):
        m, row = self.manager, self.row
        if len(mask)==28 and mask[27]:
            # A flask opportunity can open while the movement cadence still
            # binds the previous direction. Do not invent a neutral sample.
            if not (mask[0] and mask[9]):
                direction=int(np.flatnonzero(mask[:9])[0])
                sprint=int(np.flatnonzero(mask[9:12])[0])
                self.emit(dict(event='coverage_resource_wait',direction=direction,sprint=sprint,
                               source_at=now,reason='await_neutral_movement_for_flask'))
                return direction,sprint,0
            self.emit(dict(event='coverage_resource_choice',tactic=15,source_at=now,
                           reason='low_FP_neutral_blue_flask'))
            return (0,0,15)
        own = m.effective_slot
        identifier = own.get('animation_internal_id')
        phase = own.get('animation_elapsed_seconds') or 0.
        held = set(row['input'].get('held', ()))
        free = identifier in m.idle_ids
        self.current_distance=backend._distance(row)
        if self.plan is not None and now-self.started_at > 8.:
            self._finish('bounded_plan_timeout')
        if self.plan is None and free and now >= self.idle_until:
            self._choose_plan(now)
        if self.plan and self.plan.get('approach_profile')=='thrust_human_1220' and free and not self.stage:
            # An immediate forward jump at point blank generally overshoots.
            # Alternate backward and diagonal sprints, with a bounded setup.
            elapsed=now-self.started_at
            if not self.setup_complete:
                self.setup_complete=self.current_distance>=self.setup_distance or elapsed>=2.4
            if not self.setup_complete:
                direction=3 if elapsed<1.15 else self.side_step
                if not mask[direction]:
                    direction=int(np.flatnonzero(mask[:9])[0])
                sprint=1 if mask[10] else int(np.flatnonzero(mask[9:12])[0])
                return direction,sprint,0
            if self.plan['kind']=='jump' or self.plan['name']=='running_heavy':
                if self.closing_since is None:
                    self.closing_since=now
                closing=self.last_distance is not None and self.current_distance<self.last_distance-.03
                self.last_distance=self.current_distance
                if ((self.current_distance>self.launch_distance or not closing or now-self.closing_since<.16)
                        and now-self.closing_since<1.65 and mask[1]):
                    return 1,(1 if mask[10] else int(np.flatnonzero(mask[9:12])[0])),0
        if self.learning_policy is not None and self.plan is not None and not self.positioning_done:
            variant=self.position_choice['variant']
            arrived=(self.current_distance<=self.learning_policy['approach_m'] if variant==1
                     else self.current_distance>=self.learning_policy['withdraw_m'])
            self.positioning_done=arrived or now-self.started_at>=self.learning_policy['setup_seconds']
            if not self.positioning_done and free:
                # Mask-constrained preparation only; does not change any move
                # cancellation or execution window. Variant zero is old script.
                preferred=(1,2,8) if variant==1 else (5,4,6)
                direction=next((d for d in preferred if mask[d]),0)
                if not mask[direction]:direction=int(np.flatnonzero(mask[:9])[0])
                sprint=1 if direction and mask[10] else int(np.flatnonzero(mask[9:12])[0])
                return direction,sprint,0
        direction, sprint, tactic = 0, 0, 0
        p = self.plan
        if p is None:
            direction = int(self.rng.choice([0,1,3,5,8]))
            sprint = 1 if direction else 0
        else:
            kind = p['kind']
            observed = set(p['targets']) & self.plan_seen
            if kind == 'chain':
                tactic = 2
                if p['targets'][-1] in observed:self._finish('last_chain_animation_observed')
            elif kind == 'heavy_chain':
                tactic = 3
                if p['targets'][-1] in observed:self._finish('second_heavy_observed')
            elif kind == 'charge_chain':
                if 'heavy' not in held:tactic=4
                elif identifier in m.charge_ids and identifier in self.active_seen:
                    tactic=5
                    if identifier==p['targets'][-1]:self._finish('second_charge_active')
            elif kind in ('charge_release','feint','feint_second'):
                target_charge = 27032510 if kind == 'feint_second' else 27032500
                if kind == 'feint_second' and not self.stage:
                    if 27032505 in self.plan_seen:self.stage=1
                    else:tactic=3
                else:
                    if 'heavy' not in held:tactic=4
                    elif identifier==target_charge:
                        if kind.startswith('feint'):tactic=14
                        elif phase >= p['release_phase_s']:tactic=5
                if observed:self._finish('requested_branch_observed')
            elif kind == 'run':
                direction, sprint = 1, 1
                if identifier==10020210:tactic=p['tactic']
                if observed:self._finish('running_attack_observed')
            elif kind == 'jump':
                direction = p.get('direction', 1)
                sprint = 1 if p.get('run', True) else 2
                ready = (identifier==10020210 if p.get('run', True) else
                         'space' not in held and identifier!=10020210)
                if free and not self.stage and ready:tactic=12
                if 10202000 <= (identifier or 0) <= 10202030:
                    self.stage=1;tactic=p['tactic']
                if observed:self._finish('jump_attack_observed')
            elif kind == 'roll':
                direction = 1
                if not self.stage:
                    tactic=1
                    if identifier in (27110,27111,27112,27113):self.stage=1
                else:tactic=2
                if observed:self._finish('rolling_attack_observed')
            elif kind == 'backstep':
                # Explicit neutral-space script primitive, not the learner's
                # default neutral Roll-to-forward mapping.
                if not self.stage:
                    tactic=1
                    if identifier in (27000,27010,10027000,10027010):self.stage=1
                else:tactic=2
                if observed:self._finish('backstep_attack_observed')
            elif kind == 'crouch':
                sprint=2
                if identifier in (10390000,10390001,10390300,10390301,10390500):tactic=2
                elif not self.stage:tactic=13
                if observed:self._finish('crouch_attack_observed')
            elif kind == 'guard_counter':
                if 'guard' not in held:tactic=10
                if identifier == 10019200:tactic=3
                if observed:self._finish('guard_counter_observed')
            elif kind == 'skill':
                tactic=6
                if observed:self._finish('skill_attack_observed')
            # A standing charge with leftover running Space automatically
            # branches to a feint; entering it from a running pose produces a
            # running Heavy instead. Prepare the real key/pose state first.
            # SprintRelease still waits for the shared hold-dwell mask.
            standing = kind in ('chain','heavy_chain','charge_chain','charge_release',
                                'feint','feint_second','backstep','guard_counter','skill')
            if standing:
                direction, sprint = 0, 2
                if not self.prepared:
                    self.prepared = bool('space' not in held and
                        identifier != 10020210 and mask[0] and free)
                    if not self.prepared:tactic=0
        # Release obsolete persistent holds without manufacturing a new attack.
        if self.plan is None:
            tactic=0
            for key, release in (('heavy',5),('skill',8),('guard',11)):
                if key in held and mask[12+release]:tactic=release;break
        if not mask[direction]:
            direction = int(np.flatnonzero(mask[:9])[0])
        if not mask[9+sprint]:
            sprint = int(np.flatnonzero(mask[9:12])[0])
        if tactic in (2,3,4) and conditional_sprint_attack_blocked(m.sprint_proof, direction, sprint):
            tactic=0
        if not mask[12+tactic]:tactic=0
        if tactic and p is not None:
            self.emit(dict(event='coverage_input_attempt', plan=p['name'], source_animation=identifier,
                source_phase_s=phase, source_held_keys=sorted(held), source_at=row['read_ended'],
                action=[direction,sprint,tactic], actual_mask=mask.tolist(),
                gate=deepcopy(m.gates['actions'].get(('none','roll','light','heavy_tap','heavy_hold',
                    'heavy_release','skill_tap','skill_hold','skill_release','guard_tap','guard_hold',
                    'guard_release','jump','crouch','charge_evade')[tactic])), counts_as_coverage=False))
        return direction,sprint,tactic
