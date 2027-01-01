"""Optional observed-damage preferences. Raw HP events are never changed.

Adjustments are emitted when the observed attack has settled, as delayed
rewards to standard PPO. No old transition is rewritten. Missing evidence
keeps the ordinary HP reward. The bounded history contains observations only.
"""
from collections import deque
from dataclasses import dataclass, field
import math

from .melee_hurt_scope import SHARED_HURT_LIFECYCLE_IDS

VERSION = 'observed_damage_preferences329_v1'
EPS = 1 / 60
MAX_DT = .075
GRACE = .25  # Same observation settlement bound as existing whiff accounting.


def validate(value):
    if value is None:
        return None
    keys = {'version', 'recovery_multiplier', 'roll_catch_multiplier', 'nonstagger_multiplier'}
    if not isinstance(value, dict) or set(value) != keys or value['version'] != VERSION:
        raise ValueError('unsupported observed damage preference contract')
    for name in keys - {'version'}:
        v = value[name]
        bounds = (1., 1.5) if name != 'nonstagger_multiplier' else (.5, 1.)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not bounds[0] <= v <= bounds[1]:
            raise ValueError('invalid damage preference multiplier: ' + name)
    return dict(value)


@dataclass
class Instance:
    serial: int
    animation: int
    start: float
    known_start: bool
    last_at: float
    last_phase: float
    speed: float
    ended: float | None = None
    clean: bool = True
    uncertain_end: bool = False


@dataclass
class Group:
    own: Instance
    hits: list = field(default_factory=list)
    born: float = 0.


class DamagePreferences:
    def __init__(self, configuration, frames):
        self.configuration = validate(configuration)
        self.frames = frames
        self.descriptions = {}
        self.history = deque(maxlen=256)
        self.current = [None, None]
        self.groups = {}
        self.serial = 0
        self.last_at = None
        self.unassigned_damage = deque(maxlen=256)
        self.uncertain_history_until = -math.inf

    def describe(self, aid):
        if aid not in self.descriptions:
            self.descriptions[aid] = self.frames.describe(aid)
        return self.descriptions[aid]

    @staticmethod
    def clock(frame, actor):
        from .trajectory import reliable_animation_clock, finite
        c = getattr(frame, actor + '_animation_clock')
        if (not reliable_animation_clock(c, frame.sampled_at, max_age_s=MAX_DT)
                or not finite(c.get('speed')) or c['speed'] <= 0):
            return None
        return c

    def observe(self, frame):
        if self.last_at == frame.sampled_at:
            return
        refs = []
        for i, actor in enumerate(('self', 'enemy')):
            c = self.clock(frame, actor)
            old = self.current[i]
            if c is None:
                if old:
                    old.ended = frame.sampled_at
                    old.uncertain_end = True
                self.current[i] = None
                refs.append(None)
                continue
            at, phase, speed, aid = c['sampled_at'], c['elapsed_s'], c['speed'], c['internal_id']
            same = (old is not None and aid == old.animation and 0 <= at-old.last_at <= MAX_DT
                    and abs(speed-old.speed) < 1e-4 and phase >= old.last_phase-EPS/4
                    and abs(phase-old.last_phase-(at-old.last_at)*speed) <= EPS*2)
            if not same:
                if old:
                    old.ended = at
                start = at-phase/speed
                known = bool(self.history and self.clock(self.history[-1][0], actor)
                             and self.history[-1][0].sampled_at <= start+EPS
                             and 0 < frame.sampled_at-self.history[-1][0].sampled_at <= MAX_DT)
                self.serial += 1
                old = Instance(self.serial, aid, start, known, at, phase, speed)
                self.current[i] = old
            old.last_at, old.last_phase = at, phase
            refs.append(old)
        self.history.append((frame, tuple(refs)))
        self.last_at = frame.sampled_at

    def source(self, event, who):
        actor = ('self', 'enemy')[who]
        for frame, refs in reversed(self.history):
            c = self.clock(frame, actor)
            if c and c['sampled_at'] <= event.interval_start:
                if event.interval_end-c['sampled_at'] > MAX_DT or refs[who] is None:
                    return None
                lo = c['elapsed_s'] + (event.interval_start-c['sampled_at'])*c['speed']
                hi = c['elapsed_s'] + (event.interval_end-c['sampled_at'])*c['speed']
                return refs[who], lo, hi, c
        return None

    def dodge(self, desc):
        starts = [w['start_seconds'] for c in desc.get('cancels', ()) if c['kind'] == 'Dodge'
                  for w in (c.get('regular'), c.get('light_equip_load')) if w is not None]
        # Earliest possible equipped-load window is the conservative bound.
        return min(starts) if starts and desc.get('cancels_known') else None

    def add_hit(self, event, config, now):
        own, enemy = self.source(event, 0), self.source(event, 1)
        base = event.amount/(event.max_hp if config.normalize_by_max_hp else 1.)*config.damage_dealt_weight
        item = dict(event_sequence=event.event_sequence, interval=[event.interval_start,event.interval_end],
                    damage_hp=event.amount, base_reward=base, category='ordinary', timing_reason='unknown',
                    stagger='unknown', adjustment=0.)
        if own is None:
            item['timing_reason'] = 'own_clock_missing'
            return item
        inst, lo, hi, _ = own
        desc = self.describe(inst.animation)
        # Only direct attacks with a witnessed active interval can associate
        # this HP edge. Delayed projectiles/critical/jump successors stay unknown.
        if not any(lo-EPS < w['end_seconds'] and hi+EPS >= w['start_seconds'] for w in desc.get('attack_windows', ())):
            item['timing_reason'] = 'own_direct_damage_window_unproven'
            return item
        group = self.groups.setdefault(inst.serial, Group(inst, born=now))
        item.update(own_instance=inst.serial, own_animation=inst.animation)
        hit = dict(audit=item, own=inst, enemy=None, at=event.interval_end, start=event.interval_start,
                   target_source=None)
        if enemy:
            target, elo, ehi, clock = enemy
            ed = self.describe(target.animation)
            hit['enemy'], hit['target_source'] = target, clock
            item.update(enemy_instance=target.serial, enemy_animation=target.animation, phase_interval=[elo,ehi])
            dodge = self.dodge(ed)
            item['dodge_cancel_s'] = dodge
            if dodge is not None and elo-EPS >= 0 and ehi+EPS < dodge:
                if 'Dodge' in ed.get('labels', ()) and not ed.get('attack_windows'):
                    item.update(category='roll_catch', timing_reason='before_dodge_cancel')
                elif ed.get('attack_windows') or ed.get('bullet_spawn_windows'):
                    item.update(category='recovery', timing_reason='before_dodge_cancel')
            else:
                item['timing_reason'] = 'outside_or_uncertain_dodge_bound'
        group.hits.append(hit)
        return None

    def stagger_evidence(self, hit):
        target = hit['enemy']
        if target is None or target.animation in SHARED_HURT_LIFECYCLE_IDS:
            return 'unknown'
        observed = []
        for frame, refs in self.history:
            if not hit['start']-EPS <= frame.sampled_at <= hit['at']+.1+EPS+MAX_DT:
                continue
            c = self.clock(frame, 'enemy')
            if c and hit['start']-EPS <= c['sampled_at'] <= hit['at']+.1+EPS:
                observed.append((c, refs[1]))
        if any(c['internal_id'] in SHARED_HURT_LIFECYCLE_IDS and c['sampled_at'] >= hit['start'] for c, _ in observed):
            return 'stagger'
        # A continuing, reliable same animation across the hit and 100ms
        # after it is positive evidence of no hurt interruption. A different
        # animation, death, missing clock or uncertain restart is NOT no-stagger.
        if (observed and observed[-1][0]['sampled_at'] >= hit['at']+.1
                and all(ref is target for _, ref in observed)
                and (target.ended is None or target.ended >= hit['at']+.1)):
            return 'no_stagger'
        return 'unknown'

    def advance(self, before, after, events, config, *, reliable, terminal=False):
        audit, adjustment = [], 0.
        continuous = (reliable and 0 < after.sampled_at-before.sampled_at <= MAX_DT
                      and not before.external_gap and not after.external_gap
                      and before.mode == after.mode == 'combat')
        if not continuous:
            for group in self.groups.values():
                for hit in group.hits:
                    audit.append({**hit['audit'], 'status':'unknown_interrupted', 'adjustment':0.})
            self.history.clear(); self.current = [None, None]; self.groups.clear(); self.last_at = None
            self.unassigned_damage.clear()
            self.uncertain_history_until = after.sampled_at+6.
            for e in events:
                if e.actor == 'enemy' and e.kind == 'damage' and e.scope == 'combat':
                    audit.append(dict(status='unknown_edge', damage_hp=e.amount, adjustment=0.))
            return adjustment, tuple(audit)
        self.observe(before); self.observe(after)
        for e in events:
            if e.kind != 'damage' or e.scope != 'combat':
                continue
            if e.actor == 'self':
                for _, refs in self.history:
                    inst = refs[1]
                    if inst and e.interval_end >= inst.start-EPS and (inst.ended is None or e.interval_start <= inst.ended+GRACE):
                        inst.clean = False
            elif e.actor == 'enemy':
                unknown = self.add_hit(e, config, after.sampled_at)
                if unknown:
                    audit.append({**unknown, 'status':'unknown_hit'})
                    if len(self.unassigned_damage) == self.unassigned_damage.maxlen:
                        self.uncertain_history_until = after.sampled_at+6.
                    self.unassigned_damage.append((e.interval_start,e.interval_end))
        while self.unassigned_damage and self.unassigned_damage[0][1] < after.sampled_at-8.:
            self.unassigned_damage.popleft()
        for key, group in list(self.groups.items()):
            for hit in group.hits:
                if hit['audit']['stagger'] == 'unknown':
                    hit['audit']['stagger'] = self.stagger_evidence(hit)
            own_done = group.own.ended is not None and after.sampled_at >= group.own.ended+GRACE
            targets_done = all(h['audit']['category'] != 'recovery' or h['enemy'] is not None
                               and h['enemy'].ended is not None and after.sampled_at >= h['enemy'].ended+GRACE for h in group.hits)
            ready = own_done and targets_done and not group.own.uncertain_end
            if not ready and not terminal and after.sampled_at-group.born < 6.:
                continue
            statuses = [h['audit']['stagger'] for h in group.hits]
            complete_damage = (group.own.known_start and after.sampled_at >= self.uncertain_history_until
                               and not any(hi >= group.own.start-EPS and lo <= (group.own.ended or after.sampled_at)+GRACE
                                           for lo,hi in self.unassigned_damage))
            reduced = ready and complete_damage and statuses and all(s == 'no_stagger' for s in statuses)
            for hit in group.hits:
                item, target = hit['audit'], hit['enemy']
                multiplier = self.configuration['nonstagger_multiplier'] if reduced else 1.
                bonus = 1.
                if (ready and item['category'] == 'recovery' and target.known_start
                        and target.clean and not target.uncertain_end):
                    bonus = self.configuration['recovery_multiplier']
                elif ready and item['category'] == 'roll_catch':
                    bonus = self.configuration['roll_catch_multiplier']
                delta = item['base_reward']*(multiplier*bonus-1.)
                adjustment += delta
                audit.append({**item, 'status':'settled' if ready else 'unknown_unsettled_boundary',
                              'enemy_start_observed':bool(target and target.known_start),
                              'enemy_attack_clean_through_settlement':bool(target and target.clean),
                              'tactical_multiplier':bonus, 'nonstagger_multiplier':multiplier,
                              'combined_multiplier':multiplier*bonus, 'adjustment':delta,
                              'whole_attack_damage_evidence_complete':bool(complete_damage),
                              'settled_at':after.sampled_at, 'own_attack_end':group.own.ended,
                              'enemy_animation_end':target.ended if target else None})
            del self.groups[key]
        return adjustment, tuple(audit)
