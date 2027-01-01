"""Frozen v1391 sparring actor with bounded, observable counter opportunities."""
from collections import Counter
import math

from pvpbot2.breakaway_opponent import BreakawayOpponent, ESCAPE_CONFIG, STYLE
from pvpbot2.sprint_attack_gate import conditional_sprint_attack_blocked

CONFIG = dict(style=STYLE, version='mirror-anchor-counter-v5')
BASE_SHA = 'd41bfd553d509ded5222634241637f05e6a44c396ac9d247cd8a7475cb1b42cb'
MAX_COUNTERS_PER_ROUND = 6


def counter_context(own, enemy, distance, frames):
    if not all(s.get('valid') and s.get('animation_clock_observed')
               and s.get('animation_clock_status')=='observed' for s in (own,enemy)):
        return None
    self_body=own['animation_internal_id']
    foe=enemy['animation_internal_id']
    phase=enemy['animation_elapsed_seconds']
    if not math.isfinite(distance) or not 2.2<=distance<=3.45 or foe not in (27032000,27032010):
        return None
    if self_body==27111 and .333-.001<=own['animation_elapsed_seconds']<=.483+.001 and .031<=phase<=.12:
        # Human rounds 1 and 4. Commit only if the real peer engine admits this R1.
        return 'backroll_against_observed_light'
    if foe!=27032000 or self_body not in (10000000,10020110,27111):
        return None
    if not .575<=phase<=.667:
        return None
    desc=frames.describe(foe)
    if (not desc.get('attack_windows') or desc.get('bullet_spawn_windows') or
            phase<=max(w['end_seconds'] for w in desc['attack_windows'])):
        return None
    # Human rounds 2 and 3. The next queued enemy attack may restart before contact.
    return 'after_observed_first_light'


class AnchorPressureOpponent:
    def __init__(self, config):
        if config!=CONFIG:raise ValueError('unsupported frozen anchor rule')
        self.config=dict(config)
        self.wall=BreakawayOpponent(ESCAPE_CONFIG)

    def reset(self,*,seed,round_id,emit):
        self.wall.reset(seed=seed,round_id=round_id,emit=emit)
        self.emit=emit
        self.round_id=round_id
        self.row=None
        self.previous=None
        self.instance=0
        self.last_counter_instance=-1
        self.counter_count=0
        self.choices=Counter()

    def observe(self,row,manager):
        self.row=row
        self.wall.observe(row,manager)
        foe=row['slots'][1]
        if not foe.get('animation_clock_observed') or row.get('external_gap'):
            self.previous=None
            return
        current=(foe['animation_internal_id'],foe['animation_elapsed_seconds'])
        if self.previous is None or self.previous[0]!=current[0] or self.previous[1]>current[1]+.025:
            self.instance+=1
        self.previous=current

    def adjust(self,backend,mask,base,*,now):
        own,enemy=self.row['slots'][:2]
        reason='frozen_v1391'
        action=base
        if self.wall.run_after_roll or now<self.wall.escape_until:
            action=self.wall.choose(backend,mask,now=now)
            reason='wall_escape'
        else:
            if base[0] in (3,6,7) and (base[2]==1 or base[1]==1 or
                    (base[1]==0 and 'space' in self.row['input']['held'])):
                self.wall.last_retreat=(base[0],now)
            if (base[2]==0 and base[1]==0 and mask[14] and mask[9] and self.previous and
                    self.row['input']['enabled'] and not self.row.get('external_gap') and
                    self.counter_count<MAX_COUNTERS_PER_ROUND and self.instance!=self.last_counter_instance):
                timing=backend._roll_timing_proof or {}
                projectiles=backend._remote_bullet_proof or {}
                proof=backend.full_tactic_manager.sprint_proof or {}
                exact_clock=(timing.get('source_at')==projectiles.get('source_at')==now and
                    all(0<=now-s['sample_ended']<=.075 for s in (own,enemy)))
                if (exact_clock and not projectiles.get('allowed') and not projectiles.get('target_windows')
                        and proof.get('sample_id')==backend.current.sample_id and not proof.get('attackblocked',True)
                        and not conditional_sprint_attack_blocked(proof,base[0],base[1])):
                    context=counter_context(own,enemy,backend._distance(self.row),backend.frames)
                    if context:
                        action=(base[0],base[1],2)
                        self.last_counter_instance=self.instance
                        self.counter_count+=1
                        reason=context
        self.choices[reason]+=1
        if reason!='frozen_v1391':
            self.emit(dict(event='anchor_counter_choice',version=CONFIG['version'],round_id=self.round_id,
                sequence=self.row['sequence'],at=now,reason=reason,base_action=base,action=action,
                source_distance_m=backend._distance(self.row),opponent_private=True,learning=False))
        return action

    def snapshot(self):
        return dict(config=self.config,choices=dict(self.choices),count=self.counter_count,
            max_counter_attempts=MAX_COUNTERS_PER_ROUND,wall=self.wall.snapshot(),learning=False)
