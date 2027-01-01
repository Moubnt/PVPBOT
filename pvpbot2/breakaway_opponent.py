"""Peer-only sparring rule. Retreat through admitted dodge or sprint requests."""
from collections import Counter
import math

STYLE='mirror_breakaway_v1'
VERSION='mirror-breakaway-roll-sprint-v1'
CONFIG=dict(style=STYLE,version=VERSION)
WALL_CONFIG=dict(style=STYLE,version='mirror-breakaway-wall-turn-v2')
ESCAPE_CONFIG=dict(style=STYLE,version='mirror-breakaway-wall-run-v3')
PRESSURE_CONFIG=dict(style=STYLE,version='mirror-recovery-pressure-v4')
RUN_BODIES={10020210,2020210}
ROLL_BODIES={27110,27111,27112,27113}


class BreakawayOpponent:
    def __init__(self,config):
        if config not in (CONFIG,WALL_CONFIG,ESCAPE_CONFIG,PRESSURE_CONFIG):raise ValueError('unknown breakaway rule')
        self.config=dict(config)

    def reset(self,*,seed,round_id,emit):
        import random
        self.rng=random.Random(seed)
        self.round_id=round_id
        self.emit=emit
        self.counts=Counter()
        self.run_since=None
        self.run_until=0.
        self.next_probe=0.
        self.run_cooldown=0.
        self.row=None
        self.motion_start=None
        self.escape_until=0.
        self.escape_turn=0
        self.blocked_direction=None
        self.last_retreat=None
        self.previous_roll=None
        self.turn_request=None
        self.run_after_roll=None
        self.run_confirmed_at=None

    def observe(self,row,manager):
        self.row=row
        if self.config==CONFIG:
            return
        own=row['slots'][0]
        body=own.get('animation_internal_id')
        now=row['read_ended']
        x,z=own.get('position_x'),own.get('position_z')
        if self.config in (ESCAPE_CONFIG,PRESSURE_CONFIG):
            phase=own.get('animation_elapsed_seconds')
            reliable=(own.get('valid') and own.get('animation_clock_observed') and not row.get('external_gap'))
            rolling=reliable and body in ROLL_BODIES and isinstance(phase,(float,int))
            if not reliable:
                self.turn_request=self.run_after_roll=self.previous_roll=self.motion_start=None
                return
            if rolling and self.turn_request:
                direction,request_at=self.turn_request
                if (0<=now-request_at<=.55 and (not self.previous_roll or self.previous_roll[0]!=body
                                                 or self.previous_roll[1]>phase+.05)):
                    self.run_after_roll=(direction,now+2.6)
                    self.turn_request=None
            self.previous_roll=(body,phase) if rolling else None
            # In the real arena the last part of a free roll barely moves.
            if body in ROLL_BODIES and (not rolling or not .08<=phase<=.62):
                self.motion_start=None
                return
        if (not self.last_retreat or not own.get('valid') or row.get('external_gap')
                or not own.get('animation_clock_observed') or body not in RUN_BODIES|ROLL_BODIES
                or not all(isinstance(p,(float,int)) and math.isfinite(p) for p in (x,z))):
            self.motion_start=None
            return
        direction,issued=self.last_retreat
        if now-issued>1.15:
            self.motion_start=None
            return
        start=self.motion_start
        if start is None or start[0:2]!=(body,direction) or now-start[2]>.40:
            self.motion_start=(body,direction,now,x,z)
        elif now-start[2]>=.24:
            moved=math.hypot(x-start[3],z-start[4])
            self.motion_start=None
            if moved<.23:
                # Detect obstructed travel using the moving character, even if
                # the other player's movement is changing the separation.
                self.escape_turn=1 if direction in (7,4) else 2 if direction in (6,2) else self.rng.choice((1,2))
                self.blocked_direction=direction
                self.run_after_roll=self.turn_request=None
                self.escape_until=now+3.
                self.last_retreat=None
                self.emit(dict(event='retreat_travel_obstructed',direction=direction,
                               displacement=moved,body=body,at=now,round_id=self.round_id))

    def _pressure_phase(self,backend,description,now):
        timing=backend._roll_timing_proof or {}
        bullet=backend._remote_bullet_proof or {}
        clock=timing.get('enemy_clock') or {}
        if (timing.get('source_at')!=now or bullet.get('source_at')!=now
                or self.row.get('external_gap') or not clock or not description.get('animation_known')
                or clock.get('animation_id')!=self.row['slots'][1].get('animation_internal_id')):
            return 'unknown'
        if (bullet.get('allowed') or (bullet.get('active_until_at') or 0)>now
                or timing.get('target_bullet_windows') or description['bullet_spawn_windows']):
            # Emitted effects can survive their source animation. Do not
            # treat projectile-bearing attacks as safe melee recovery.
            return 'threat'
        attacks=description['attack_windows']
        if timing.get('target_attack_windows'):
            return 'threat'
        if attacks:
            return 'recovery' if clock['phase_s']>max(w['end_seconds'] for w in attacks) else 'threat'
        if clock['animation_id'] in RUN_BODIES|{10000000,10020110,10020111,10020112}:
            return 'locomotion'
        return 'unknown'

    def _light_direction(self,backend,mask):
        from .sprint_attack_gate import conditional_sprint_attack_blocked
        # Marginal R1 legality does not guarantee that the requested
        # direction and Keep are legal with it. Reuse the executor's proof.
        if not (mask[14] and mask[9]):return None
        proof=backend.full_tactic_manager.sprint_proof or {}
        if proof.get('sample_id')!=backend.current.sample_id:return None
        for direction in (0,1,5,8,2,4,3,6,7):
            if not mask[direction]:continue
            if direction==0 and backend._punish_light_source is not None:return direction
            if not proof['attackblocked'] and not conditional_sprint_attack_blocked(proof,direction,0):
                return direction
        return None

    def choose(self,backend,mask,*,now):
        row=self.row
        own,enemy=row['slots'][:2]
        distance=backend._distance(row)
        if not math.isfinite(distance):raise ValueError('invalid breakaway distance')
        held=set(row['input']['held'])
        idle=0 if mask[0] else next(d for d in range(9) if mask[d])
        escaping=self.config!=CONFIG and now<self.escape_until
        directions=((6,2,7,4) if self.escape_turn==1 else (7,4,6,2)) if escaping else (3,6,7)
        back=next((d for d in directions if mask[d] and (not escaping or d!=self.blocked_direction)),None)
        forward=next((d for d in (1,5,8) if mask[d]),idle)
        sprinting='space' in held
        clock=(enemy.get('animation_clock_observed') and enemy.get('animation_internal_id') is not None)
        description=backend.frames.describe(enemy['animation_internal_id']) if clock else {}
        windows=description.get('attack_windows',[])
        phase=enemy.get('animation_elapsed_seconds')
        recovery=bool(windows and isinstance(phase,(float,int)) and phase>max(w['end_seconds'] for w in windows))
        pressure=self.config==PRESSURE_CONFIG and not escaping and not self.run_after_roll
        observed_phase=self._pressure_phase(backend,description,now) if pressure else None
        light_direction=(self._light_direction(backend,mask) if pressure and distance<=3.4
                         and observed_phase in ('recovery','locomotion') else None)
        action=(idle,0,0); reason='wait'
        if self.run_after_roll and now>self.run_after_roll[1]:
            self.run_after_roll=None
        if self.run_after_roll:
            direction=self.run_after_roll[0]
            # Finish the actual diagonal roll, then lock in a short escape
            # sprint before returning to normal threat/probe arbitration.
            if self.previous_roll is not None:
                reason='finish_changed_roll'
            elif self.run_since is None and mask[direction] and mask[10] and not sprinting:
                action=(direction,1,0);reason='begin_retreat_sprint'
                self.run_since=now;self.run_confirmed_at=None
            elif self.run_since is not None and mask[direction] and (sprinting or now-self.run_since<.16):
                if own.get('animation_clock_observed') and own['animation_internal_id'] in RUN_BODIES:
                    if self.run_confirmed_at is None:self.run_confirmed_at=now
                until=self.run_since+.75 if self.run_confirmed_at is None else self.run_confirmed_at+.38
                if now<until:
                    action=(direction,0,0);reason='keep_retreat_sprint'
                else:
                    action=(idle,2 if mask[11] else 0,0);reason='end_sprint'
                    self.run_since=self.run_after_roll=None;self.run_cooldown=now+.7
            elif sprinting and self.run_since is None:
                action=(idle,2 if mask[11] else 0,0);reason='clear_sprint'
            elif self.run_since is not None:
                self.run_since=self.run_after_roll=None
        elif pressure and not escaping and observed_phase=='recovery' and light_direction is not None:
            action=(light_direction,0,2);reason='counter'
            self.next_probe=now+self.rng.uniform(1.3,2.0)
            self.run_since=None
        elif back is not None and distance<3.6 and mask[13]:
            action=(back,0,1); reason='threat_back_roll'
            if self.config in (ESCAPE_CONFIG,PRESSURE_CONFIG) and escaping:
                self.turn_request=(back,now)
            self.run_since=None
            self.run_cooldown=now+.35
        elif self.run_since is not None:
            run_seen=own.get('animation_clock_observed') and own['animation_internal_id'] in RUN_BODIES
            if (back is not None and sprinting and now<self.run_until and distance<5
                    and (not pressure or escaping or observed_phase=='threat')
                    and (run_seen or now-self.run_since<.65)):
                action=(back,0,0);reason='keep_retreat_sprint'
            else:
                action=(idle,2 if mask[11] else 0,0);reason='end_sprint'
                self.run_since=None;self.run_cooldown=now+1.0
        elif sprinting:
            action=(idle,2 if mask[11] else 0,0);reason='clear_sprint'
        elif (distance<=3.4 and mask[14] and (recovery or now>=self.next_probe)
              and (not pressure or light_direction is not None)):
            action=(light_direction if pressure else idle,0,2);reason='counter' if recovery else 'single_probe'
            self.next_probe=now+self.rng.uniform(1.3,2.0)
        elif ((2.0<distance<4.1 or (escaping and distance<4.1)) and back is not None and mask[10] and now>=self.run_cooldown
              and (not pressure or escaping or observed_phase=='threat')):
            action=(back,1,0);reason='begin_retreat_sprint'
            self.run_since=now;self.run_until=now+self.rng.uniform(.7,1.1)
        elif distance>3.3:
            action=(forward,0,0);reason='close_to_probe'
        if not all(mask[i] for i in (action[0],9+action[1],12+action[2])):raise ValueError('breakaway mask mismatch')
        self.counts[reason]+=1
        if reason in ('threat_back_roll','begin_retreat_sprint','keep_retreat_sprint'):
            self.last_retreat=(action[0],now)
        self.emit(dict(event='breakaway_decision',version=self.config['version'],round_id=self.round_id,observed_at=now,
                       distance_m=distance,action=action,reason=reason,obstructed_escape=escaping,
                       learning=False,exclude_from_policy_inputs=True,
                       **({'pressure_phase':observed_phase,'legal_counter_direction':light_direction}
                          if pressure else {})))
        return action

    def snapshot(self):
        return dict(config=self.config,choices=dict(self.counts),learning=False)
