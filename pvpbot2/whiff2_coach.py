"""Local, script-only spacing partner. Peer-only, no controller or model access."""
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
from zipfile import ZipFile, ZipInfo

from pvpbot2 import mirror_coach as base
from pvpbot2 import practice_coach as v2
from pvpbot2.tactic_confirmation import _clock

WHIFF = dict(style=base.STYLE,version='mirror-coach-whiff-v2')
R1, ROLL_LIGHT = 27032000, 27032300
THRUSTS=frozenset(range(R1,R1+60,10))
HURT=frozenset((5000,5001,5002,5100,5101,5102,5204))
ARM_SKILL=884040000


def script_archive(config):
    if config != WHIFF:
        raise ValueError('unsupported whiff partner')
    data=dict(rule=config, learner_data=False, policy_weights=False, kind='peer_rule_only',
              code=[hashlib.sha256(Path(f).read_bytes()).hexdigest()
                    for f in (__file__,v2.__file__,base.__file__)])
    stream=BytesIO()
    with ZipFile(stream,'w') as z:
        header=ZipInfo('rule.json')
        header.create_system=0
        z.writestr(header,json.dumps(data,sort_keys=True).encode())
    return stream.getvalue()


def verify_archive(manifest,path):
    config=manifest['rule_opponent']
    data=script_archive(config)
    digest=hashlib.sha256(data).hexdigest()
    opts=manifest['backend_options']
    if (manifest.get('script_only') is not True or manifest.get('learning') is not False
            or 'paired_sampling' in manifest or manifest.get('evaluation_only')
            or manifest['decision_period_s']!=1/30 or opts['movement_decision_seconds']!=1/30
            or opts['far_forward_direction_limit'] is not None or manifest['weights_sha256']!=digest
            or not all(opts[k] for k in ('sprint_attack_direction_gate','animation_action_contract',
                                         'roll_timing_gate','roll_attack_animation_gate'))
            or manifest['source']!=dict(kind='peer_rule_only',policy_version=config['version'],
                                         model_zip_sha256=digest) or path.read_bytes()!=data):
        raise ValueError('invalid whiff partner')
    return config


class MirrorCoach(v2.MirrorCoach):
    """Wait at the tip, move first, try an ordinary light before recovery is visible."""
    def __init__(self,config):
        if config!=WHIFF:
            raise ValueError('unknown partner')
        super().__init__(v2.CONFIGS['retreat'])
        self.config=dict(config)

    def reset(self,**kwargs):
        super().reset(**kwargs)
        self.arrive=self.idle_until=0.
        self.opening=self.rng.uniform(3.18,3.45)
        self.counter=self.rng.uniform(3.78,3.97)
        self.dwell=self.rng.uniform(.064,.154)
        self.next_exit=0.
        self.retreat_dir=3
        self.request=None
        self.after_poke_until=0.

    def _receipt(self,status,actual=None):
        self.emit(dict(event='whiff_light_mapping',round_id=self.round_id,version=self.config['version'],
            sequence=self.row['sequence'],request=self.request,actual=actual,status=status,
            opponent_private=True,learning=False,exclude_from_policy_inputs=True))

    def observe(self,row,manager):
        super().observe(row,manager)
        if not self.history or not self.body:
            if self.request:
                self._receipt('unknown')
            self.request=None
            self.arrive=self.next_exit=self.idle_until=self.after_poke_until=0.
            return
        if self.request:
            body=self.body['animation_id']
            age=row['read_ended']-self.request['t']
            if age>.42:
                self._receipt('unresolved')
            elif body in THRUSTS or body in (ROLL_LIGHT,27032200,27032210):
                expected=ROLL_LIGHT if self.request['origin'] in base.ROLL_BODIES else R1
                self._receipt('confirmed' if body==expected else 'mismapped',body)
                if body in (R1,ROLL_LIGHT):
                    self.after_poke_until=row['read_ended']+self.rng.uniform(.69,.81)
            elif body!=self.request['origin'] and (body in HURT or body in base.ROLL_BODIES):
                self._receipt('interrupted',body)
            else:
                return
            self.request=None

    def _choose(self,backend,mask,now,seen):
        idle=next(d for d in range(9) if mask[d])
        wait=(idle,0,0)
        if not seen or not self.body:
            return wait,'observe'
        if getattr(backend,'_roll_input_commitment',None) or now<self.dodge_until:
            return wait,'dodge_commitment'
        t,past,closing,state,foe=seen
        # Only our own coordinates are current. Correcting our own movement
        # matters when we ran half a metre during the reaction delay.
        prior=next(r for r in reversed(self.history) if r['read_ended']==t)
        enemy=prior['slots'][1]
        clock=_clock(enemy,t)
        own=self.row['slots'][0]
        x,z=own['position_x'],own['position_z']
        dx,dz=x-enemy['position_x'],z-enemy['position_z']
        gap=math.hypot(dx,dz)
        if not math.isfinite(gap) or not clock:
            return wait,'unknown'
        phase=clock['elapsed_s']
        current=self.body['animation_id']
        mobile=current in base.REVIEWED_SPRINT_LOCOMOTION_IDS
        held='space' in self.row['input']['held']
        # Use a conservative wall check on the reviewed arena. At a wall we
        # can still pull towards the centre if the foe is further outside.
        outward=(abs(x)>7.35 and x*dx>0) or (abs(z+8)>7.35 and (z+8)*dz>0)
        if self.wall.escape_until>now:
            self.next_exit=now+.42
            self.wall.escape_until=0.
        blocked=outward or self.next_exit>now
        side=self.side
        cross=(1,5,8,side,6-side)
        rolling=current in base.ROLL_BODIES
        own_phase=self.body['elapsed_s']

        def move(ds,reason,run=False):
            d=next((i for i in ds if mask[i]),idle)
            if d in (3,6,7):
                self.wall.last_retreat=(d,now)
            return (d,int(bool(run and mobile and d and not held and mask[10])),0),reason

        def dodge(reason):
            if not mask[13]:return None
            ds=cross if blocked else (side,3,6-side,7,6)
            d=next((i for i in ds if mask[i]),None)
            if d is None:return None
            self.dodge_until=now+.21
            self.arrive=self.idle_until=0.
            return (d,0,1),reason

        def strike(reason):
            if self.request or now<self.strike_until or not mask[14]:return None
            if not (mobile or rolling or current in HURT):return None
            # Neutral + Keep + Light must be legal in the actual sprint proof,
            # including the stop-light exception. A forward substitute while
            # holding Space would be a running attack.
            if self.wall._light_direction(backend,mask)!=0:
                return wait,'brake_for_'+reason
            self.request=dict(t=now,sequence=self.row['sequence'],enemy_sample_at=t,
                              foe=foe,phase=phase,origin=current,reason=reason,
                              gap_m=gap,past_gap_m=past,source_held=held,own_phase=own_phase,
                              expected=ROLL_LIGHT if rolling else R1)
            self._receipt('requested')
            self.arrive=self.idle_until=0.
            self.strike_until=now+.40
            self.retreat_dir=self.rng.choice((3,3,3,6,7))
            return (0,0,2),reason

        def retreat(reason):
            if blocked:
                return move((5,8,side,6-side,1),'exit_edge',True)
            return move((self.retreat_dir,3,6,7),reason,True)

        if self.request:
            return wait,'check_light'
        # w00 showed a long tail on the roll body (up to 1.83 s), but the
        # actual light mask can open around .63 s. Do not wait for body end.
        # No future action is known. The opponent is still seen with delay.
        if rolling:
            self.after_poke_until=0.
            if own_phase<.53 or (own_phase<.67 and not mask[14]):
                return wait,'finish_roll'
            if gap<=3.56 and state!='roll':
                attempt=strike('reply_from_roll')
                if attempt and attempt[0][2]:return attempt
            if gap>3.56 and foe==R1 and phase<=.37 and gap<=4.15:
                # Move out of the roll and invite the jab to fall short.
                return retreat('roll_tip_step')
            if gap>3.56:
                return move((1,5,8),'roll_rejoin')
            if blocked:return move((5,8,side,6-side),'roll_wall_turn')
            if own_phase>.71 and state=='threat':
                ev=dodge('avoid_after_roll')
                if ev:return ev
            return move((side,6-side,3),'roll_exit')
        # Do not chain the jab. Move as soon as legal, even if the attack
        # body hasn't transitioned to a walking animation yet.
        if current in (R1,ROLL_LIGHT) and self.after_poke_until>now and own_phase>=.35:
            if state=='threat' and gap<2.55:
                ev=dodge('escape_poke')
                if ev:return ev
            if gap<3.91:return retreat('post_light_pull')
            return wait,'hold_pocket'
        if self.strike_until>now:
            return wait,'check_light'
        if not mobile:
            if current in HURT:
                self.after_poke_until=0.
                if gap<3.37 and state!='roll' and (state!='threat' or phase>=.17):
                    attempt=strike('cancel_reply')
                    if attempt and attempt[0][2]:return attempt
            if state=='threat' and gap<3.46:
                ev=dodge('defend_cancel')
                if ev:return ev
            if current in HURT or current in (10022100,10022101,10022200):
                if gap<3.55:return retreat('unlock_stance')
                return move((1,5,8),'exit_brake')
            return wait,'recover'

        if state=='roll':
            self.arrive=self.idle_until=0.
            # Speculative response to a late roll. Do not claim we saw a rolling attack.
            if foe!=27111 and .455<=phase<=.72 and 2.72<=gap<=3.56 and not blocked:
                attempt=strike('read_roll_end')
                if attempt:return attempt
            if gap<3.28:
                return retreat('pull_from_roll')
            if gap>4.28:
                return move((1,5,8),'track_roll',True)
            return wait,'watch_roll'

        if state=='threat':
            self.arrive=self.idle_until=0.
            if foe==ARM_SKILL and phase<.35 and gap<=3.79:
                attempt=strike('punish_setup')
                if attempt:return attempt
            # The incoming first light advances through its active window.
            # The historical player started their reply during the wind-up.
            if foe in (R1,ROLL_LIGHT):
                first=foe==R1
                target=self.counter if first else 3.34
                last=.192 if first else .10
                stop=4.15 if first else 3.74
                if phase<=last and target<=gap<=stop:
                    attempt=strike('pull_light' if first else 'pull_roll_light')
                    if attempt:return attempt
                if gap<target and phase<=last and not blocked:
                    if gap>=(2.76 if first else 2.96):
                        return retreat('extend_pull')
                if gap>stop:return wait,'outside_reply'
            elif foe in THRUSTS and gap<=3.50 and phase>.21:
                attempt=strike('answer_chain')
                if attempt:return attempt
            if gap<4.3:
                ev=dodge('dodge_unsafe')
                if ev:return ev
            if gap<3.8:return retreat('avoid_uncovered')
            return wait,'wait_threat'

        if self.after_poke_until>now and gap<3.8:
            return retreat('post_light_pull')
        if state=='recovery' and gap<3.62:
            attempt=strike('tail_response')
            if attempt:return attempt
        # Do not loop back and forth at the threshold if both actors wait.
        # A short real jab at close range invites an actual return. Preserve
        # the timer when briefly leaving the pocket, but not after a dodge.
        if gap>4.65 or state not in ('moving','recovery'):
            self.idle_until=0.
        elif not self.idle_until:
            self.idle_until=now+self.rng.uniform(.84,1.17)
        if self.idle_until and now>=self.idle_until and gap<=3.42:
            attempt=strike('probe_after_standoff')
            if attempt:return attempt
        if gap>self.opening+.24:
            self.arrive=0.
            return move((1,5,8),'approach',gap>4.0)
        if not self.arrive:
            self.arrive=now
        # Micro-retreat when pressed, and disengage after a poke to invite
        # an immediate return instead of committing to a second light.
        if (foe in base.RUN_BODIES and 2.83<=gap<=3.42 and not blocked
                and now-self.arrive<.14):
            return retreat('bait_return')
        if now-self.arrive>=self.dwell and gap<3.58:
            attempt=strike('probe_first')
            if attempt:return attempt
        if gap<self.opening-.28 or (closing and gap<self.opening+.09):
            if not blocked:return retreat('bait_return')
            if gap<2.68:return move((5,8,side,6-side),'cross_at_wall',True)
        if now-self.arrive>=self.dwell:
            return move((1,5,8),'tighten_probe')
        return wait,'invite'
