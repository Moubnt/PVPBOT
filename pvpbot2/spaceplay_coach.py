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

SPACEPLAY = dict(style=base.STYLE,version='mirror-coach-spaceplay-v1')
R1, ROLL_LIGHT = 27032000, 27032300


def script_archive(config):
    if config != SPACEPLAY:
        raise ValueError('unsupported spaceplay partner')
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
        raise ValueError('invalid spaceplay partner')
    return config


HURT=frozenset((5000,5001,5002,5100,5101,5102,5204))
BRAKE=frozenset((10022100,10022101,10022200,10026030))
STABS=frozenset(range(R1,R1+60,10)) | {ROLL_LIGHT,27032200,27032210}


class MirrorCoach(v2.MirrorCoach):
    """Offer a short neutral turn, then advance unless the other player acts first."""

    def __init__(self,config):
        if config!=SPACEPLAY:
            raise ValueError('unknown spaceplay partner')
        # Only the standard observation, masks, RNG and private diagnostics
        # are reused. The retreat policy is never invoked.
        super().__init__(v2.CONFIGS['retreat'])
        self.config=dict(config)

    def reset(self,**kwargs):
        super().reset(**kwargs)
        # 5 or 6 samples at nominal 30 Hz. Keep margin for scheduler jitter.
        self.lag=self.rng.uniform(.151,.162) if self.rng.random()<.53 else self.rng.uniform(.173,.190)
        self.request=None
        self.exit_until=0.
        self._new_turn()

    def _new_turn(self):
        """Draw once per turn. The threat detector cannot see future input."""
        self.entered=None
        self.range=self.rng.uniform(4.31,4.76)
        self.dwell=self.rng.uniform(.63,1.18)
        self.tip=self.rng.uniform(3.06,3.42)
        self.side=self.rng.choice((2,4))
        self.juke=self.rng.choice(('still','still','still','circle','circle','pull'))
        self.juke_end=self.rng.uniform(.105,.175)
        self.read=self.rng.choice(('meet','meet','meet','retreat','circle'))
        self.break_until=0.
        self.break_used=False
        self.reply_until=0.
        self.reopen_until=None

    def _receipt(self,status,actual=None):
        self.emit(dict(event='spaceplay_light_mapping',round_id=self.round_id,
            version=self.config['version'],sequence=self.row['sequence'],request=self.request,
            actual=actual,status=status,opponent_private=True,learning=False,
            exclude_from_policy_inputs=True))

    def observe(self,row,manager):
        super().observe(row,manager)
        if not self.history or not self.body or row.get('missed_slots'):
            self.history.clear()
            if self.request:
                self._receipt('unknown')
            self.request=None
            self.entered=None
            self.reopen_until=None
            self.reply_until=self.break_until=self.exit_until=0.
            self.strike_until=self.dodge_until=0.
            return
        if not self.request:
            return
        body=self.body['animation_id']
        if row['read_ended']-self.request['t']>.44:
            self._receipt('unresolved')
        elif body in STABS:
            self._receipt('confirmed' if body==self.request['expected'] else 'mismapped',body)
        elif body!=self.request['origin'] and (body in HURT or body in base.ROLL_BODIES):
            self._receipt('interrupted',body)
        else:
            return
        self.request=None

    def _choose(self,backend,mask,now,seen):
        zero=next(d for d in range(9) if mask[d])
        wait=(zero,0,0)
        if not seen or not self.body:
            return wait,'observe'
        if getattr(backend,'_roll_input_commitment',None) or now<self.dodge_until:
            return wait,'dodge_commitment'

        # All foe decisions use the same delayed frame (or an older one).
        # Our own position, availability and action masks are local to now.
        t,past,_,state,foe=seen
        old=next(q for q in reversed(self.history) if q['read_ended']==t)
        remote=old['slots'][1]
        stamp=_clock(remote,t)
        if not stamp or now-t>.25:
            return wait,'stale'
        their_phase=stamp['elapsed_s']
        own=self.row['slots'][0]
        x,z=own['position_x'],own['position_z']
        dx,dz=x-remote['position_x'],z-remote['position_z']
        gap=math.hypot(dx,dz)
        if not math.isfinite(gap):
            return wait,'unknown'
        before=next((q for q in reversed(self.history) if q['read_ended']<=t-.094),None)
        inbound=0.
        if before:
            prev=before['slots'][1]
            inbound=math.hypot(x-prev['position_x'],z-prev['position_z'])-gap
        # Forecast only a closing run that was already visible twice.
        rush=state=='moving' and inbound>.21
        projected=gap-min(.64,inbound*(now-t)/(t-before['read_ended'])) if rush else gap
        body=self.body['animation_id']
        phase=self.body['elapsed_s']
        walking=body in base.REVIEWED_SPRINT_LOCOMOTION_IDS
        rolling=body in base.ROLL_BODIES
        held='space' in self.row['input']['held']
        side=self.side
        if self.wall.escape_until>now:
            self.exit_until=now+.47
            self.wall.escape_until=0.
        edge=((abs(x)>7.35 and x*dx>0) or (abs(z+8)>7.35 and (z+8)*dz>0)
              or self.exit_until>now)

        def move(ds,reason,run=False):
            d=next((d for d in ds if mask[d]),zero)
            if d in (3,6,7):
                self.wall.last_retreat=(d,now)
            sprint=int(bool(run and d and walking and not held and mask[10]))
            return (d,sprint,0),reason

        def pull(reason):
            if edge:
                return move((5,8,side,6-side,1),'circle_off_wall',True)
            return move((3,6,7),reason,True)

        def press(reason):
            return move((1,5,8),reason,True)

        def dodge(reason):
            if not mask[13]:
                return None
            pref=(1,5,8,side,6-side) if edge else (side,3,6-side,7,6)
            d=next((d for d in pref if mask[d]),None)
            if d is None:
                return None
            self.dodge_until=now+.19
            self._new_turn()
            return (d,0,1),reason

        def poke(reason):
            if (self.request or now<self.strike_until or not mask[14] or
                    not (walking or rolling or body in HURT)):
                return None
            # Same conditional neutral-Light check as the worker. Never turn
            # a denied request into a forward running strike.
            if self.wall._light_direction(backend,mask)!=0:
                return None
            self.request=dict(t=now,sequence=self.row['sequence'],reason=reason,
                gap_m=gap,past_gap_m=past,foe=foe,phase=their_phase,enemy_sample_at=t,
                origin=body,own_phase=phase,source_held=held,
                expected=ROLL_LIGHT if rolling else R1)
            self._receipt('requested')
            self.strike_until=now+.29
            self._new_turn()
            return (0,0,2),reason

        if self.request:
            return wait,'check_light'

        # Sometimes give ground once instead of always countering on the
        # very first eligible tick. Bound this even if the old body persists.
        if (self.read=='retreat' and not edge and state not in ('threat','recovery')
                and 2.53<gap<4.21):
            if (self.reopen_until is None and mask[14] and
                    ((rolling and phase>=.52) or body in HURT)):
                self.reopen_until=now+self.rng.uniform(.22,.31)
            if self.reopen_until is not None and now<self.reopen_until:
                return pull('reopen_midrange')

        # Cancel windows can be much earlier than the end of a roll or
        # hit reaction. Check the actual light mask before deciding to wait.
        if rolling:
            if phase<.51:
                return wait,'roll_early'
            if gap<=3.39 and (state!='roll' or their_phase>.45):
                action=poke('roll_reply')
                if action:
                    return action
            if phase>.69 and state=='threat' and gap<3.47:
                action=dodge('second_threat')
                if action:
                    return action
            if gap>4.76:
                return press('leave_roll')
            if gap<3.75:
                return pull('space_after_roll')
            return move((side,6-side,1),'roll_to_side')

        if not walking:
            if body in HURT and gap<=3.33 and state!='roll':
                action=poke('hurt_reply')
                if action:
                    return action
            if state=='threat' and gap<3.75:
                action=dodge('cancel_to_roll')
                if action:
                    return action
            if body in HURT or body in BRAKE or (body in STABS and phase>=.47):
                if gap<3.97:
                    return pull('reset_space')
                if gap>5.06:
                    return press('recover_forward')
                return move((side,6-side,1),'recover_side')
            return wait,'locked_animation'

        if state=='threat':
            # Reply before the end of a visible short jab if the first
            # portion looks short. This is a fallible read, not a hit test.
            self.reply_until=now+.32
            if foe in (R1,ROLL_LIGHT) and 3.88<=gap<=4.10 and their_phase<.155:
                action=poke('tip_reply')
                if action:
                    return action
            if 3.42<gap<4.38 and foe==R1 and not edge and their_phase<=.17:
                return pull('slip_jab')
            if gap<4.05 or foe==27032210 and gap<5.63:
                action=dodge('evade')
                if action:
                    return action
                if gap<3.8:
                    return pull('slip_threat')
            return wait,'outside'

        if state=='recovery' or now<self.reply_until and state=='moving':
            if gap<=3.52:
                return poke('punish_miss') or (wait,'brake_punish')
            if gap<=5.08:
                return press('close_for_reply')
        if state=='roll' and their_phase<=.62:
            if gap<3.47 and their_phase>.43:
                action=poke('probe_roll_end')
                if action:
                    return action
            if gap<3.62:
                return pull('read_roll')
            if gap>5.12:
                return press('follow_roll')
            return wait,'observe_roll'

        # Preserve the neutral timer through changes of bearing, spacing
        # and short attacks. Only committing a tactic starts another turn.
        if self.entered is None and gap<=5.1:
            self.entered=now
        if self.entered is None:
            return press('enter')
        age=now-self.entered
        if self.break_until>now:
            if self.read=='circle':
                return move((side,6-side),'sidestep_entry',True)
            return pull('feint_pull')
        if rush and projected<3.86:
            if self.read!='meet' and not self.break_used and not edge:
                self.break_used=True
                self.break_until=now+self.rng.uniform(.095,.157)
                if self.read=='circle':
                    return move((side,6-side),'sidestep_entry',True)
                return pull('feint_pull')
            if projected<3.52:
                return poke('meet_entry') or (wait,'brake_entry')

        if age>=self.dwell:
            if gap>self.tip:
                return press('take_space')
            return poke('probe_after_wait') or (wait,'brake_to_probe')
        if gap<=3.31:
            if self.read=='retreat' and not self.break_used and not edge:
                self.break_used=True
                self.break_until=now+.12
                return pull('feint_pull')
            return poke('protect_close') or (wait,'brake_close')
        if gap<3.99:
            return pull('small_step_back')
        if gap>self.range+.37:
            return press('rejoin')
        if .19<=age<.19+self.juke_end:
            if self.juke=='circle':
                return move((side,6-side),'circle',True)
            if self.juke=='pull' and gap<4.56 and not edge:
                return pull('shift_out')
        return wait,'standoff'
