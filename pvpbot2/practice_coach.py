"""Script-only practice partners. The learner never receives the script or its RNG."""
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile,ZipInfo
import json,hashlib
from . import mirror_coach as base
from .sprint_attack_gate import REVIEWED_SPRINT_LOCOMOTION_IDS
from .breakaway_opponent import ROLL_BODIES,RUN_BODIES
from .stress_opponent import StressOpponent
CONFIGS={k:dict(style=base.STYLE,version='mirror-coach-'+k+'-v2')for k in base.PROFILES}
def script_archive(config):
    if config not in CONFIGS.values():raise ValueError('unknown coach')
    buf=BytesIO()
    with ZipFile(buf,'w')as z:
        info=ZipInfo('rule.json')
        info.create_system=0
        proof=dict(rule=config,code=[hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (__file__,base.__file__)],
                   learner_data=False,policy_weights=False)
        z.writestr(info,json.dumps(proof,sort_keys=True).encode())
    return buf.getvalue()
def verify_archive(manifest,path):
    config=manifest['rule_opponent']
    raw=script_archive(config)
    digest=hashlib.sha256(raw).hexdigest()
    b=manifest['backend_options']
    if (path.read_bytes()!=raw or manifest.get('script_only')is not True or manifest.get('learning')is not False
        or 'paired_sampling'in manifest or manifest.get('evaluation_only') or manifest['decision_period_s']!=1/30
        or b['movement_decision_seconds']!=1/30 or b['far_forward_direction_limit'] is not None
        or not all(b[k] for k in ('sprint_attack_direction_gate','animation_action_contract','roll_timing_gate','roll_attack_animation_gate'))
        or manifest['weights_sha256']!=digest or manifest['source']!=dict(kind='peer_rule_only',policy_version=config['version'],model_zip_sha256=digest)):
        raise ValueError('incompatible practice partner')
    return config
class MirrorCoach(base.MirrorCoach):
    def __init__(self,config):
        key=next(k for k in CONFIGS if config==CONFIGS[k])
        super().__init__(base.CONFIGS[key])
        self.config=dict(config)

    def reset(self,**kwargs):
        super().reset(**kwargs)
        self.range=self.rng.uniform(3.19,3.52)
        self.lag=self.rng.randint(3,5 if self.profile=='probe' else 4)/30
        self.dodge_until=self.strike_until=0.
        self.follow_roll=False
        self.was_roll=False
        self.side=self.rng.choice((2,4))
        self.pressure_memory=0.

    def observe(self,row,manager):
        super().observe(row,manager)
        if not self.history or not self.body:
            self.dodge_until=self.strike_until=self.pressure_memory=0.
            self.was_roll=self.follow_roll=False
            return
        rolling=self.body['animation_id'] in ROLL_BODIES
        if rolling and not self.was_roll:
            self.follow_roll=self.rng.random()<(.63 if self.profile=='retreat' else .38)
        self.was_roll=rolling

    def _choose(self,backend,mask,now,seen):
        idle=next(d for d in range(9)if mask[d])
        wait=(idle,0,0)
        if not seen or not self.body:return wait,'observe'
        if getattr(backend,'_roll_input_commitment',None):return wait,'direction_committed'
        _,gap,closing,action,enemy=seen
        body=self.body['animation_id']
        phase=self.body['elapsed_s']
        own=self.row['slots'][0]
        moving=body in REVIEWED_SPRINT_LOCOMOTION_IDS
        danger=action=='threat'
        if danger and gap<4.35:
            self.pressure_memory=now+.38
            self.probe_at=self.press_until=0.
        pressure=self.pressure_memory>now
        def choose_dir(ds):return next((d for d in ds if mask[d]),None)
        def light(ds):
            if self.strike_until>now:return None
            direction=next((d for d in ds if StressOpponent._light_allowed(backend,mask,d)),None)
            if direction is None:return None
            self.strike_until=now+.20
            self.neutral_due=0.
            self.counter_until=0.
            return (direction,0,2)
        if body in ROLL_BODIES:
            if self.follow_roll and .34<=phase<=.73 and gap<=3.98 and 'space' not in self.row['input']['held']:
                hit=light((0,3,1))
                if hit:
                    self.follow_roll=False
                    return hit,'counter_after_roll'
            return wait,'finish_dodge'
        # Local stance may still be in recovery when the game allows a dodge.
        # Do not spend the legal cancel window waiting for a standing animation.
        if self.dodge_until>now:return wait,'await_dodge'
        near_edge=abs(own['position_x'])>7.35 or abs(own['position_z']+8)>7.35
        if mask[13] and pressure and gap<4.36:
            if near_edge:ds=(1,5,8,self.side,6-self.side)
            elif self.rng.random()<.72:ds=(3,7,6,self.side)
            else:ds=(self.side,6-self.side,1)
            d=choose_dir(ds)
            if d:
                self.dodge_until=now+.21
                self.cooldown=0.
                return (d,0,1),'escape_cancel' if not moving else 'respond'
        if self.strike_until>now:return wait,'await_light'
        # Punish or interrupt only through a real available light input, including
        # the first cancel opportunity in hitstun. No direct frame manipulation.
        if not moving:
            if action not in ('roll','threat') and gap<3.28 and (pressure or action=='recovery' or body in (27032000,27032010)):
                hit=light((0,1))
                if hit:return hit,'retake_turn'
            return wait,'recover'
        if action=='recovery' and gap<=3.53 and self.cooldown<=now:
            hit=light((0,1))
            if hit:return hit,'punish'
        # At a wall the retreat script must still be able to answer an entry.
        # Keep side travel short and interruptible by a legal attack or roll.
        if now<self.wall.escape_until:self.wall.escape_until=0.
        if near_edge and gap<3.64 and action in ('moving','unknown','recovery') and not self.probe_at and self.cooldown<=now:
            hit=light((0,1))
            if hit:return hit,'defend_edge'
        if self.profile=='intercept' and gap<3.6 and (closing or enemy in RUN_BODIES) and action!='roll':
            hit=light((0,1))
            if hit:return hit,'intercept'
        if self.profile=='retreat' and closing and self.range-.55<gap<self.range+.23 and self.back_until<now:
            self.back_until=now+self.rng.uniform(.10,.18)
        if self.profile=='retreat' and gap<2.90 and action in ('moving','unknown') and self.cooldown<=now:
            hit=light((0,1))
            if hit:return hit,'interrupt_close'
        if gap<3.40 and danger and near_edge:
            d=choose_dir((5,8,1,self.side))
            if d:return (d,0,0),'cross_edge'
        return super()._choose(backend,mask,now,seen)
