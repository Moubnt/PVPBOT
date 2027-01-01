"""V2227-R1, voluntary pre-Guard cancellation for the measured mirror only.

Gate before the first physical input. Retain a real hit from the rolling R1.
Never synthesize a dodge, change an existing key owner or edit an action log.
"""
from math import hypot
from .space_table import ROLL_L, LIGHT
from .interrupt_guard2226 import _TABLE, _CUT
from pathlib import Path
from hashlib import sha256
import numpy as np
from .release2227 import Signals, contract, is_release_policy
from .reach2227 import _target, _margins, _lead, _fallback, _MOBILE, _FRAMES
from .space_table import RUN
from .guard_reset_option import GuardResetOption

FIRST=_TABLE.a[LIGHT]['active'][0]
INSIDE=_TABLE.a[LIGHT]['reach'][FIRST]-_TABLE.a[LIGHT]['uncertainty']
VERSION='roll_r1_reset_before_block_1'

def unsafe(row):
    slots=row.get('slots') or ()
    if len(slots)!=2 or row.get('external_gap'):return False
    us,foe=slots
    if us.get('animation_internal_id')!=ROLL_L or foe.get('animation_internal_id')!=LIGHT:
        return False
    if not (us.get('locked') and us.get('lock_target_observed')
            and us.get('lock_target_handle') is not None and us['lock_target_handle']==foe.get('local_id')
            and us.get('max_hp')==2612 and us.get('max_stamina')==155
            and us.get('roll_iframe_effect_observed') and us.get('roll_iframe_effect_present') is False
            and not us.get('endure_effect_present') and not foe.get('endure_effect_present')):
        return False
    try:
        if not 0. <= us['current_poise'] < _CUT[LIGHT]:return False
        for slot in slots:
            if not (slot['valid'] and slot['animation_clock_observed'] and slot['animation_speed']==1.
                    and slot['hp']>0 and 0.<=row['read_ended']-slot['sample_ended']<.025):return False
        # Source reaches the measured block gate at F19. A reset needs
        # a guard prefix plus another R1. Existing priority belongs to the
        # opponent even at F0. Keep the same-frame non-reset R1 untouched.
        if not (17.9<=30*us['animation_elapsed_seconds']<=19.01 and
                0.<=30*foe['animation_elapsed_seconds']<FIRST):return False
        dx=us['position_x']-foe['position_x']
        dz=us['position_z']-foe['position_z']
        d=hypot(dx,dz)
        if not (.1<d<INSIDE and abs(us['position_y']-foe['position_y'])<.08):return False
        axis=(dx*foe['facing_x']+dz*foe['facing_z'])/d
        return .95<=axis<=1.001
    except (KeyError,TypeError,ValueError,OverflowError):return False

def review(manager,row):
    option=manager.guard_reset_option
    if (getattr(manager.backend,'policy_version',None)==2227 and option.active
            and option.prefix_due() and unsafe(row)):
        option.abort('visible_light_before_rolling_reset',release=False)
        manager.backend.emit('reset_safety_brake',version=VERSION,source_sequence=row['sequence'])
        return True
    return False


MAX_LIGHT=max(r for _,r in _FRAMES[LIGHT])
_STRIKE=_TABLE.a[LIGHT]
# Standing motion stays a standing motion when an early brake is requested.
STILL=max(_STRIKE['advance'][i]+_STRIKE['reach'][i] for i in range(*_STRIKE['active']))
STAND=STILL+_STRIKE['uncertainty']
SKILL_DRAW=884040000

def correction(s):
    """Return additional vetoes for new forward R1 and stop R1.

    The shooter drawing the spear is committed. Extrapolating a tiny
    initial shuffle to the end of our thrust treats it as a free run.
    An early neutral brake cannot carry the sprint's full input lead.
    """
    if s.committed or s.us not in _MOBILE or not s.distance>STILL:return False,False
    lag=6.46 if s.us==RUN else 4.
    moving_lead=max(0.,_lead(s,LIGHT,lag))
    coast=min(moving_lead,max(0.,s.our_speed))
    if s.enemy==SKILL_DRAW and 0<=s.enemy_f<=6.:
        # Before release, only credit the visible drift over the input
        # delay, not over the entire wind-up. Keep a running R1 independent.
        draw=min(.05,max(0.,s.enemy_speed))*lag
        return (s.us!=RUN and s.distance>MAX_LIGHT+moving_lead+draw,
                s.distance>STAND+coast+draw)
    # Velocity and commitment projected once by the table. Only adjust
    # the neutral branch, never veto a running attack for turning.
    # In the actual neutral branch do not grant a forward stride to a
    # stationary thrust. A rolling foe keeps its calibrated landing margin.
    kind,rate=_target(s,None)
    if kind=='free' and rate<=0 and s.our_speed<=.02:
        return False,s.distance>STILL+coast
    # With no forward speed there is no cancelled advance to remove.
    if moving_lead<=coast:return False,False
    _,approach,_=_margins(s,LIGHT,_target(s,None))
    return False,approach-moving_lead+coast < -1.e-6


class ProfileSignals(Signals):
    def read(self,obs,weights):
        prior,z=super().read(obs,weights)
        # Repeated low-reserve samples compound even a small probability.
        # Reduce only discretionary actions exceeding the visible balance.
        # Roll, releases and forced continuations do not use these columns.
        cost=z.new_tensor((11.,11.,22.,33.))
        z[:,12:16].masked_fill_((z[:,6:7]>0)&(z[:,6:7]<cost),.006)
        x=obs.detach().cpu().numpy()
        indices=np.flatnonzero(z[:,7].detach().cpu().numpy()>STILL)
        if len(indices):
            for i,row in zip(indices,self.clock.scenes(prior[indices.tolist()])):
                if not all(x[i,self.cols[n]]==1 for n in ('sample_present','self_valid','enemy_valid',
                    'position_valid','control_available','control_state_observed','self_lock_observed','self_locked')):
                    continue
                s=row[0][0] if row and row[0] else _fallback(self,x[i])
                straight,brake=correction(s)
                if straight:z[i,0]=1.
                if brake:z[i,16]=1.
        return prior,z



class ProfileGuard(GuardResetOption):
    def observe(self,row,control_available):
        super().observe(row,control_available)
        if self.active and control_available:
            review(self.manager,row)


def signature():
    return sha256(bytes.fromhex(contract())+Path(__file__).read_bytes()).hexdigest()

def equip(policy):
    if not is_release_policy(policy):raise ValueError('expected frozen V2227')
    policy.release_read=ProfileSignals(policy.full_tactic_schema)
    return policy

def attach(backend):
    m=backend.full_tactic_manager
    opt=m.guard_reset_option
    if (type(opt) is not GuardResetOption or opt.active or opt.roll_cleanup or
            opt.considered_source or opt.last_result or not opt.deferred_intent):
        raise ValueError('needs a new, idle, deferred Guard manager')
    m.guard_reset_option=ProfileGuard(m,version=opt.version)
