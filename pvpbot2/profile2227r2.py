"""V2227-R2. Check the last reversible frame of the guard-reset option."""
from hashlib import sha256
from pathlib import Path
from math import hypot
from . import profile2227r1 as r1
from .space_table import RUN_H,Scene,_val
from .reach2227 import _TABLE

def escaping(row):
    slots=row.get('slots') or ()
    if len(slots)!=2 or row.get('external_gap'):return False
    a,b=slots
    if (a.get('animation_internal_id') != RUN_H or b.get('animation_internal_id')!=27111
            or not a.get('locked') or not a.get('lock_target_observed')
            or a.get('lock_target_handle') is None or a['lock_target_handle']!=b.get('local_id')):
        return False
    try:
        if not all(q['valid'] and q['animation_clock_observed'] and q['animation_speed']==1.
                and q['hp']>0 and 0.<=row['read_ended']-q['sample_ended']<.025 for q in slots):
            return False
        f,g=(q['animation_elapsed_seconds']*30 for q in slots)
        trail=_TABLE.rolls[27111]
        if not (0.<=g<len(trail['travel_other'])-1 and 0.<=f<90.
                and abs(a['position_y']-b['position_y'])<.08):return False
        dx,dz=a['position_x']-b['position_x'],a['position_z']-b['position_z']
        d=hypot(dx,dz)
        if not (.1<d<10.):return False
        cos=(dx*b['facing_x']+dz*b['facing_z'])/d
        if not .95<=cos<=1.001:return False
        # Only the remaining measured displacement before roll cancellation.
        # Assume we continue forward through the guard lead and grant the
        # regular thrust its full upper allowance, including uncertainty.
        lead=max(0.,_TABLE._me(Scene(d,RUN_H,27111,f,g),_TABLE.lag))
        remain=min(_val(line,g+r1.FIRST)-_val(line,g) for line in
                   (trail['travel_other'],trail['travel']))
        return d+cos*max(0.,remain)-lead>r1.MAX_LIGHT+1.e-6
    except (KeyError,TypeError,ValueError,OverflowError):
        return False

class Guard(r1.ProfileGuard):
    def observe(self,row,control_available):
        super().observe(row,control_available)
        if (self.active and control_available and getattr(self.manager.backend,'policy_version',None)==2227
                and self.prefix_due() and escaping(row)):
            self.abort('backroll_outside_reset_r1',release=False)
            self.manager.backend.emit('reset_safety_brake',version='backroll_reset_2',source_sequence=row['sequence'])

def signature():
    return sha256(bytes.fromhex(r1.signature())+Path(__file__).read_bytes()).hexdigest()

equip=r1.equip

def attach(backend):
    r1.attach(backend)
    m=backend.full_tactic_manager
    m.guard_reset_option=Guard(m,version=m.guard_reset_option.version)
