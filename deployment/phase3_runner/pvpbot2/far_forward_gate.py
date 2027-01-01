"""User-selected distance rule, applied before sampling, with source evidence."""
from copy import deepcopy
import math
import numpy as np

FORWARD=(1,5,8)  # W, WA, WD in the existing public direction slots.

def finite(x):
    return type(x) in (int,float) and math.isfinite(x)

class FarForwardGate:
    def __init__(self, limit=None, turn_mode='neutral_guard'):
        if limit is not None and (not finite(limit) or limit<=0):
            raise ValueError('far forward distance limit must be positive or disabled')
        if turn_mode not in ('neutral_guard','strict_forward'):
            raise ValueError('unknown far forward turn mode')
        self.limit,self.turn_mode=limit,turn_mode
        self.reset()

    def reset(self):
        self.active=False
        self._proof=dict(active=False,reason='not_observed')

    def configuration(self):
        return dict(version='far_forward_source_mask_v1',enabled=self.limit is not None,
            distance_above_m=self.limit,policy_direction_slots=list(FORWARD),
            policy_directions=['W','WA','WD'],turn_mode=self.turn_mode,
            direction_clock_features_mask_and_consume_share_source_override=True,
            learned_approach_claim=False,existing_roll_commitment_preserved=True,
            invalid_observation_and_maintenance_keep_existing_safety=True)

    def observe(self,row,*,sample_id,control_available):
        self.active=False
        self._proof=dict(active=False,sample_id=sample_id,reason='disabled')
        if self.limit is None:return
        if not control_available:
            self._proof['reason']='control_unavailable';return
        now=row.get('read_ended'); slots=row.get('slots',[])
        if len(slots)!=2 or not finite(now):
            self._proof['reason']='invalid_source';return
        for slot in slots:
            stamp=slot.get('sample_ended')
            if (slot.get('valid') is not True or not finite(stamp) or not 0<=now-stamp<=.075
                    or any(not finite(slot.get(k)) for k in ('position_x','position_z'))
                    or any(k in (slot.get('read_errors') or {}) for k in ('position_x','position_z'))):
                self._proof['reason']='distance_unknown';return
        a,b=slots
        distance=math.hypot(a['position_x']-b['position_x'],a['position_z']-b['position_z'])
        self.active=distance>self.limit
        self._proof.update(active=self.active,distance_m=distance,
            reason='outside_limit' if self.active else 'within_limit')

    def mask(self,base_mask,*,turn_proof):
        result=np.asarray(base_mask,dtype=bool).copy()
        if result.shape!=(16,):raise ValueError('expected 16-slot action mask')
        if not self.active:return result
        if turn_proof.get('fail_closed'):
            self._proof.update(reason='unknown_turn_control_safety',direction_slots=np.flatnonzero(result[:9]).tolist())
            return result
        legal=[i for i in FORWARD if result[i]]
        if self.turn_mode=='strict_forward':legal=list(FORWARD)
        result[:9]=False
        if legal:
            result[legal]=True
            self._proof.update(reason='forward_choices_only',direction_slots=legal,neutral_transition=False)
        else:
            # Only for the mechanically required three observed neutral ticks
            # of the existing sprint turn guard, not a longer tactical None.
            result[0]=True
            result[13]=False  # Do not restart a backward roll during neutral turn clearance.
            self._proof.update(reason='sprint_turn_neutral_clearance',direction_slots=[0],neutral_transition=True)
        return result

    def proof(self):return deepcopy(self._proof)

    def preserve_committed_roll(self,direction):
        if self.active:
            self._proof.update(reason='already_selected_roll_input_completion',
                direction_slots=[direction],deferred_for_existing_roll=True)
