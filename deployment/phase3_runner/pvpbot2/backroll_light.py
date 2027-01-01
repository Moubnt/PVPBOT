"""Opt-in learner action contract for a measured buffered R1 during a back roll."""
from collections import defaultdict
from bisect import bisect_left
from hashlib import sha256
from itertools import product
import json
from math import isfinite
from pathlib import Path

from .observation_runtime import CandidateBinding
from .tactic_confirmation import TacticConfirmation


VERSION='f27_medium_backroll_buffered_light_v1'
SPRINT_VERSION='f27_medium_backroll_buffered_light_v2'
SOURCE=27111
TARGET=27032300
FRAME_EPSILON=.0002


class BufferedLightConfirmation(TacticConfirmation):
    """Give only the matching measured source transaction its buffered deadline."""
    buffered_source=None

    def submit(self,action_id,tactic,source_slot,source_at,submitted_at,expected_animation_id=None):
        proof=self.buffered_source
        timeout=self.timeout_s
        if (proof and tactic==2 and expected_animation_id==TARGET and source_at==proof['sampled_at']
                and source_slot.get('animation_internal_id')==SOURCE):
            self.timeout_s=max(timeout,proof['confirmation_timeout_s'])
        try:
            return super().submit(action_id,tactic,source_slot,source_at,submitted_at,expected_animation_id)
        finally:
            self.timeout_s=timeout


class BackrollLight:
    def __init__(self,root,config,frames):
        self.version=config.get('version')
        fields={'version','evidence','os_key_evidence'} if self.version==SPRINT_VERSION else {'version','evidence'}
        if self.version not in (VERSION,SPRINT_VERSION) or set(config)!=fields or not config['evidence']:
            raise ValueError('invalid back-roll Light evidence contract')
        # Exported only after the original evidence and Space/R1 events passed.
        from portable_binding import proof
        measured = proof.get()
        if config != measured['backroll'] or frames.manifest['catalog']['sha256'] != measured['catalog']:
            raise ValueError('calibration source mismatch')
        self.evidence = list(config['evidence'])
        self.ranges = {(tuple(k[0]),k[1],k[2]):tuple(v) for k,v in measured['ranges']}
        if not self.ranges: raise ValueError('empty measured ranges')
        self.reset()

    def reset(self):
        self.episode=None;self.actor=None;self.weapon_skill=False;self.two_handed=False;self.proof=None

    def observe(self,row,control,episode,window):
        self.proof=None
        s=row['slots'][0];now=row['read_ended'];actor=s.get('local_id');held=control.held_keys
        if self.episode!=episode or self.actor!=actor or row.get('external_gap') or s.get('hp',0)<=0 or 'e' in held:
            self.reset();self.episode=episode;self.actor=actor
        stamp=s.get('sample_ended');phase=s.get('animation_elapsed_seconds');speed=s.get('animation_speed')
        if (not s.get('valid') or not s.get('animation_clock_observed') or s.get('animation_clock_status')!='observed'
                or not isinstance(stamp,(int,float)) or not 0<=now-stamp<=.075
                or not isinstance(phase,(int,float)) or not isfinite(phase) or not isinstance(speed,(int,float)) or abs(speed-1)>1e-6):return
        body=s['animation_internal_id'];self.weapon_skill |= body==884040001
        self.two_handed |= body in (27032000,27032010,27032020,27032030,27032040,27032050,27032300)
        if not(self.weapon_skill and self.two_handed and body==SOURCE and window.get('reason')=='cancel_window_too_early'
               and control.control_available and control.held_keys_observed and control.pending_observed and not control.pending
               and not control.maintenance_active and not row.get('external_gap') and s.get('hp',0)>0):return
        keys=tuple(sorted(held)); pairs={}
        for (h,direction,sprint),(lo,hi,delay) in self.ranges.items():
            if h==keys and lo-FRAME_EPSILON<=phase<=hi+FRAME_EPSILON:pairs[direction,sprint]=delay
        if pairs:
            self.proof=dict(version=self.version,sampled_at=now,source_animation=SOURCE,source_phase=phase,
                held=list(keys),supported_pairs=[list(k) for k in sorted(pairs)],expected_animation=TARGET,
                confirmation_timeout_s=max(pairs.values())+2/30,evidence=self.evidence)

    def covers_mask(self,mask):
        if not self.proof:return False
        pairs={tuple(x) for x in self.proof['supported_pairs']}
        return all((di,sp) in pairs for di,sp in product([i for i in range(9) if mask[i]], [i for i in range(3) if mask[9+i]]))

    def binding(self):
        return CandidateBinding(TARGET,True,(SOURCE,),evidence=self.evidence[0])
