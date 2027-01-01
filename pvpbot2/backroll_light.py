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
        self.ranges={};self.evidence=[];points=defaultdict(list);no_press=False
        for relative,digest in config['evidence'].items():
            path=(Path(root)/relative).resolve(strict=True)
            if Path(relative).is_absolute() or not path.is_relative_to(Path(root).resolve()):raise ValueError('expected local calibration path')
            raw=path.read_bytes()
            if sha256(raw).hexdigest()!=digest:raise ValueError('back-roll calibration digest changed')
            record=json.loads(raw);weapon=record['weapon'];host=record['released_host'];peer=record['released_peer']
            if (record['actor']!='diagnostic_physical_inputs' or record['policy_updates']!=0 or host['held'] or host['pending']
                    or host['enabled'] or not peer['authenticated_identity_root_version'] or not peer['peer_processes_quiet']
                    or not weapon['fixed_setup_verified'] or weapon['configuration_id']!='mirror_f27_resource300'
                    or weapon['self_light_animation']!=27032000 or weapon['user_weapon_label']!='双方火焰枪小刺'
                    or weapon['frame_version']!=frames.manifest['version'] or weapon['frame_catalog_sha256']!=frames.manifest['catalog']['sha256']):
                raise ValueError('calibration release, weapon, or catalog mismatch')
            self.evidence.append(relative)
            os_times=[]; os_rows=[]
            if self.version==SPRINT_VERSION and any('light_sprint' in t['case'] for t in record['trials']):
                os_path=path.parent/'os_keys.jsonl';raw_os=os_path.read_bytes()
                if sha256(raw_os).hexdigest()!=config['os_key_evidence'].get(os_path.relative_to(root).as_posix()):
                    raise ValueError('OS Space/R1 evidence changed')
                os_rows=[r for line in raw_os.splitlines() if (r:=json.loads(line)).get('kind')=='sample'];os_times=[r['read_ended'] for r in os_rows]
            for trial in record['trials']:
                out=trial['outcome'];cmd=next((c for c in trial['commands'] if c['request'][2]==2),None)
                if not cmd:
                    no_press |= bool(trial['observed_backroll'] and not trial['submitted_light'] and out.get('physical_light_count')==0 and not out.get('rolling_light'))
                    continue
                # Phase range is deliberately limited to the demonstrated human
                # input region. Verify the physical press, both surrounding
                # frames and the first resulting animation before adding a row.
                f=cmd['source'];r=out.get('first_observed_response');br=out.get('phase_observations',[])
                if (out['result']!='rolling_light' or out.get('physical_light_count')!=1 or not out.get('os_mouse_down')
                        or not r or r['body']!=TARGET or not r['clock'] or len(br)!=2 or not all(s['clock'] and s['body']==SOURCE for s in br)
                        or not f['clock'] or f['body']!=SOURCE or not .30<=f['phase']<=.51):continue
                direction,sprint,_=cmd['request'];held=tuple(sorted(f['held']))
                if direction not in (0,3,6,7) or held not in (('s',),('s','space')):continue
                if sprint!=0:
                    if not(os_times and direction==3 and sprint in (1,2) and held==('s',)):continue
                    index=bisect_left(os_times,cmd['submit_start'])-1
                    if index<0 or cmd['submit_start']-os_times[index]>.015 or set(os_rows[index]['os_down'])!={'s'}:continue
                    expected={'s','space','light'} if sprint==1 else {'s','light'}
                    if set(out['os_mouse_down']['os_down'])!=expected:continue
                    ops=[(e['key'],e['operation']) for e in trial['physical_keys'] if e['request_id']==cmd['id']]
                    pulse=('space','press' if sprint==1 else 'release')
                    if pulse not in ops or ('light','press') not in ops or ops.index(pulse)>ops.index(('light','press')):continue
                delay=r['t']-cmd['submit_start']
                if not 0<delay<.6:raise ValueError('invalid calibrated buffered R1 delay')
                points[held,direction,sprint].append((f['phase'],delay))
        if not no_press or not points:raise ValueError('missing measured back-roll control or R1 response')
        for key,values in points.items():
            self.ranges[key]=(min(p for p,_ in values),max(p for p,_ in values),max(v for _,v in values))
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
