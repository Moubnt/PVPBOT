"""Explicit source-facing rule for running/jumping attacks, without turning inputs.

This is a configurable user rule, not evidence that the eventual hit will face
the target. Existing float32 observation cosine defines the shared boundary.
"""
from copy import deepcopy
import math
from numbers import Integral
import struct

VERSION = 'observed_running45_jumping20_facing_v1'
DEFAULT_RULE = dict(version=VERSION, running_degrees=45., jumping_degrees=20., max_age_s=.075)
FORWARD_DIRECTION_VERSION = 'sampled_W_WA_WD_running_jump20_v2'
FORWARD_DIRECTION_RULE = dict(version=FORWARD_DIRECTION_VERSION, running_directions=[1,5,8],
                              jumping_degrees=20., max_age_s=.075)
LANDING_DIRECTION_VERSION = 'sampled_forward_running_jump20_landing_scope_v3'
LANDING_DIRECTION_RULE = {**FORWARD_DIRECTION_RULE, 'version':LANDING_DIRECTION_VERSION}
INTRINSIC_LANDRUN_VERSION = 'sampled_forward_running_jump20_intrinsic_landrun_v4'
INTRINSIC_LANDRUN_RULE = {**FORWARD_DIRECTION_RULE, 'version':INTRINSIC_LANDRUN_VERSION}
GUARD_ORIGIN_VERSION = 'sampled_forward_running_jump20_guard_origin_v5'
GUARD_ORIGIN_RULE = {**FORWARD_DIRECTION_RULE, 'version':GUARD_ORIGIN_VERSION}
INTRINSIC_RUN_SCOPE_VERSIONS=(INTRINSIC_LANDRUN_VERSION,GUARD_ORIGIN_VERSION)
LANDING_SCOPE_VERSIONS=(LANDING_DIRECTION_VERSION,*INTRINSIC_RUN_SCOPE_VERSIONS)
FORWARD_RULE_VERSIONS = (FORWARD_DIRECTION_VERSION,*LANDING_SCOPE_VERSIONS)
RULE_VERSIONS = (VERSION,*FORWARD_RULE_VERSIONS)
# Current reviewed f10 Jump entries and f27 airborne attack/landing states.
# Finite identity equality only; no numerical-prefix admission of unknown IDs.
JUMP_SOURCE_IDS = frozenset((
    10202000,10202010,10202011,10202012,10202013,
    10202020,10202021,10202022,10202023,10202030,
    27033030,27033040,27033050,27033060,27033070,27033071,
    27033230,27033240,27033250,27033260,27033270,27033271,
))
# Current f10 explicitly reviewed landing/land-walk/land-run sources and the
# exact Fall40 -> ground running-R2 observed in049. These are sprint ENTRY
# risks, not claims that a grounded bit or a future successor was observed.
LANDING_SPRINT_ENTRY_IDS = frozenset((
    10202100,10202110,10202111,10202112,10202113,10202115,10202116,
    10202117,10202118,10202120,10202125,10202126,10202127,10202130,
    10202140,10202040,
))
WEAPON_ATTACK_LANDING_IDS=frozenset((27033070,27033071,27033270,27033271))
AIRBORNE_SOURCE_IDS_V3=JUMP_SOURCE_IDS-WEAPON_ATTACK_LANDING_IDS
INTRINSIC_LANDRUN_IDS=frozenset((10202125,10202126,10202127))

def jump_sources(rule):
    return AIRBORNE_SOURCE_IDS_V3 if rule['version'] in LANDING_SCOPE_VERSIONS else JUMP_SOURCE_IDS

def f32(value):
    return struct.unpack('f',struct.pack('f',value))[0]

def finite(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)

def normalize_rule(rule):
    if rule is None:return None
    if not isinstance(rule,dict) or rule.get('version') not in RULE_VERSIONS:
        raise ValueError('explicit known attack-facing rule required')
    forward=rule['version'] in FORWARD_RULE_VERSIONS
    expected=FORWARD_DIRECTION_RULE if forward else DEFAULT_RULE
    if set(rule)!=set(expected):raise ValueError('exact versioned attack rule fields required')
    if forward and (rule['running_directions']!=[1,5,8]
                    or any(type(i)is not int for i in rule['running_directions'])):
        raise ValueError('running direction v2 requires exactly W/WA/WD [1,5,8]')
    angle_keys=('jumping_degrees',) if forward else ('running_degrees','jumping_degrees')
    if any(not finite(rule[k]) or not 0<rule[k]<90 for k in angle_keys):
        raise ValueError('running/jumping facing angles must be finite and between 0 and 90 degrees')
    if rule['max_age_s']!=.075:
        raise ValueError('attack-facing source freshness remains 75ms')
    return {**deepcopy(rule),**{k:float(rule[k])for k in (*angle_keys,'max_age_s')}}

def cosine_threshold(rule,kind):
    return f32(math.cos(math.radians(rule[kind+'_degrees'])))

def capture_facing(row, *, now, rule, expected_identities=None):
    rule=normalize_rule(rule)
    if rule is None:raise ValueError('capture_facing needs an enabled rule')
    result=dict(version=rule['version'], rule=rule, valid=False, reason=None, angle_degrees=None,
        cosine_float32=None, running_aligned=False, jumping_aligned=False,
        current_heading_only=True, future_hit_or_alignment_guaranteed=False)
    slots=row.get('slots') if isinstance(row,dict) else None
    def reject(reason):
        result['reason']=reason;return result
    if not isinstance(slots,list) or len(slots)!=2 or not all(isinstance(s,dict)for s in slots):
        return reject('two_actor_slots_required')
    identities=[s.get('local_id') for s in slots]
    result['actor_identities']=identities
    if (any(not isinstance(i,Integral) or isinstance(i,bool) or i<=0 for i in identities)
            or len(set(identities))!=2 or (expected_identities is not None and tuple(identities)!=tuple(expected_identities))):
        return reject('actor_identity_invalid_or_changed')
    if row.get('mode','combat')!='combat' or row.get('external_gap'):
        return reject('not_continuous_combat_source')
    ages=[now-s['sample_ended'] if finite(now)and finite(s.get('sample_ended')) else None for s in slots]
    result['ages_s']=ages
    if any(s.get('valid') is not True or age is None or not 0<=age<=rule['max_age_s'] for s,age in zip(slots,ages)):
        return reject('actor_invalid_or_stale')
    if any(not finite(s.get('hp')) or not finite(s.get('max_hp')) or s['max_hp']<=0
           or not 0<=s['hp']<=s['max_hp'] for s in slots):
        return reject('actor_hp_invalid_geometry_not_observable')
    positions=[[s.get('position_'+k)for k in ('x','y','z')]for s in slots]
    faces=[[s.get('facing_'+k)for k in ('x','z')]for s in slots]
    if any(not finite(v)for p in positions+faces for v in p):return reject('nonfinite_geometry')
    if any(math.hypot(*face)<=.1 for face in faces):return reject('invalid_facing_vector')
    dx,dz=positions[1][0]-positions[0][0],positions[1][2]-positions[0][2]
    distance=math.hypot(dx,dz);result['horizontal_distance_m']=distance
    if distance<=1e-8:return reject('coincident_horizontal_positions')
    fx,fz=faces[0];length=math.hypot(fx,fz);fx,fz=fx/length,fz/length
    cosine=(dx*fx+dz*fz)/distance
    cosine=max(-1.,min(1.,cosine));quantized=f32(cosine)
    running_threshold=cosine_threshold(rule,'running') if 'running_degrees' in rule else None
    result.update(valid=True,reason='current_facing_observed',angle_degrees=math.degrees(math.acos(cosine)),
        cosine_float32=quantized, running_cosine_threshold=running_threshold,
        jumping_cosine_threshold=cosine_threshold(rule,'jumping'),
        running_aligned=running_threshold is not None and quantized>=running_threshold,
        jumping_aligned=quantized>=cosine_threshold(rule,'jumping'))
    return result
