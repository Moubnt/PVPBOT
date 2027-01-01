"""Opt-in finite full-tactic Skill lifecycle coverage; never reconstructs phase."""
from __future__ import annotations
from collections.abc import Mapping
import math

VERSION="full_skill_clock_scope_v1"
EVIDENCE="tests/fixtures/full_skill_clock_scope_016.json"
EVIDENCE_SHA256="59eff92d66148b3d9c78c2793dfc72d63d9523b3b755b5e4ed50a03c792d975d"
FRAME_MANIFEST="data/frame_data/1.17/manifest.json"
FRAME_MANIFEST_SHA256="f1e51055427c56c24309f0a4b6030787e03783045ca0e91fcadb81154931b044"
NO_FP=884040005; FULL_SKILL=884040001; RECOVERY=10029108
HURT=frozenset((5000,5001,5002))
METHOD_SAME="full_skill_no_fp_same_instance_lifecycle_phase_unknown"
METHOD_HURT="full_skill_no_fp_hurt_handover_lifecycle_phase_unknown"
METHOD_LATE="full_skill_late_recovery_hurt_lifecycle_phase_unknown"

def _finite(v):return isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v)
def _result(ok,reason=None,method=None,**kw):
    return dict(version=VERSION,accepted=ok,method=method if ok else None,reason=reason,
        evidence=EVIDENCE,evidence_sha256=EVIDENCE_SHA256,frame_manifest=FRAME_MANIFEST,
        frame_manifest_sha256=FRAME_MANIFEST_SHA256,phase_reconstructed=False,
        missing_row_decision_masks_reopened=False,attack_completion_inferred=False,
        terminal_or_hp_completion_inferred=False,damage_owner_inferred=False,**kw)

def review_full_skill_clock_scope(record,after,*,describe):
    if not isinstance(record,Mapping) or not isinstance(after,Mapping) or not callable(describe):return _result(False,'malformed')
    before=record.get('before');missing=record.get('missing')
    if not isinstance(before,Mapping) or not isinstance(missing,list) or not 1<=len(missing)<=4:return _result(False,'requires_one_to_four_missing')
    rows=[before,*missing,after];slots=[r.get('slot') for r in rows]
    if record.get('actor') not in ('self','enemy') or any(not isinstance(s,Mapping) for s in slots):return _result(False,'actor_or_slot_unknown')
    if any(r.get('mode')!='combat' or r.get('external_gap') is not False or r.get('hp_micro_complete') is not True or s.get('valid') is not True for r,s in zip(rows,slots)):
        return _result(False,'requires_combat_complete_hp_valid_no_gap')
    actor=[s.get('local_id') for s in slots]
    if any(type(x) is not int for x in actor) or len(set(actor))!=1:return _result(False,'actor_changed')
    times=[r.get('at') for r in rows];seq=[r.get('sequence') for r in rows]
    if any(not _finite(x) for x in times) or any(type(x) is not int for x in seq):return _result(False,'invalid_time_or_sequence')
    if any(b!=a+1 or not 0<tb-ta<=.075 for a,b,ta,tb in zip(seq,seq[1:],times,times[1:])):return _result(False,'noncontinuous_rows')
    if any(not _finite(s.get('sample_ended')) or not -.005<=r['at']-s['sample_ended']<=.075 for r,s in zip(rows,slots)):
        return _result(False,'stale_slot')
    if any(not _finite(s.get('animation_speed')) or abs(s['animation_speed']-1)>1e-4 for s in slots):return _result(False,'nonunit_speed')
    if any(not isinstance(r.get('hp_micro_events'),list) or any(not isinstance(e,Mapping) or e.get('reliable_interval') is not True for e in r['hp_micro_events']) for r in rows):
        return _result(False,'unreliable_hp_event')
    for s in (slots[0],slots[-1]):
        if s.get('animation_clock_observed') is not True or type(s.get('animation_internal_id')) is not int or not _finite(s.get('animation_elapsed_seconds')) or not _finite(s.get('animation_duration_seconds')):
            return _result(False,'endpoint_clock_unreliable')
    if any(s.get('animation_clock_observed') is not False or s.get('animation_internal_id') is not None or s.get('animation_elapsed_seconds') is not None for s in slots[1:-1]):
        return _result(False,'missing_phase_was_not_preserved')
    first,last=slots[0]['animation_internal_id'],slots[-1]['animation_internal_id']
    public={s.get(k) for s in slots for k in ('animation_a','animation_b')}
    span=times[-1]-times[0]
    try:no_fp=describe(NO_FP);full=describe(FULL_SKILL)
    except Exception:return _result(False,'static_description_missing')
    if (no_fp.get('version')!='1.17' or no_fp.get('name')!='Startup (No FP)'
            or [(w.get('start_tae'),w.get('end_tae')) for w in no_fp.get('attack_windows',())] != [(50,55)]
            or no_fp.get('bullet_spawn_windows') or full.get('version')!='1.17'):
        return _result(False,'static_table_contract_mismatch')
    if first==last==NO_FP and len(missing)==1 and span<=.151 and public<={NO_FP,27033900}:
        return _result(True,method=METHOD_SAME,sequences=seq)
    if len(missing)==1 and span<=.151 and ((first==NO_FP and last in HURT) or (first in HURT and last==NO_FP)) and public<={NO_FP,*HURT}:
        return _result(True,method=METHOD_HURT,sequences=seq)
    # Exact 016 late full-skill recovery: all emission is settled before the
    # first endpoint (attack/bullet end .4s + .34s bullet life = .74s).
    if (first==FULL_SKILL and last in HURT and len(missing)==4 and span<=.301
            and slots[0]['animation_elapsed_seconds']>=.74 and public<={FULL_SKILL,RECOVERY,*HURT}
            and any(s.get('animation_b')==RECOVERY for s in slots[1:-1])):
        return _result(True,method=METHOD_LATE,sequences=seq,emitted_settled_before_gap=True,
                       required_first_phase_s=.74)
    return _result(False,'outside_finite_full_skill_patterns',endpoint_ids=[first,last],public_ids=sorted(public,key=str))
