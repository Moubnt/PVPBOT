"""Two narrowly observed continuous-clock hiatuses; never reconstruct phase."""
import math
EVIDENCE='tests/fixtures/resource300_short_clock_hiatus.json'
SHA256='9c9387e1f47f9f61dcd720391b8b375cb36795af532e9e7101c70ec8ac609a34'

def review(record, after, describe):
    result=dict(accepted=False,evidence=EVIDENCE,evidence_sha256=SHA256,
                phase_reconstructed=False,death_completed=False,damage_owned=False)
    before=record.get('before');missing=record.get('missing') or []
    if not before or not missing or not after:return result
    rows=[before,*missing,after];slots=[r['slot'] for r in rows]
    first,last=slots[0],slots[-1];aid=first.get('animation_internal_id')
    if aid not in (5400,27032000) or last.get('animation_internal_id')!=aid:return result
    if len(missing)>(1 if aid==5400 else 2):return result
    if not all(r.get('hp_micro_complete') is True and r.get('external_gap') is False
               and not r.get('zero_hp_observed_actors') for r in rows):return result
    if not all(s.get('valid') is True and s.get('local_id')==first.get('local_id')
               and s.get('hp',0)>0 and s.get('max_hp')==first.get('max_hp')
               and s.get('animation_speed')==1. for s in slots):return result
    if first.get('local_id') is None:return result
    if not all(b['sequence']==a['sequence']+1 and 0<b['at']-a['at']<=.075 for a,b in zip(rows,rows[1:])):return result
    dt=after['at']-before['at']
    if not 0<dt<=.11:return result
    for r,s in zip(rows,slots):
        stamp=s.get('sample_ended')
        if not isinstance(stamp,(int,float)) or not math.isfinite(stamp) or not -.005<=r['at']-stamp<=.1:return result
    if not all(s.get('animation_clock_observed') is True for s in (first,last)):return result
    a,b=first.get('animation_elapsed_seconds'),last.get('animation_elapsed_seconds')
    if not all(isinstance(v,(int,float)) and math.isfinite(v) for v in (a,b)):return result
    if first.get('animation_duration_seconds')!=last.get('animation_duration_seconds'):return result
    if b<a or abs((b-a)-dt)>1/30+.005:return result
    desc=describe(aid)
    if not desc.get('animation_known'):return result
    if aid==5400:
        if desc.get('attack_windows') or desc.get('bullet_spawn_windows'):return result
        if any(s.get(k)!=5400 for s in slots for k in ('animation_a','animation_b')):return result
        method='resource300_single_hurt5400_clock_hiatus_phase_unknown'
    else:
        # Actual first-light startup with stale public Skill2 identity. All
        # internal endpoints remain before this light's first damaging frame.
        # Existing emitted-projectile tracking is not cleared by this review.
        if not 0<=a<=b<13/30:return result
        if any((s.get('animation_a'),s.get('animation_b'))!=(884040001,27032000) for s in slots):return result
        method='resource300_pre_active_light_with_stale_skill_public_phase_unknown'
    result.update(accepted=True,method=method,span_s=dt,missing_rows=len(missing),
                  does_not_clear_emitted_effects=True)
    return result
