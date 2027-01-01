"""Exact terminal-only clock-hole verifier; no phase or death completion inference."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path

VERSION='terminal_hp_zero_transition_v2'
LEGACY_VERSION='terminal_hp_zero_transition_v1'
EVIDENCE='runs/analysis/symmetric_action_contract_gpu004_terminal_hole_001/terminal_death_scope_v1.json'
EVIDENCE_SHA256='500f726015eeb745f7d56e3dccdaff7b02cd6f2f5a608fdc47add6c9968ec6ed'
METHOD='terminal_hp_zero_transition_phase_unknown'
RELEASED_VERSION='terminal_released_zero_walk_death_v1'
RELEASED_EVIDENCE='runs/analysis/full_tactics_001/terminal121_fix/terminal_released_zero_walk_death_v1.json'
RELEASED_EVIDENCE_SHA256='57575a9651e85bc1f934c8df0ec1ed2c69353b70cc8dcc4306df89017533d3fc'
RELEASED_METHOD='terminal_released_zero_walk_death_phase_unknown'
# Only this exact movement body has the bound non-emitting table/mod review.
RELEASED_SOURCE_IDS=frozenset((10020111,))
COVERAGE151_EVIDENCE='runs/analysis/full_tactics_001/coverage151/extension_evidence.json'
COVERAGE151_SHA256='8568d3eff82c41789795bbaf147a29f73ad8f331d57506dfee2e79c248c7630c'
ZERO_SNAPSHOT_METHOD='terminal_released_zero_snapshot_walk_death_phase_unknown'


def verify_evidence(root):
    extension_raw=(Path(root)/COVERAGE151_EVIDENCE).read_bytes()
    if hashlib.sha256(extension_raw).hexdigest()!=COVERAGE151_SHA256:
        return False
    extension=json.loads(extension_raw)
    if hashlib.sha256((Path(root)/extension['fixture']).read_bytes()).hexdigest()!=extension['fixture_sha256']:
        return False
    raw=(Path(root)/EVIDENCE).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=EVIDENCE_SHA256:
        return False
    item=json.loads(raw)
    legacy_valid = (item.get('version')==LEGACY_VERSION and item.get('method')==METHOD
            and item.get('source_internal_id')==27032020 and item.get('death_public_id')==17042
            and item.get('death_animation_id')==60502 and item.get('idle_internal_id')==10000000
            and item.get('max_missing_rows')==2 and item.get('max_total_span_s')==.151
            and item.get('observed_example_damage')=={'actor':'self','old':95,'new':0,'max_hp':2470}
            and item.get('phase_reconstructed') is False and item.get('death_completed') is False)
    raw=(Path(root)/RELEASED_EVIDENCE).read_bytes()
    if not legacy_valid or hashlib.sha256(raw).hexdigest()!=RELEASED_EVIDENCE_SHA256:
        return False
    item=json.loads(raw)
    review=item.get('nonattacking_source_review') or {}
    assessment=review.get('assessment') or {}
    return (item.get('version')==RELEASED_VERSION and item.get('method')==RELEASED_METHOD
            and set(item.get('source_internal_ids',()))==RELEASED_SOURCE_IDS
            and item.get('max_missing_rows')==1 and item.get('max_total_span_s')==.101
            and item.get('endpoint_internal_id')==60502
            and item.get('phase_reconstructed') is False and item.get('death_completed') is False
            and item.get('healing_is_reward') is False and item.get('terminal_tail_skipped') is False
            and assessment.get('animation_id')==10020111
            and assessment.get('recommendation')=='reviewed_finite_nonemitting_for_fixed_profile'
            and hashlib.sha256((Path(root)/review['evidence']).read_bytes()).hexdigest()==review.get('sha256')
            and hashlib.sha256((Path(root)/item['fixture']).read_bytes()).hexdigest()==item.get('fixture_sha256')
            and hashlib.sha256((Path(root)/item['scope_record']).read_bytes()).hexdigest()==item.get('scope_record_sha256'))


def _finite(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)


def _clock(slot, at, identity):
    return (slot.get('valid') is True and slot.get('animation_clock_observed') is True
            and slot.get('animation_internal_id')==identity and _finite(slot.get('sample_ended'))
            and 0 <= at-slot['sample_ended'] <= .075 and _finite(slot.get('animation_elapsed_seconds'))
            and _finite(slot.get('animation_duration_seconds')) and 0 <= slot['animation_elapsed_seconds'] < slot['animation_duration_seconds'])


def _released(item):
    state=item.get('input') or {}
    return state.get('enabled') is False and state.get('held')==[] and state.get('pending')=={} and not state.get('fault_reason')


def _event(events, *, kind, old, new, maximum, identity, start, end):
    if not (_finite(start) and _finite(end) and start <= end): return False
    return any(e.get('actor')=='self' and e.get('kind')==kind and e.get('old')==old and e.get('new')==new
               and e.get('max_hp')==maximum and e.get('identity')==identity and e.get('reliable_interval') is True
               and _finite(e.get('at')) and start <= e['at'] <= end for e in events or ())


def _resolve_legacy(before, missing, after, *, actor):
    """Preserve the original audited Light3 terminal transition unchanged."""
    rows=[before,*missing,after]
    if actor!='self' or len(missing)!=2 or any(not isinstance(x,dict) for x in rows): return None
    if any(not x.get('hp_micro_complete') or x.get('external_gap') for x in rows): return None
    if any(b.get('sequence')!=a.get('sequence')+1 or not _finite(a.get('at')) or not _finite(b.get('at')) or not 0 < b['at']-a['at'] <= .075 for a,b in zip(rows,rows[1:])): return None
    if after['at']-before['at']>.151: return None
    slots=[x.get('slot') or {} for x in rows]
    identity=slots[0].get('local_id')
    if identity is None or any(s.get('local_id')!=identity for s in slots): return None
    if any(s.get('valid') is not True or not _finite(s.get('sample_ended')) or not 0 <= item['at']-s['sample_ended'] <= .075
           for item,s in zip(rows,slots)): return None
    maximum=slots[0].get('max_hp'); previous_hp=slots[0].get('hp')
    if not (_clock(slots[0],before['at'],27032020) and _finite(maximum) and maximum>0
            and _finite(previous_hp) and 0<previous_hp<=maximum
            and slots[1].get('hp')==previous_hp and slots[1].get('max_hp')==maximum): return None
    if (slots[0].get('animation_a'),slots[0].get('animation_b')) != (27032010,27032020): return None
    if [(s.get('animation_a'),s.get('animation_b')) for s in slots[1:3]] != [(27032020,27032020),(17042,27032020)]: return None
    if any(s.get('animation_clock_observed') is not False or s.get('animation_internal_id') is not None for s in slots[1:3]): return None
    if not (_event(missing[1].get('hp_micro_events'),kind='damage',old=previous_hp,new=0,maximum=maximum,identity=identity,
                   start=missing[1].get('hp_micro_from_at'),end=missing[1].get('hp_micro_through_at'))
            and missing[1].get('zero_hp_observed_actors')==['self']): return None
    end=slots[-1]
    if (after.get('mode')!='death_draining' or not _released(after) or (end.get('animation_a'),end.get('animation_b'))!=(60502,60502)
            or not _clock(end,after['at'],10000000) or end.get('hp')!=maximum or end.get('max_hp')!=maximum
            or not _event(after.get('hp_micro_events'),kind='healing',old=0,new=maximum,maximum=maximum,identity=identity,
                          start=after.get('hp_micro_from_at'),end=after.get('hp_micro_through_at'))):
        return None
    return METHOD


def _resolve_released_zero_walk(before, missing, after, *, actor):
    """Scope one released clock hole after actual zero HP; never finish death."""
    rows=[before,*missing,after]
    if actor!='self' or len(missing)!=1 or any(not isinstance(x,dict) for x in rows): return None
    if any(x.get('hp_micro_complete') is not True or x.get('external_gap') for x in rows): return None
    if any(b.get('sequence')!=a.get('sequence')+1 or not _finite(a.get('at')) or not _finite(b.get('at'))
           or not 0 < b['at']-a['at'] <= .075 for a,b in zip(rows,rows[1:])): return None
    if after['at']-before['at']>.101: return None
    for i,row in enumerate(rows):
        start,end=row.get('hp_micro_from_at'),row.get('hp_micro_through_at')
        if not (_finite(start) and _finite(end) and 0 < end-start <= .075
                and end==row['at'] and (i==0 or start==rows[i-1]['hp_micro_through_at'])): return None
    slots=[x.get('slot') or {} for x in rows]
    identity=slots[0].get('local_id'); maximum=slots[0].get('max_hp'); bridge=slots[0].get('hp')
    # The normal snapshot and HP micro sampler are not an atomic read. In the
    # recorded151 trace the snapshot saw zero just before micro observed0->1.
    # Bind that exact event chain; never infer death from a heal or a floor1.
    zero_snapshot = (bridge == 0 and
        (slots[-1].get('animation_a'),slots[-1].get('animation_b')) == (5000,10000000))
    if zero_snapshot:
        first_events=[e for e in before.get('hp_micro_events',()) if e.get('actor')=='self']
        if len(first_events)!=2 or first_events[1].get('old')!=0 or first_events[1].get('new')!=1:
            return None
        bridge=1
    source=slots[0].get('animation_internal_id')
    if (identity is None or source not in RELEASED_SOURCE_IDS or before.get('mode')!='combat'
            or not _finite(maximum) or maximum<=0 or not _finite(bridge) or not 0<bridge<maximum): return None
    if any(s.get('valid') is not True or s.get('local_id')!=identity or s.get('max_hp')!=maximum
           or not _finite(s.get('sample_ended')) or not 0<=r['at']-s['sample_ended']<=.075
           for r,s in zip(rows,slots)): return None
    if not (_clock(slots[0],before['at'],source)
            and (slots[0].get('animation_a'),slots[0].get('animation_b'))==(17042,source)
            and before.get('zero_hp_observed_actors')==['self']): return None
    if any(row.get('mode')!='death_draining' or not _released(row) for row in rows[1:]): return None
    hole=slots[1]; end=slots[2]
    if (hole.get('animation_clock_observed') is not False or hole.get('animation_internal_id') is not None
            or hole.get('animation_elapsed_seconds') is not None or hole.get('animation_duration_seconds') is not None
            or (hole.get('animation_a'),hole.get('animation_b'))!=(10000000,source)
            or hole.get('hp')!=maximum or end.get('hp')!=maximum
            or (end.get('animation_a'),end.get('animation_b'))!=((5000,10000000) if zero_snapshot else (5002,source))
            or not _clock(end,after['at'],60502)): return None
    # Require the entire self event chain, not just an isolated healing or zero
    # label. Opponent events remain untouched and receive no scope exemption.
    chains=[[e for e in row.get('hp_micro_events',()) if e.get('actor')=='self'] for row in rows]
    if [len(c) for c in chains]!=[2,1,0]: return None
    damage,revive=chains[0]; heal=chains[1][0]
    old=damage.get('old')
    if not _finite(old) or not 0<old<=maximum: return None
    required=((before,damage,'damage',old,0),(before,revive,'healing',0,bridge),
              (missing[0],heal,'healing',bridge,maximum))
    if any(not _event([event],kind=kind,old=old,new=new,maximum=maximum,identity=identity,
                      start=row['hp_micro_from_at'],end=row['hp_micro_through_at'])
           for row,event,kind,old,new in required): return None
    if not damage['at']<revive['at']<heal['at']: return None
    return ZERO_SNAPSHOT_METHOD if zero_snapshot else RELEASED_METHOD


def resolve(before, missing, after, *, actor):
    """Accept only the two evidence-bound patterns; clocks stay unavailable."""
    return (_resolve_legacy(before,missing,after,actor=actor)
            or _resolve_released_zero_walk(before,missing,after,actor=actor))
