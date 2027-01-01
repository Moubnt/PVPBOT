"""CPU-only reactive-roll evidence and conservative operational classification.

Import has no game, network or model side effects. Rewards are never modified.
"""
from pathlib import Path
from collections import Counter
import bisect
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Mapping


@dataclass(frozen=True)
class MetricConfig:
    threat_distance_m: float = 1.65
    threat_facing_cosine: float = .5
    outcome_seconds: float = 2.
    minimum_displacement_m: float = .25

    def __post_init__(self):
        values=(self.threat_distance_m,self.threat_facing_cosine,self.outcome_seconds,self.minimum_displacement_m)
        if not (all(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) for v in values)
                and 0 < self.threat_distance_m < 20 and -1 <= self.threat_facing_cosine <= 1
                and .1 <= self.outcome_seconds <= 10 and 0 < self.minimum_displacement_m < 10):
            raise ValueError('invalid public operational metric parameters')


def classify_evidence(evidence: Mapping, config: MetricConfig = MetricConfig()):
    """Classify one unique observed attack chain, retaining unknown coverage.

    Input is explicit observable evidence, not an actor reward. A prior roll's
    recovery alone is never preemptive protection. Iframe/displacement success
    uses a public threat proxy and complete real no-damage outcome, not a
    counterfactual promise that the attack would otherwise have hit.
    """
    def result(bucket, reason, support=None):
        return {'bucket':bucket,'reason':reason,'confirmed_reactive':bucket in
                ('confirmed_reactive_iframe','confirmed_reactive_displacement'),
                'support':support,'operational_proxy_not_counterfactual_proof':True}
    if evidence.get('family') != 'R1':
        return result('unknown_attack_family','kept_in_denominator_but_current_R1_semantics_do_not_cover_family')
    if not evidence.get('onset_known'):
        return result('unknown_onset','attack_exists_but_start_interval_or_alignment_unreliable')
    if not evidence.get('target_complete') or not evidence.get('outcome_complete'):
        return result('unknown_coverage','target_or_real_HP_outcome_incomplete')
    damage=evidence.get('damage')
    if damage is None or not math.isfinite(damage) or damage < 0:
        return result('unknown_coverage','invalid_damage_evidence')
    if damage > 0:
        if evidence.get('other_attack_in_outcome'):
            return result('unknown_multiple_threat_damage','real_damage_preserved_but_multiple_threats_prevent_this_attack_classification')
        return result('injured','real_damage_in_complete_single_threat_outcome')
    supported=[];cached=[];uncertain=[]
    for roll in evidence.get('rolls',[]):
        pre=roll.get('pre_roll_threat')
        near=bool(pre and pre.get('valid') and pre['distance_m']<=config.threat_distance_m
                  and pre['facing_cosine']>=config.threat_facing_cosine)
        protection=roll.get('iframe_overlap') or roll.get('displacement_proxy')
        if not near or not protection:continue
        if not strict_order(evidence['attack_interval'],roll['interval']):
            uncertain.append(roll);continue
        if not roll.get('request_after_observation'):
            cached.append(roll);continue
        if not roll.get('cache_excluded'):
            cached.append(roll);continue
        supported.append(roll)
    if supported:
        if evidence.get('preemptive_iframe_protection'):
            return result('unknown_mixed_protection','both_earlier_roll_and_later_roll_cover_observed_attack_windows')
        chosen=supported[0]
        return result('confirmed_reactive_iframe' if chosen.get('iframe_overlap') else 'confirmed_reactive_displacement',
                      'enemy_first_all_possible_input_origins_after_observation_later_roll_near_threat_complete_no_damage',chosen)
    if evidence.get('preemptive_iframe_protection'):
        return result('preemptive_roll','earlier_actual_roll_iframe_overlaps_attack_not_merely_old_roll_recovery')
    if cached:
        return result('unknown_cached_input','later_roll_cannot_be_bound_to_post_observation_request_excluding_old_inputs')
    if uncertain or evidence.get('overlapping_onset_protection'):
        return result('unknown_order','attack_and_protective_roll_start_intervals_overlap_or_roll_not_later')
    if evidence.get('distance_whiff_proxy'):
        return result('distance_whiff_proxy','already_outside_public_threat_proxy_before_any_reactive_displacement')
    return result('unknown_no_dodge_evidence','no_confirmed_protection_or_displacement_evidence')

R1={27032000,27032010,27032020,27032030,27032040,27032050}
CRITICAL={27031710,27031719}
DF_R1=R1|{27032300}
DF_ROLL_IDS=(27110,27111,27112,27113)
DF_SCOPE_EVIDENCE='runs/d_coverage_audit/fixed_scope_v3_3_evidence.json'
DF_SCOPE_SHA256='ad86b3d90dfbcf0a9bf06d9052a7df1c54f3238a0469d31d5c08eaf9704aa5f4'

def strict_order(attack_interval,roll_interval):
    """Intervals conservatively span previous read start to current read end."""
    return valid_interval(attack_interval) and valid_interval(roll_interval) and attack_interval[1] < roll_interval[0]


def valid_interval(interval):
    return (isinstance(interval,(list,tuple)) and len(interval)==2
        and all(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) for v in interval)
        and interval[0]<interval[1])

def onset_interval(previous,current,slot):
    """Non-atomic reads cannot guarantee the previous value until read end."""
    before=previous['slots'][slot];after=current['slots'][slot]
    lower=before.get('read_started',before.get('sample_started',previous.get('read_started',previous.get('monotonic'))))
    upper=after.get('read_ended',after.get('sample_ended'))
    return [lower,upper]


def collect_candidates(trial,rows,transitions,inputs,describe,*,outcome_seconds=2.,r1_ids=R1,roll_ids=(27110,)):
    """Return all observed attacks, plus forward-only R1 timing/coverage candidates.

    describe(id) supplies local immutable table attributes. No I/O in this function.
    An absent/cache-ambiguous request-to-animation mapping is never repaired by
    choosing the nearest request. The caller must not report candidates as success.
    """
    times=[r['read_ended'] for r in rows]
    attacks=trial['observed']['enemy_attack_onsets'];rolls=trial['observed']['roll_onsets']
    requests=[t for t in transitions if t['action']['sampled_action'][2]==1]
    out=[]
    for attack in attacks:
        item={'attack':attack,'episode_id':trial['episode']['episode_id'],
              'stratum':'R1' if attack['id'] in r1_ids else 'Backstab' if attack['id']==27031710 else 'Backstab_Whiff' if attack['id']==27031719 else 'other',
              'certified_success':None,'not_final_denominator':'Animation instances are not unique input attacks; missing/censored instances remain unknown.'}
        if attack['id'] not in r1_ids:
            item['classification']='separate_attack_family_not_R1_candidate';out.append(item);continue
        idx=bisect.bisect_left(times,attack['at']);current=rows[idx]
        if idx==0:
            item['classification']='attack_onset_interval_missing';out.append(item);continue
        a_interval=onset_interval(rows[idx-1],current,1)
        if not valid_interval(a_interval):
            item['classification']='non_atomic_attack_interval_unknown';out.append(item);continue
        desc=describe(attack['id']);windows=desc.get('attack_windows',[])
        final_phase=max((w['end_seconds'] for w in windows),default=None)
        complete=None;last_phase=None;loss=None;last_at=rows[idx-1]['read_ended']
        for j in range(idx,len(rows)):
            enemy=rows[j]['slots'][1];phase=enemy.get('animation_elapsed_seconds');duration=enemy.get('animation_duration_seconds')
            valid=(enemy.get('valid') and enemy.get('animation_clock_observed') is True
                and isinstance(phase,(int,float)) and isinstance(duration,(int,float))
                and math.isfinite(phase) and 0<=phase<duration
                and 0<=rows[j]['read_ended']-enemy.get('sample_ended',-1)<=.1
                and 0<rows[j]['read_ended']-last_at<=.075)
            if (not valid or enemy.get('animation_internal_id')!=attack['id']
                    or last_phase is not None and phase+.025<last_phase):
                loss={'sequence':rows[j]['sequence'],'at':rows[j]['read_ended'],'id':enemy.get('animation_internal_id'),'clock_valid':bool(valid)};break
            last_phase=phase;last_at=rows[j]['read_ended']
            if final_phase is not None and phase>=final_phase:
                complete=j;break
        end_index=complete if complete is not None else (bisect.bisect_left(times,loss['at']) if loss else len(rows)-1)
        through=times[end_index]
        # Include uncertain onset's entire actual ledger edge, never erase earlier injury.
        start=rows[idx-1]['read_ended']
        edges=[t for t in transitions if start<t['after']['sampled_at']<=through]
        hp_complete=bool(edges and edges[0]['before']['sampled_at']==start and edges[-1]['after']['sampled_at']==through
            and all(t.get('trainable') and not t.get('terminal_hp_incomplete') and t['before']['valid'] and t['after']['valid'] for t in edges)
            and all(a['after']['sampled_at']==b['before']['sampled_at'] for a,b in zip(edges,edges[1:])))
        hp=[h for t in edges for h in t.get('hp_events',[]) if h.get('actor')=='self' and h.get('scope')=='combat']
        damage=sum(h['amount'] for h in hp if h['kind']=='damage')
        own=current['slots'][0]
        prior_roll=(own.get('animation_internal_id') in roll_ids or rows[idx-1]['slots'][0].get('animation_internal_id') in roll_ids
                    or own.get('roll_iframe_effect_present') is True or own.get('dodging_action_flag') is True)
        candidates=[]
        for roll in rolls:
            if not attack['at']<roll['at']<=through:continue
            ri=bisect.bisect_left(times,roll['at'])
            if ri==0:continue
            interval=onset_interval(rows[ri-1],rows[ri],0)
            if not valid_interval(interval):continue
            before_roll=[r for r in rolls if r['at']<roll['at']]
            prior_observed=before_roll[-1]['at'] if before_roll else times[0]
            possible=[]
            for t in requests:
                act=t['action'];aid=act['action_id']
                # A preceding observed roll is NOT a verified buffer-consumption boundary.
                if not act['sampled_at']<=interval[1]:continue
                keys=[e for e in inputs if e.get('event')=='key_event' and e.get('request_id')==aid and e.get('key')=='space'
                      and e.get('monotonic',float('inf'))<=interval[1]]
                presses=[e for e in keys if e.get('operation')=='press']
                releases=[e for e in keys if e.get('operation')=='release']
                if not presses:continue
                saw_attack=(t['before']['sampled_at']>=attack['at'] and t['before']['episode_id']==trial['episode']['episode_id'])
                possible.append({'action_id':aid,'from_sample_id':act['from_sample_id'],'before_sample_at':t['before']['sampled_at'],
                    'sampled_at':act['sampled_at'],'observed_attack_in_policy_input':saw_attack,
                    'space_press_events':presses,'space_release_events':releases,
                    'press_strictly_after_attack_upper':all(e['monotonic']>a_interval[1] for e in presses),
                    'keys_fit_before_roll_upper':bool(releases) and max(e['monotonic'] for e in releases)<=interval[1],
                    'physical_release_before_roll_lower':bool(releases) and max(e['monotonic'] for e in releases)<interval[0]})
            qualifying=[p for p in possible if p['observed_attack_in_policy_input'] and p['press_strictly_after_attack_upper'] and p['keys_fit_before_roll_upper']]
            earlier=[p for p in possible if not p['observed_attack_in_policy_input'] or not p['press_strictly_after_attack_upper']]
            candidates.append({'roll':roll,'onset_interval':interval,'strictly_after_enemy_onset_interval':strict_order(a_interval,interval),
                'all_actual_requests_since_bout_baseline':possible,'previous_observed_roll_at_not_consumption_boundary':prior_observed,
                'post_observation_request_candidates':qualifying,
                'pre_attack_or_unseen_request_candidates':earlier,'request_to_animation_binding_proven':False,
                'cache_clear_proven':False,'not_nearest_matching':True})
        active=[r for r in rows[idx:end_index+1] if r['slots'][1].get('animation_internal_id')==attack['id']
                and r['slots'][1].get('animation_clock_observed') is True
                and any(w['start_seconds']<=r['slots'][1].get('animation_elapsed_seconds',-1)<w['end_seconds'] for w in windows)]
        pre_rolls=[r for r in rolls if r['at']<=attack['at']]
        after_timing=[r for r in candidates if r['strictly_after_enemy_onset_interval'] and r['post_observation_request_candidates']]
        flags=[]
        if complete is None:flags.append('target_attack_windows_not_fully_observed')
        if not hp_complete:flags.append('HP_interval_incomplete')
        if prior_roll:flags.append('preexisting_roll_or_dodge_state_at_enemy_onset')
        if not after_timing:flags.append('no_strict_after_onset_roll_with_after_observation_physical_request')
        if any(r['pre_attack_or_unseen_request_candidates'] for r in after_timing):flags.append('pre_attack_requests_may_be_cached')
        if damage:flags.append('damage_observed_in_complete_or_censored_context')
        flags.extend(['request_to_animation_binding_unproven','actual_hit_geometry_unproven','peer_attack_opportunity_unverified'])
        item.update(attack_onset_interval=a_interval,previous_observed_roll=None if not pre_rolls else pre_rolls[-1],
            preexisting_roll_or_dodge_state=prior_roll,table_final_attack_phase=final_phase,
            table_attack_windows=windows,target_attack_complete=None if complete is None else {'sequence':rows[complete]['sequence'],'at':through,'phase':last_phase},
            target_lost_before_completion=loss,hp_window=[start,through],hp_complete=hp_complete,hp_damage=damage,hp_events=hp,
            following_actual_roll_candidates=candidates,after_order_and_physical_request_candidates=len(after_timing),
            temporal_no_damage_candidate=bool(complete is not None and hp_complete and damage==0 and after_timing),
            no_preexisting_roll_context=not prior_roll,
            ambiguity=flags,classification='candidate_audit_only_not_certified_success',
            active_observed_sample_refs=[{'sequence':r['sequence'],'at':r['read_ended'],
                 'distance':math.hypot(r['slots'][0]['position_x']-r['slots'][1]['position_x'],r['slots'][0]['position_z']-r['slots'][1]['position_z']),
                 'self_id':r['slots'][0].get('animation_internal_id'),'self_phase':r['slots'][0].get('animation_elapsed_seconds'),
                 'dodging_flag':r['slots'][0].get('dodging_action_flag'),'iframe_effect_present':r['slots'][0].get('roll_iframe_effect_present')}
                 for r in active],transition_refs=[t['transition_id'] for t in edges])
        # Preserve the earlier clip-audit's 2s outcome context too. It is not a
        # prediction or denominator trim, and may contain another attack.
        follow_index=bisect.bisect_left(times,attack['at']+outcome_seconds)
        if complete is not None:follow_index=max(follow_index,complete)
        if follow_index>=len(rows):
            item['outcome_followup']={'complete':False,'requested_seconds':outcome_seconds,'reason':'same_bout_ended_before_requested_followup'}
        else:
            follow_end=times[follow_index]
            follow_edges=[t for t in transitions if start<t['after']['sampled_at']<=follow_end]
            ok=bool(follow_edges and follow_edges[0]['before']['sampled_at']==start and follow_edges[-1]['after']['sampled_at']==follow_end
                and all(t.get('trainable') and not t.get('terminal_hp_incomplete') and t['before']['valid'] and t['after']['valid'] for t in follow_edges)
                and all(a['after']['sampled_at']==b['before']['sampled_at'] for a,b in zip(follow_edges,follow_edges[1:])))
            follow_hp=[h for t in follow_edges for h in t.get('hp_events',[]) if h.get('actor')=='self' and h.get('scope')=='combat']
            follow_damage=sum(h['amount'] for h in follow_hp if h['kind']=='damage')
            item['outcome_followup']={'complete':ok,'requested_seconds':outcome_seconds,'window':[start,follow_end],'damage':follow_damage,'hp_events':follow_hp,
                'other_observed_attack_onsets':[a for a in attacks if attack['at']<a['at']<=follow_end],
                'backstab_internal_AB_overlap_sequences':[r['sequence'] for r in rows[idx:follow_index+1]
                    if any(r['slots'][1].get(k) in CRITICAL for k in ('animation_internal_id','animation_a','animation_b'))],
                'transition_refs':[t['transition_id'] for t in follow_edges]}
        item['temporal_full_outcome_no_damage_candidate']=bool(item['temporal_no_damage_candidate']
            and item['outcome_followup']['complete'] and item['outcome_followup']['damage']==0)
        out.append(item)
    return out


def _geometry(row):
    own,enemy=row['slots']
    try:
        dx,dz=own['position_x']-enemy['position_x'],own['position_z']-enemy['position_z']
        norm=math.hypot(enemy['facing_x'],enemy['facing_z']);distance=math.hypot(dx,dz)
        valid=(all(s.get('valid') is True and 0<=row['read_ended']-s['sample_ended']<=.075 for s in (own,enemy))
               and all(math.isfinite(v) for v in (dx,dz,norm,distance)) and norm>.1 and distance>1e-6)
        return {'valid':bool(valid),'distance_m':distance,
            'facing_cosine':(dx*enemy['facing_x']+dz*enemy['facing_z'])/(distance*norm) if valid else 0.,
            'sequence':row['sequence'],'at':row['read_ended'],
            'self_position':[own['position_x'],own['position_z']], 'enemy_position':[enemy['position_x'],enemy['position_z']]}
    except (KeyError,TypeError,ZeroDivisionError):
        return {'valid':False,'sequence':row.get('sequence'),'at':row.get('read_ended')}


def _roll_instances(rows,roll_ids=(27110,)):
    from scripts.analyze_roll_trials import AnimationEvents
    detector=AnimationEvents();instance=None;out={}
    for row in rows:
        state=detector.observe(row['slots'][0],row['read_ended'])
        if not state['known'] or state['id'] not in roll_ids:instance=None
        elif state['onset']:instance=row['sequence']
        elif state['censored']:instance=None
        out[row['sequence']]=instance
    return out


def summarize_bout_roll_support(rows,inputs,transitions,*,episode_id,roll_ids=(27110,)):
    """Independent learner-local observation diagnostics, never attack pairing.

    Unknown clocks remain explicit intervals. Zero observed onsets cannot prove
    that no physical roll occurred between samples or inside unknown coverage.
    This function neither invokes nor changes the success classifier.
    """
    from scripts.analyze_roll_trials import AnimationEvents
    if not rows:raise ValueError('bout roll support needs actual observation rows')
    detector=AnimationEvents();previous=None;open_unknown=None
    onsets=[];censored=[];raw_roll_rows=[];known_roll_rows=[];state_rows=[];outside_profile=[]
    unknown_rows=[];unknown_windows=[];gaps=[];identity_changes=[]
    for row in rows:
        now,seq=row['read_ended'],row['sequence'];slot=row['slots'][0]
        state=detector.observe(slot,now)
        if previous is not None:
            reasons=[]
            if row.get('external_gap'):reasons.append('external_gap')
            if not 0 < now-previous['read_ended'] <= .075:reasons.append('control_time_gap')
            if seq!=previous['sequence']+1:reasons.append('missing_or_repeated_sequence')
            if reasons:gaps.append(dict(previous_sequence=previous['sequence'],sequence=seq,
                from_at=previous['read_ended'],through_at=now,reasons=reasons,filled=False))
            if slot.get('local_id')!=previous['slots'][0].get('local_id'):
                identity_changes.append(dict(previous_sequence=previous['sequence'],sequence=seq))
        elif row.get('external_gap'):
            gaps.append(dict(previous_sequence=None,sequence=seq,from_at=None,through_at=now,
                             reasons=['baseline_external_gap'],filled=False))
        if not state['known']:
            unknown_rows.append(seq)
            if open_unknown is None:
                open_unknown=dict(previous_sequence=None if previous is None else previous['sequence'],
                    from_at=None if previous is None else previous['slots'][0].get('read_started',
                        previous['slots'][0].get('sample_started',previous['read_ended'])),
                    unknown_sequences=[],next_reliable_sequence=None,through_at=now,
                    left_censored=previous is None,right_censored=True,phase_filled=False)
            open_unknown['unknown_sequences'].append(seq);open_unknown['through_at']=now
        elif open_unknown is not None:
            open_unknown.update(next_reliable_sequence=seq,through_at=now,right_censored=False)
            unknown_windows.append(open_unknown);open_unknown=None
        if slot.get('animation_internal_id') in set(roll_ids)|set(DF_ROLL_IDS):
            raw_roll_rows.append(seq)
            if slot.get('animation_internal_id') not in roll_ids:outside_profile.append(seq)
        if state['known'] and state['id'] in roll_ids:
            known_roll_rows.append(seq)
            if state['onset']:
                onsets.append(dict(sequence=seq,id=state['id'],phase_s=state['phase'],kind=state['kind'],
                    interval=onset_interval(previous,row,0),sampled_at=now))
            elif state['censored']:
                censored.append(dict(sequence=seq,id=state['id'],phase_s=state['phase'],sampled_at=now,
                    at_bout_baseline=previous is None,added_to_onset_count=False))
        if slot.get('valid') is True and (
                slot.get('dodging_action_flag') is True or
                slot.get('roll_iframe_effect_observed') is True and slot.get('roll_iframe_effect_present') is True):
            state_rows.append(seq)
        previous=row
    if open_unknown is not None:unknown_windows.append(open_unknown)
    actions=[t['action'] for t in transitions if t['before']['episode_id']==episode_id]
    action_ids={a['action_id'] for a in actions}
    presses=[p for p in inputs if p.get('event')=='key_event' and p.get('operation')=='press'
        and p.get('key')=='space' and p.get('request_id') in action_ids
        and rows[0]['read_ended']<=p['monotonic']<=rows[-1]['read_ended']]
    return dict(schema='bout_roll_support_v1',episode_id=episode_id,
        classification_scope='whole_bout_learner_observations_not_paired_attack_outcomes',
        roll_ids=list(roll_ids),observation_range=[rows[0]['sequence'],rows[-1]['sequence']],
        sampled_roll_requests=sum(a['sampled_action'][2]==1 for a in actions),
        physical_Space_press_count=len(presses),physical_Space_press_refs=[
            {k:p.get(k) for k in ('event_seq','monotonic','request_id')} for p in presses],
        physical_press_is_game_acceptance=False,
        observed_roll_onsets_lower_bound=len(onsets),observed_roll_onsets=onsets,
        raw_roll_ID_row_count=len(raw_roll_rows),raw_roll_ID_sequences=raw_roll_rows,
        out_of_profile_directional_roll_sequences=outside_profile,
        known_roll_clock_row_count=len(known_roll_rows),roll_clock_censored_entries=censored,
        other_roll_state_sequences=state_rows,
        own_clock_coverage=dict(unknown_sequences=unknown_rows,unknown_windows=unknown_windows,
            control_gap_windows=gaps,identity_changes=identity_changes,
            sampled_clock_complete=not unknown_rows and not gaps and not identity_changes),
        no_observed_roll_support_in_bout=not onsets and not raw_roll_rows and not state_rows,
        absence_of_any_actual_roll_proven=False,confirmed_success_count_modified=False,
        limitations=['Space is an input-call record, not a game buffer acceptance receipt.',
            'No observed roll support is not proof of zero actual rolls or of failed attacks.',
            'Baseline/clock-censored roll entries and other observed dodge states prevent a no-support label.',
            'No cross-machine timestamp subtraction, cache clearance, attack correspondence or new success is inferred.'])


def build_operational_evidence(item,trial,rows,inputs,describe,config=MetricConfig(),*,clean_reset_baseline=False,roll_ids=(27110,)):
    """Convert retained source rows to classifier evidence, never change rewards."""
    family=item['stratum'];follow=item.get('outcome_followup',{})
    evidence={'family':family,'onset_known':valid_interval(item.get('attack_onset_interval')),
        'attack_interval':item.get('attack_onset_interval'),'target_complete':bool(item.get('target_attack_complete') and item.get('hp_complete')),
        'outcome_complete':bool(follow.get('complete')),'damage':follow.get('damage'),
        'other_attack_in_outcome':bool(follow.get('other_observed_attack_onsets')),'rolls':[],
        'preemptive_iframe_protection':False,'distance_whiff_proxy':False,
        'clean_reset_baseline':clean_reset_baseline}
    if family!='R1' or not evidence['onset_known']:return evidence
    byseq={r['sequence']:r for r in rows};times=[r['read_ended'] for r in rows]
    onset=item['attack'];start_index=bisect.bisect_left(times,onset['at'])
    onset_geometry=_geometry(rows[start_index]);evidence['onset_geometry']=onset_geometry
    instances=_roll_instances(rows,roll_ids)
    mandatory={aid:[w for w in describe(aid).get('iframes',[]) if not w.get('optional')] for aid in roll_ids}
    active=[byseq[r['sequence']] for r in item.get('active_observed_sample_refs',[]) if r['sequence'] in byseq]
    observed_rolls={r['sequence']:r for r in trial['observed']['roll_onsets']}
    earlier_protection=[];overlapping_protection=[]
    for row in active:
        instance=instances[row['sequence']];raw=row['slots'][0];phase=raw.get('animation_elapsed_seconds')
        if instance not in observed_rolls or not isinstance(phase,(int,float)):continue
        if not any(w['start_seconds']<=phase<w['end_seconds'] for w in mandatory.get(raw.get('animation_internal_id'),[])):continue
        prior=observed_rolls[instance];ri=bisect.bisect_left(times,prior['at'])
        if ri:
            interval=onset_interval(rows[ri-1],rows[ri],0)
            support={'active_sequence':row['sequence'],'roll_sequence':instance,'phase':phase,'roll_interval':interval}
            if strict_order(interval,item['attack_onset_interval']):earlier_protection.append(support)
            elif not strict_order(item['attack_onset_interval'],interval):overlapping_protection.append(support)
    onset_near=bool(onset_geometry['valid'] and onset_geometry['distance_m']<=config.threat_distance_m
                    and onset_geometry['facing_cosine']>=config.threat_facing_cosine)
    evidence['preemptive_iframe_protection']=bool(earlier_protection and onset_near)
    evidence['earlier_iframe_support']=earlier_protection
    evidence['overlapping_onset_protection']=bool(overlapping_protection and onset_near)
    evidence['overlapping_onset_iframe_support']=overlapping_protection
    # No finite game-buffer expiry is invented. Every possible physical origin
    # since the verified reset must be observed-enemy-first; no unique owner needed.
    prior_pulses=[e for e in inputs if e.get('event')=='key_event' and e.get('key')=='space'
                  and e.get('operation')=='press' and trial['episode']['started_at']<=e['monotonic']<=item['attack_onset_interval'][1]]
    evidence['pre_attack_physical_pulses']=prior_pulses
    for candidate in item.get('following_actual_roll_candidates',[]):
        pre=[r for r in rows[start_index:] if r['slots'][0]['sample_ended']<=candidate['onset_interval'][0]
             and r['read_ended']<=candidate['roll']['at'] and r['slots'][1].get('animation_clock_observed') is True
             and r['slots'][1].get('animation_internal_id')==onset['id']]
        geometry=_geometry(pre[-1]) if pre else None
        matching=[r for r in active if instances[r['sequence']]==candidate['roll']['sequence']]
        iframe=[{'sequence':r['sequence'],'at':r['read_ended'],'phase':r['slots'][0]['animation_elapsed_seconds']}
                for r in matching if any(w['start_seconds']<=r['slots'][0]['animation_elapsed_seconds']<w['end_seconds']
                    for w in mandatory.get(r['slots'][0].get('animation_internal_id'),[]))]
        displacement=[]
        if geometry and geometry['valid']:
            for r in matching:
                g=_geometry(r)
                if not g['valid']:continue
                dx=g['self_position'][0]-geometry['self_position'][0];dz=g['self_position'][1]-geometry['self_position'][1]
                away_x=geometry['self_position'][0]-geometry['enemy_position'][0];away_z=geometry['self_position'][1]-geometry['enemy_position'][1]
                away=(dx*away_x+dz*away_z)/geometry['distance_m']
                if away>=config.minimum_displacement_m and g['distance_m']>config.threat_distance_m:
                    displacement.append({**g,'own_away_displacement_m':away,'reference_sequence':geometry['sequence']})
        requests=candidate['post_observation_request_candidates']
        unique=bool(len(requests)==1 and len(candidate['all_actual_requests_since_bout_baseline'])==1
                    and requests[0].get('physical_release_before_roll_lower'))
        all_pulses=[e for e in inputs if e.get('event')=='key_event' and e.get('key')=='space'
            and e.get('operation')=='press' and trial['episode']['started_at']<=e['monotonic']<=candidate['onset_interval'][1]]
        origins={r['action_id']:r for r in candidate['all_actual_requests_since_bout_baseline']}
        all_origins_after=bool(all_pulses and all(p.get('request_id') in origins
            and origins[p['request_id']]['observed_attack_in_policy_input']
            and origins[p['request_id']]['press_strictly_after_attack_upper'] for p in all_pulses))
        evidence['rolls'].append({'interval':candidate['onset_interval'],'roll_sequence':candidate['roll']['sequence'],
            'pre_roll_threat':geometry,'request_after_observation':bool(requests),
            'request_binding_unique_diagnostic_only':unique,'cache_excluded':bool(clean_reset_baseline and all_origins_after),
            'all_physical_pulses_since_reset_bout_baseline':all_pulses,
            'all_possible_input_origins_after_observation':all_origins_after,
            'cache_exclusion_rule':'verified reset + every physical Space pulse through this roll upper bound maps to an observed-enemy-first policy request; multiple after-observation requests allowed; previous observed roll is not a consumption boundary',
            'iframe_overlap':bool(iframe),'iframe_support':iframe,'displacement_proxy':bool(displacement),
            'displacement_support':displacement,'request_evidence':candidate})
    near_later=any(r['pre_roll_threat'] and r['pre_roll_threat']['valid'] and r['pre_roll_threat']['distance_m']<=config.threat_distance_m
                   and r['pre_roll_threat']['facing_cosine']>=config.threat_facing_cosine for r in evidence['rolls'])
    evidence['distance_whiff_proxy']=bool(onset_geometry['valid'] and onset_geometry['distance_m']>config.threat_distance_m and not near_later)
    return evidence


def extract_attack_existence(rows,slot,*,attack_ids=None):
    """Separate attack existence from precisely observable attack onset."""
    from scripts.analyze_roll_trials import AnimationEvents
    detector=AnimationEvents();last=None;events=[];censored=[]
    attack_ids=R1|CRITICAL if attack_ids is None else attack_ids
    for row in rows:
        state=detector.observe(row['slots'][slot],row['read_ended'])
        if not state['known']:continue
        state={**state,'sequence':row['sequence'],'identity':row['slots'][slot].get('local_id')}
        if state['id'] in attack_ids:
            new=bool(last and last['identity']==state['identity'] and (last['id']!=state['id'] or state['phase']+.025<last['phase']))
            if new:events.append({'current':state,'previous_reliable':last,'strict_onset':state['onset'],
                                  'existence_only_if_gap':not state['onset']})
            if state['censored']:censored.append({'previous_reliable':last,'current':state,'extra_attack_lower_bound':int(new),
                'left_censored_at_bout_baseline':last is None,
                'continuation_compatible_not_proof_of_no_hidden_activity':not new})
        last=state
    return events,censored


def animation_coverage(rows,slot,*,attack_ids=None):
    """Whole-bout clock coverage for cross-machine identity-list ambiguity."""
    from scripts.analyze_roll_trials import AnimationEvents
    detector=AnimationEvents();unknown=[];gaps=[];last=None;first=None
    for row in rows:
        state=detector.observe(row['slots'][slot],row['read_ended'])
        if first is None:first=state
        if not state['known']:unknown.append(row['sequence'])
        if last is not None and not 0<row['read_ended']-last<=.075:gaps.append(row['sequence'])
        last=row['read_ended']
    left=bool(first and first.get('id') in (R1|CRITICAL if attack_ids is None else attack_ids))
    return {'complete_for_identity_correspondence':bool(rows and not unknown and not gaps and not left),
        'unknown_clock_sequences':unknown,'sample_gap_sequences':gaps,'left_censored_attack_present':left}


def associate_observed_attacks(peer_events,local_events,peer_censored,local_censored,*,legacy_complete=False):
    """DF_v3 observed-list compatibility, never hidden-event or input ownership.

    The only new partial case is one explicitly observed left-censored initial
    attack. Repeated-ID deletion alternatives or internal differences fail
    closed. New compatible suffixes cannot certify physical correspondence.
    """
    pids=[e['current']['id'] for e in peer_events]
    lids=[e['current']['id'] for e in local_events]
    mapping={e['current']['sequence']:dict(status='unknown_observed_list_mismatch',
        local_event=None,confirmation_eligible=False,unique_in_observed_lists=False)
        for e in peer_events}
    if pids==lids:
        for p,l in zip(peer_events,local_events):
            mapping[p['current']['sequence']]=dict(status='observed_lists_compatible',local_event=l,
                confirmation_eligible=bool(legacy_complete),unique_in_observed_lists=True,
                basis='same_explicit_round_equal_ordered_observed_ID_lists_not_physical_identity_proof')
        return mapping
    left=[e for e in local_censored if e.get('left_censored_at_bout_baseline')]
    peer_left=[e for e in peer_censored if e.get('left_censored_at_bout_baseline')]
    deletions=[i for i in range(len(pids)) if pids[:i]+pids[i+1:]==lids]
    if (len(pids)!=len(lids)+1 or not lids or len(left)!=1 or peer_left
            or left[0]['current']['id']!=pids[0] or deletions!=[0]):
        if len(deletions)>1:
            for item in mapping.values():item['status']='unknown_repeated_ID_correspondence'
        return mapping
    mapping[peer_events[0]['current']['sequence']]=dict(status='unknown_initial_left_censored',
        local_event=None,confirmation_eligible=False,unique_in_observed_lists=True,
        local_censored_entry=left[0],basis='peer_attack_exists_but_learner_has_no_pre_onset_observation')
    for p,l in zip(peer_events[1:],local_events):
        mapping[p['current']['sequence']]=dict(status='observed_suffix_compatible',local_event=l,
            confirmation_eligible=False,unique_in_observed_lists=True,
            basis='one_explicit_initial_left_censored_attack_and_unique_observed_list_deletion',
            limitation='only_observed_sequence_compatibility_hidden_events_or_physical_identity_not_certified')
    return mapping


def attack_window_coverage(rows,slot,event,*,seconds=2.):
    """Localize clock evidence using only this host's onset and follow-up time."""
    from scripts.analyze_roll_trials import AnimationEvents
    prior=(event.get('previous_reliable') or {}).get('sequence')
    index=next((i for i,r in enumerate(rows) if r['sequence']==prior),None)
    target=event['current']['at']+seconds
    end=next((i for i,r in enumerate(rows) if r['read_ended']>=target),None)
    if index is None or end is None or end<=index:
        return dict(complete=False,reason='local_onset_or_followup_range_missing',
            unknown_clock_sequences=[],sample_gap_sequences=[],identity_change_sequences=[])
    selected=rows[index:end+1];detector=AnimationEvents();unknown=[];gaps=[];identities=[];last=None
    identity=selected[0]['slots'][slot].get('local_id')
    for row in selected:
        state=detector.observe(row['slots'][slot],row['read_ended'])
        if not state['known']:unknown.append(row['sequence'])
        if state.get('identity_changed') or row['slots'][slot].get('local_id')!=identity:identities.append(row['sequence'])
        if row.get('external_gap') or last is not None and not 0<row['read_ended']-last<=.075:
            gaps.append(row['sequence'])
        last=row['read_ended']
    return dict(complete=bool(event.get('strict_onset') and not unknown and not gaps and not identities),
        range_sequences=[selected[0]['sequence'],selected[-1]['sequence']],
        window=[selected[0]['read_ended'],selected[-1]['read_ended']],
        unknown_clock_sequences=unknown,sample_gap_sequences=gaps,identity_change_sequences=identities,
        reason='local_host_only_onset_to_followup_clock_audit_not_cross_host_time_alignment')


def classify_associated_evidence(evidence,association,config=MetricConfig()):
    """Keep native local facts separate; compatibility never grants success."""
    local=classify_evidence(evidence,config)
    if association['status']=='unknown_initial_left_censored':
        final=dict(bucket='unknown_initial_left_censored',reason='learner_initial_attack_onset_censored',confirmed_reactive=False)
    elif association.get('local_event') is None:
        final=dict(bucket='unknown_cross_machine_alignment',reason=association['status'],confirmed_reactive=False)
    elif local['confirmed_reactive'] and not association.get('confirmation_eligible'):
        final=dict(bucket='unknown_association_not_certified',
            reason='local_protection_conditions_do_not_certify_new_partial_cross_machine_correspondence',confirmed_reactive=False)
    else:final=local.copy()
    return local,final


def merge_one_input_chain(events,*,r1_ids=R1):
    """Only the verified Whiff鈫払ackstab transition is merged automatically."""
    if [e['current']['id'] for e in events]==[27031719,27031710]:
        return [{'events':list(events),'family':'Backstab_chain','merged_whiff_backstab':True}]
    return [{'events':[e],'family':'R1' if e['current']['id'] in r1_ids else 'Backstab' if e['current']['id']==27031710 else 'Backstab_Whiff' if e['current']['id']==27031719 else 'other',
             'merged_whiff_backstab':False} for e in events]


def group_observed_attack_chains(events,presses,*,r1_ids=R1):
    """Denominator lower bound from visible stages, never nearest input buckets.

    A directly observed Whiff→Backstab progression can represent one attempt.
    Its lower bound stays one even if a second pulse occurred between stages;
    absent a proven game-buffer mapping, the one-vs-two ambiguity is explicit.
    An intervening reliable idle/other animation prevents this grouping.
    """
    groups=[];i=0
    while i<len(events):
        group=[events[i]]
        if i+1<len(events):
            current,nxt=events[i]['current'],events[i+1]['current']
            previous=events[i+1].get('previous_reliable') or {}
            if (current['id']==27031719 and nxt['id']==27031710
                    and previous.get('id')==27031719
                    and current.get('identity')==nxt.get('identity')==previous.get('identity')):
                group.append(events[i+1]);i+=1
        merged=len(group)==2
        lo,hi=group[0]['current']['slot_sampled_at'],group[-1]['current']['slot_sampled_at']
        between=[p for p in presses if lo<p['monotonic']<=hi]
        record=merge_one_input_chain(group,r1_ids=r1_ids)[0]
        record.update(chain_count_lower_bound=1,chain_count_upper_bound=len(group),
            grouping_basis='direct_observed_Whiff_to_Backstab_possible_same_attempt' if merged else 'one_observed_attack_stage',
            same_input_binding_proven=False,
            intervening_light_pulses=between,
            ambiguity='direct progression can be one chain; exact input ownership and one-vs-two critical attempts remain unproven' if merged else None)
        groups.append(record);i+=1
    return groups


def _json_rows(path):
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():yield json.loads(line)


def _sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''):h.update(block)
    return h.hexdigest()


def df_receipt_range(episode,metadata,peer_events):
    """Original-life D range ends at the matching paired receipt, not first death."""
    eid=episode['episode_id'];run_id=metadata.get('run_id');number=metadata.get('round_id')
    if (episode.get('stage')!='D_pvp' or episode.get('terminal') is not True
            or metadata.get('node_id')!='partner' or metadata.get('opponent_config',{}).get('trial_id')!=eid
            or eid!=f'{run_id}:D_pvp:{number}' or not episode.get('final_receipt_id')):
        raise ValueError('DF_v2 requires explicit same-round terminal learner/peer identity')
    selected=[e for e in peer_events if e.get('run_id')==run_id and e.get('node_id')=='partner' and e.get('round_id')==number]
    starts=[e for e in selected if e.get('event')=='combat_started']
    deaths=[e for e in selected if e.get('event')=='terminal_recorded' and e.get('terminal',{}).get('kind')=='death']
    closed=[e for e in selected if e.get('event')=='round_closed']
    if len(starts)!=1 or len(deaths)!=1 or len(closed)!=1:
        raise ValueError('DF_v2 complete paired death receipt absent or duplicated')
    start,death,close=starts[0],deaths[0],closed[0]
    lo=start.get('first_observation_sequence');mid=death['terminal'].get('observation_sequence');hi=close.get('observation_sequence')
    if (not all(type(v) is int for v in (lo,mid,hi)) or not lo<mid<=hi
            or close.get('final_receipt_id')!=episode['final_receipt_id']
            or not close.get('drain_proof_id') or close.get('monotonic',-1)<death.get('monotonic',float('inf'))):
        raise ValueError('DF_v2 terminal receipt or observed sequence range mismatch')
    return lo,hi,dict(first_death_sequence=mid,receipt_sequence=hi,final_receipt_id=close['final_receipt_id'],
                     peer_drain_proof_id=close['drain_proof_id'],peer_tail_rows=hi-mid)


def peer_light_pulses(inputs,metadata,begin,end,*,profile='A_v1'):
    """Count recorded physical requests only; this never creates an attack."""
    run_id,number=metadata['run_id'],metadata['round_id']
    prefix=(f'{run_id}:opponent:{number}:frozen:'
            if profile in ('DF_v2','DF_v3') and metadata.get('opponent_config',{}).get('style')=='frozen_model'
            else f'{run_id}:{number}:')
    return sorted((p for p in inputs if p.get('event')=='key_event' and p.get('operation')=='press'
                   and p.get('key')=='light' and p.get('request_id','').startswith(prefix)
                   and begin<=p['monotonic']<=end),key=lambda p:p['monotonic'])


def analyze_files(learner_root,peer_root,episode_numbers,*,label,frames,config=MetricConfig(),profile='A_v1',
                  include_bout_roll_support=False):
    """Explicit CPU file analysis; peer data supplies chains, never actor inputs.

    Cross-machine association requires equal ordered observed identities within
    the same explicit trial_id. Different event lists fail closed; timestamps
    from the two machines are never subtracted or nearest-matched.
    """
    if profile not in ('A_v1','DF_v2','DF_v3'):raise ValueError('unknown metric profile')
    if type(include_bout_roll_support) is not bool:raise ValueError('bout roll support must be explicit bool')
    df=profile in ('DF_v2','DF_v3');df3=profile=='DF_v3'
    r1_ids=DF_R1 if df else R1
    roll_ids=DF_ROLL_IDS if df else (27110,)
    attack_ids=r1_ids|CRITICAL
    scope_path=Path(__file__).resolve().parents[1]/DF_SCOPE_EVIDENCE
    if df:
        if _sha(scope_path)!=DF_SCOPE_SHA256:raise ValueError('DF_v2 verified motion/rolling-light evidence changed')
        scope=json.loads(scope_path.read_text(encoding='utf-8'))
        if (frames.version!='1.17' or frames.manifest['catalog']['sha256']!=scope['frame_catalog_sha256']
                or next(s['sha256'] for s in frames.manifest['sources'] if s['file']=='animations.json')!=scope['frame_animations_sha256']):
            raise ValueError('DF_v2 frame snapshot differs from verified evidence')
    learner_root,peer_root=Path(learner_root).resolve(),Path(peer_root).resolve()
    cached=learner_root/'analysis.json'
    if cached.exists() and not df:analysis=json.loads(cached.read_text(encoding='utf-8'))
    else:
        from scripts.analyze_roll_trials import analyze_run
        analysis=analyze_run(learner_root,frames,roll_ids=roll_ids)
    wanted=set(episode_numbers)
    trials=[t for t in analysis['trials'] if int(t['episode']['episode_id'].rsplit(':',1)[1]) in wanted]
    if len(trials)!=len(wanted) or any(t['execution']['mode']!='evaluation' for t in trials):
        raise ValueError('requested closed evaluation episodes unavailable')
    if df and any(t['episode'].get('stage')!='D_pvp' for t in trials):
        raise ValueError('DF_v2 requires D_pvp closed evaluation episodes')
    conditions=[json.loads(s) for s in sorted({json.dumps(t['execution'],sort_keys=True) for t in trials})]
    if len({(t['execution']['policy_kind'],t['episode']['policy_version']) for t in trials})!=1:
        raise ValueError('one reported case must not mix policy kinds or versions')
    learner_samples=list(_json_rows(learner_root/'learner/samples.jsonl'))
    learner_inputs=list(_json_rows(learner_root/'learner/input_events.jsonl'))
    transitions=[t for t in _json_rows(learner_root/'transitions.jsonl') if t.get('event')=='transition']
    coordinator=list(_json_rows(learner_root/'events.jsonl'))
    private=list(_json_rows(peer_root/'opponent_private.jsonl'))
    metadata_rows=[r for r in private if 'opponent_config' in r]
    metadata={r['opponent_config']['trial_id']:r for r in metadata_rows}
    if df and len(metadata)!=len(metadata_rows):raise ValueError('duplicate peer trial metadata')
    pevents=list(_json_rows(peer_root/'events.jsonl'))
    starts={r['round_id']:r for r in pevents if r['event']=='combat_started'}
    ends={r['round_id']:r for r in pevents if r['event']=='terminal_recorded'}
    ranges={};receipt_evidence={}
    for t in trials:
        eid=t['episode']['episode_id']
        if eid not in metadata:raise ValueError('peer trial_id mapping absent')
        n=metadata[eid]['round_id']
        if df:
            lo,hi,proof=df_receipt_range(t['episode'],metadata[eid],pevents)
            ranges[n]=(lo,hi);receipt_evidence[n]=proof
        else:ranges[n]=(starts[n]['first_observation_sequence'],ends[n]['terminal']['observation_sequence'])
    psamples={n:[] for n in ranges}
    for row in _json_rows(peer_root/'samples.jsonl'):
        for n,(lo,hi) in ranges.items():
            if lo<=row['sequence']<=hi:psamples[n].append(row)
    if df:
        for n,(lo,hi) in ranges.items():
            if [r.get('sequence') for r in psamples[n]]!=list(range(lo,hi+1)):
                raise ValueError('DF_v2 peer receipt range has missing/duplicate observations')
    pinputs=list(_json_rows(peer_root/'input_events.jsonl'))
    chains=[];rounds=[];all_candidates=[];bout_support=[]
    describe=lambda aid:frames.describe(aid,0.)
    for trial in trials:
        ep=trial['episode'];eid=ep['episode_id'];n=metadata[eid]['round_id']
        rows=[r for r in learner_samples if ep['started_at']<=r['read_ended']<=ep['ended_at']]
        edges=[t for t in transitions if t['before']['episode_id']==eid]
        candidates=collect_candidates(trial,rows,edges,learner_inputs,describe,outcome_seconds=config.outcome_seconds,
                                      r1_ids=r1_ids,roll_ids=roll_ids)
        candidate_by_seq={c['attack']['sequence']:c for c in candidates};all_candidates.extend(candidates)
        peer_exists,peer_censored=extract_attack_existence(psamples[n],0,attack_ids=attack_ids)
        local_exists,local_censored=extract_attack_existence(rows,1,attack_ids=attack_ids)
        peer_coverage=animation_coverage(psamples[n],0,attack_ids=attack_ids);local_coverage=animation_coverage(rows,1,attack_ids=attack_ids)
        correspondence_complete=peer_coverage['complete_for_identity_correspondence'] and local_coverage['complete_for_identity_correspondence']
        aligned=([e['current']['id'] for e in peer_exists]==[e['current']['id'] for e in local_exists])
        correspondence={p['current']['sequence']:l for p,l in zip(peer_exists,local_exists)} if aligned else {}
        associations=associate_observed_attacks(peer_exists,local_exists,peer_censored,local_censored,
            legacy_complete=bool(aligned and correspondence_complete)) if df3 else {}
        begin,end=psamples[n][0]['read_ended'],psamples[n][-1]['read_ended']
        presses=peer_light_pulses(pinputs,metadata[eid],begin,end,profile=profile)
        baseline=rows[0];reset=max((e for e in coordinator if e.get('event')=='paired_reset_complete' and e['at']<ep['started_at']),key=lambda e:e['at'],default=None)
        intervening=[e for e in coordinator if reset and e.get('event')=='episode_started' and reset['at']<e['at']<ep['started_at']]
        clean=bool(reset and not intervening and baseline['slots'][0].get('hp')==baseline['slots'][0].get('max_hp')
                   and baseline['slots'][0].get('animation_internal_id') not in roll_ids
                   and not baseline.get('input',{}).get('pending',{}).get('space'))
        unresolved=[];pulse_audit=[]
        for i,press in enumerate(presses):
            through=presses[i+1]['monotonic'] if i+1<len(presses) else end
            observed=[e for e in peer_exists if press['monotonic']<e['current']['slot_sampled_at']<=through]
            releases=[p for p in pinputs if p.get('event')=='key_event' and p.get('operation')=='release' and p.get('key')=='light' and p.get('request_id')==press['request_id']]
            if len(releases)!=1:raise ValueError('physical Light pulse release log incomplete')
            audit={'press':press,'release':releases[0],'through_next_press_or_bout_end':through,
                'subsequent_observed_stage_refs':[e['current']['sequence'] for e in observed],
                'input_to_stage_binding_proven':False,'semantics':'timing audit only; never denominator grouping or nearest-past ownership'}
            pulse_audit.append(audit)
            if not observed:unresolved.append(audit)
        groups=group_observed_attack_chains(peer_exists,presses,r1_ids=r1_ids)
        if include_bout_roll_support:
            support=summarize_bout_roll_support(rows,learner_inputs,edges,episode_id=eid,roll_ids=roll_ids)
            support['peer_observed_chain_lower_bound']=len(groups)
            bout_support.append(support)
        for group in groups:
            first=group['events'][0]['current']
            association=associations.get(first['sequence']) if df3 else None
            local=association['local_event'] if df3 else correspondence.get(first['sequence'])
            item=None if not local else candidate_by_seq.get(local['current']['sequence'])
            if group['family']=='R1' and item is not None:
                evidence=build_operational_evidence(item,trial,rows,learner_inputs,describe,config,clean_reset_baseline=clean,roll_ids=roll_ids)
                if not group['events'][0]['strict_onset'] or not local['strict_onset']:evidence['onset_known']=False
            else:evidence={'family':group['family'],'onset_known':False}
            if df3:
                association=dict(association)
                association['peer_window_coverage']=attack_window_coverage(psamples[n],0,group['events'][0],seconds=config.outcome_seconds)
                association['learner_window_coverage']=None if local is None else attack_window_coverage(rows,1,local,seconds=config.outcome_seconds)
                window_complete=bool(local and association['peer_window_coverage']['complete']
                    and association['learner_window_coverage']['complete'])
                association['windows_complete']=window_complete
                if local and not window_complete:
                    association['observed_list_status']=association['status']
                    association['status']='unknown_local_window_coverage'
                    association['confirmation_eligible']=False
                local_classification,classification=classify_associated_evidence(evidence,association,config)
            else:
                classification=classify_evidence(evidence,config)
                if not aligned:classification={'bucket':'unknown_cross_machine_alignment','reason':'ordered_observed_identity_lists_differ','confirmed_reactive':False}
                elif classification['confirmed_reactive'] and not correspondence_complete:
                    classification={'bucket':'unknown_cross_machine_coverage','reason':'equal_ID_lists_are_only_compatible_when_either_bout_has_clock_gaps_or_left_censored_attack','confirmed_reactive':False}
            chain={'chain_id':f"{eid}:peer:{first['sequence']}",'episode_id':eid,'round_id':n,**group,
                'possible_prior_input_refs_not_unique_owners':[p['request_id'] for p in presses if p['monotonic']<=first['slot_sampled_at']],
                'cross_machine_alignment':'same_trial_ordered_identity_list_compatible_not_proof' if aligned else 'unknown',
                'cross_machine_coverage_complete':correspondence_complete,
                'learner_event':local,'evidence':evidence,'classification':classification,
                'candidate_ref':None if item is None else item['attack']['sequence']}
            chains.append(chain)
            if df3:
                chain.update(local_evidence_classification=local_classification,association_status=association,
                    cross_machine_alignment=association['status'])
        rounds.append({'episode_id':eid,'round_id':n,'physical_light_pulses':len(presses),'peer_strict_onsets':sum(e['strict_onset'] for e in peer_exists),
            'observed_peer_attack_ID_changes':len(peer_exists),'whiff_backstab_possible_chain_merges':sum(g['merged_whiff_backstab'] for g in groups),
            'unconfirmed_input_pulses':unresolved,'physical_pulse_timing_audit':pulse_audit,
            'peer_censored_entries':peer_censored,'learner_censored_entries':local_censored,'identity_lists_match':aligned,
            'peer_animation_coverage':peer_coverage,'learner_animation_coverage':local_coverage,
            'learner_HP_complete':trial.get('damage_complete') and trial.get('damage_matches_episode'),
            'clean_reset_baseline':clean,'life_reset_at':None if reset is None else reset['at'],
            'initial_hp':ep['initial_hp'],'final_hp':ep['final_hp'],'terminal':ep['terminal'],'outcome':ep['outcome'],
            'started_at':ep['started_at'],'ended_at':ep['ended_at'],'full_time_seconds':trial['combat_seconds'],
            'damage_taken':trial['ledger']['damage_taken'],'actual_new_roll_lower_bound':len(trial['observed']['roll_onsets'])})
        if df:
            rounds[-1].update(paired_terminal_receipt=receipt_evidence[n],peer_observation_range=list(ranges[n]),
                unsupported_learner_attack_onsets=[a for a in trial['observed']['enemy_attack_onsets'] if a['id'] not in attack_ids],
                actual_roll_ID_counts=dict(Counter(r['id'] for r in trial['observed']['roll_onsets'])))
    buckets=Counter(c['classification']['bucket'] for c in chains);confirmed=sum(c['classification']['confirmed_reactive'] for c in chains)
    denominator=len(chains);attempts=sum(r['physical_light_pulses'] for r in rounds)
    source_files=[learner_root/name for name in ('events.jsonl','transitions.jsonl','learner/samples.jsonl','learner/input_events.jsonl')]
    source_files.extend(peer_root/name for name in ('events.jsonl','input_events.jsonl','samples.jsonl','opponent_private.jsonl'))
    if df:source_files.append(scope_path)
    for optional in (learner_root/'manifest.json',learner_root/'configuration.json',learner_root/'episodes.jsonl',cached,peer_root/'export_manifest.json'):
        if optional.exists():source_files.append(optional)
    candidate_chains=[c for c in chains if c.get('evidence',{}).get('onset_known') and c.get('candidate_ref') is not None
        and next((item.get('temporal_full_outcome_no_damage_candidate',False) for item in all_candidates
                  if item['episode_id']==c['episode_id'] and item['attack']['sequence']==c['candidate_ref']),False)]
    life_groups={}
    for r in rounds:life_groups.setdefault(r['life_reset_at'],[]).append(r)
    lives=[{'reset_at':key,'episode_ids':[r['episode_id'] for r in fragments],
        'complete_life':bool(fragments[0]['clean_reset_baseline'] and fragments[-1]['terminal']),
        'initial_hp':fragments[0]['initial_hp'],'final_hp':fragments[-1]['final_hp'],
        'full_time_seconds':sum(r['full_time_seconds'] for r in fragments),'damage_taken':sum(r['damage_taken'] for r in fragments)}
        for key,fragments in life_groups.items()]
    seconds=sum(r['full_time_seconds'] for r in rounds);damage=sum(r['damage_taken'] for r in rounds);roll_count=sum(r['actual_new_roll_lower_bound'] for r in rounds)
    result={'schema':'reactive_roll_metric_DF_v2' if df else 'reactive_roll_metric_v1','label':label,'config':asdict(config),'episode_numbers':sorted(wanted),
        'execution_conditions_from_events':conditions,
        'auxiliary_full_time':{'seconds':seconds,'damage_taken':damage,'hp_per_second':damage/seconds if seconds else None,
            'actual_new_roll_lower_bound':roll_count,'actual_roll_rate_lower_bound':roll_count/seconds if seconds else None,
            'HP_ledgers_complete':all(r['learner_HP_complete'] for r in rounds),'complete_lives':sum(l['complete_life'] for l in lives),
            'fragments_are_not_independent_lives':True,'life_clusters':lives},
        'main':{'confirmed_reactive_successes':confirmed,'observed_unique_attack_chains_lower_bound':denominator,
                'conservative_observed_fraction':confirmed/denominator if denominator else None,
                'unconfirmed_light_input_attempts':sum(len(r['unconfirmed_input_pulses']) for r in rounds),
                'logged_light_attempts_not_actual_attacks':attempts,
                'visible_stage_chain_count_range':[denominator,sum(c['chain_count_upper_bound'] for c in chains)],
                'total_actual_attack_count_upper_bound':None,
                'unknown_classification_count':sum(n for bucket,n in buckets.items() if bucket.startswith('unknown'))},
        'diagnostic_nonconfirmed_candidates':{'count':len(candidate_chains),'chain_ids':[c['chain_id'] for c in candidate_chains],
            'meaning':'enemy onset interval first, later actual roll and post-observation physical request, complete target and no damage through followup; input cache/protection may remain unproven',
            'is_confirmed_success':False},
        'buckets':dict(buckets),'rounds':rounds,'chains':chains,'candidates':all_candidates,
        'limitations':['Near-distance/facing and displacement are public operational proxies, not counterfactual hit certainty.',
            'Optional roll iframe extensions are excluded; prior roll recovery alone is not preemptive protection.',
            'Old unproven game-buffer inputs remain unknown; no finite buffer expiry or nearest/future matching is assumed.',
            'Cache exclusion currently requires a clean reset and every possible Space origin after seeing the same enemy onset; multiple such requests need no unique owner. Earlier unconsumed requests remain unknown until a validated consumption boundary exists.',
            'Zero damage with another attack is retained; positive damage with multiple threats is unknown attribution for this metric only.',
            'Physical attempts are not inserted into the observed-attack denominator; unknown coverage is reported.',
            'Direct Whiff→Backstab progression is grouped as one possible chain for the denominator lower bound; intervening keys and exact ownership remain explicit ambiguities, never nearest-past input assignments.',
            'Equal ordered identity lists are compatibility only; with either bout clock gaps or left-censored attacks they cannot authorize confirmed cross-machine correspondence.',
            'Peer observations are audit-only; no cross-machine monotonic subtraction and no policy/reward changes.'],
        'source_sha256':{str(path):_sha(path) for path in source_files}}
    if df:
        result['metric_profile']=profile
        result['verified_scope']=dict(r1_ids=sorted(r1_ids),roll_ids=list(roll_ids),critical_ids=sorted(CRITICAL),
            evidence=DF_SCOPE_EVIDENCE,evidence_sha256=DF_SCOPE_SHA256,
            unsupported_attack_families='retained as uncovered animation evidence; not a complete total attack census')
        result['main']['confirmed_fraction_of_observed_chains']=result['main'].pop('conservative_observed_fraction')
        result['limitations'].append('DF_v2 uses complete paired terminal receipt ranges and exact historical request prefixes; unsupported action families/unknown clocks remain coverage unknown. The observed-chain fraction is not a mathematical lower bound on the full true success rate.')
    if df3:
        result['schema']='reactive_roll_metric_DF_v3'
        result['local_evidence_buckets']=dict(Counter(c['local_evidence_classification']['bucket'] for c in chains))
        result['association_buckets']=dict(Counter(c['association_status']['status'] for c in chains))
        result['limitations'].append('DF_v3 preserves per-chain learner-local classifications separately from association. A unique observed left-censored suffix is compatibility only and cannot add confirmations; existing full-correspondence eligibility remains required for the main confirmed count. Each host clock gap is localized to its own onset/followup audit window, never interpolated or used to erase unrelated local facts.')
    if include_bout_roll_support:
        result['bout_roll_support']=dict(schema='bout_roll_support_summary_v1',diagnostic_only=True,
            formal_success_denominator_and_associations_unchanged=True,rounds=bout_support,
            totals=dict(observed_roll_onsets_lower_bound=sum(b['observed_roll_onsets_lower_bound'] for b in bout_support),
                physical_Space_press_count=sum(b['physical_Space_press_count'] for b in bout_support),
                raw_roll_ID_row_count=sum(b['raw_roll_ID_row_count'] for b in bout_support),
                own_unknown_clock_rows=sum(len(b['own_clock_coverage']['unknown_sequences']) for b in bout_support),
                bouts_without_observed_roll_support=sum(b['no_observed_roll_support_in_bout'] for b in bout_support),
                peer_chains_in_bouts_without_observed_roll_support=sum(b['peer_observed_chain_lower_bound']
                    for b in bout_support if b['no_observed_roll_support_in_bout'])))
    return result
