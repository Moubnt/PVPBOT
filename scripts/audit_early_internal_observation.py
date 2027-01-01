"""Replay recorded Light starts through the unchanged observation encoder."""
from copy import deepcopy
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pvpbot2.frame_data import FrameData
from pvpbot2.observation_runtime import CandidateBinding,ControlObservation,ObservationRuntime


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    frames=FrameData.load();mapping_path=ROOT/'runs/light_mapping_20260916/light_mapping.json'
    mapping=json.loads(mapping_path.read_text(encoding='utf-8'))
    output=ROOT/'runs/early_internal_observation_audit';output.mkdir(parents=True,exist_ok=True)
    cases=[];recoveries=[];schema=None;checks=[];example_raw=None
    selected_names=('self_valid','self_hp_valid','self_stamina_raw_valid','self_animation_changed',
                    'self_same_id_restarted','self_public_clock_match','self_frame_animation_known',
                    'self_frame_phase_known','self_frame_phase_s_over_3','self_frame_attacks_known',
                    'self_frame_attack_count_over_32','self_frame_attack0_present','self_frame_attack0_start_over_3',
                    'self_frame_attack0_end_over_3','self_frame_attack0_active','self_frame_attack_final_end_over_10',
                    'self_frame_iframes_known','self_frame_cancels_known','self_frame_RightAttack_regular_known',
                    'self_frame_RightAttack_regular_open','self_frame_RightAttack_regular_time_over_3',
                    'self_frame_Dodge_regular_known','self_frame_Dodge_regular_open','self_frame_Dodge_regular_time_over_3')
    for run in mapping['runs']:
        path=ROOT/'runs'/run['run']/'learner/samples.jsonl'
        samples=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
        assert digest(path)==run['sources'][0]['complete_prefix_sha256'],'source changed since mapping audit'
        runtime=ObservationRuntime(frames);encoded={};previous=None
        bindings={'roll':CandidateBinding(27110,True,(10000000,),evidence='runs/p0/roll_001'),
                  'light':CandidateBinding(27032000,True,(10000000,),evidence='runs/p0/light_001')}
        for row in samples:
            state=row['input']
            control=ControlObservation(
                held_keys=frozenset({'light':'mouse_left','heavy':'shift'}.get(key,key) for key in state.get('held',[])),
                held_keys_observed=True,pending=frozenset({'space':'roll'}.get(key,key) for key in state.get('pending',{})),
                pending_observed=True,control_available=bool(state.get('enabled')))
            observation=runtime.build(row['slots'],now=row['read_ended'],control=control,candidates=bindings)
            feature=dict(zip(observation.diagnostics['short_feature_names'],observation.short[-1]))
            raw=row['slots'][0];elapsed=raw.get('animation_elapsed_seconds');duration=raw.get('animation_duration_seconds')
            internal_usable=(raw.get('animation_clock_observed') is True and isinstance(elapsed,(int,float))
                             and isinstance(duration,(int,float)) and 0<=elapsed<duration and feature['self_valid']==1)
            value=dict(sequence=row['sequence'],at=row['slots'][0]['sample_ended'],
                raw_internal_id=raw['animation_internal_id'],raw_phase_s=elapsed,raw_duration_s=duration,
                raw_a=raw['animation_a'],raw_b=raw['animation_b'],
                clock_observed=raw['animation_clock_observed'],clock_source=raw['animation_clock_source'],
                clock_status=raw['animation_clock_status'],read_index=raw['animation_clock_read_index'],write_index=raw['animation_clock_write_index'],
                usable_internal_clock=internal_usable,policy_valid=observation.valid,
                public_clock_mismatch=internal_usable and not feature['self_public_clock_match'],
                only_public_match_blocks_phase=internal_usable and not feature['self_public_clock_match']
                                               and not feature['self_frame_phase_known'],
                encoded={key:feature[key] for key in selected_names},
                encoded_frame_all={key:value for key,value in feature.items() if key.startswith('self_frame_')},
                light_candidate_mapping_valid=observation.candidates[1][0],
                current_semantics_diagnostic=observation.diagnostics['actors'][0]['frame_data'],
                short_history_real_sample_count=sum(item[0] for item in observation.short))
            encoded[row['sequence']]=value
            if previous is not None and not previous['clock_observed'] and raw['animation_clock_observed'] and feature['self_animation_changed']:
                recoveries.append(dict(run=run['run'],sequence=row['sequence'],internal_id=raw['animation_internal_id'],
                    phase_s=elapsed,frame_phase_known=feature['self_frame_phase_known'],
                    note='clock recovery emits animation_changed; this alone does not prove a new attack'))
            previous=value
            if schema is None and observation.valid:schema=runtime.schema_manifest()
        for record in run['records']:
            onset=record['observed_onsets_until_next_press'][0]['first']
            first=onset['sample_ended'];press=record['press']['monotonic'];aid=record['realized_internal_id']
            early=[deepcopy(value) for value in encoded.values() if first<=value['at']<first+.1 and value['raw_internal_id']==aid]
            request_window=[deepcopy(value) for value in encoded.values() if press<=value['at']<press+.1]
            known=next((value for value in encoded.values() if value['at']>=first and value['raw_internal_id']==aid
                        and value['encoded']['self_frame_phase_known']==1),None)
            first_value=encoded[onset['sample_sequence']]
            if example_raw is None and first_value['public_clock_mismatch']:
                example_raw=next(row for row in samples if row['sequence']==onset['sample_sequence'])
            cases.append(dict(run=run['run'],request_id=record['request']['request']['request_id'],realized_internal_id=aid,
                first_internal_at=first,press_at=press,first_internal_after_press_s=first-press,
                first_policy_phase_known_after_internal_s=None if known is None else known['at']-first,
                early_internal_100ms=early,first_press_100ms=request_window,first=first_value))
    first_rows=[c['first'] for c in cases]
    early_rows=[r for c in cases for r in c['early_internal_100ms']]
    all_phase_delays=[c['first_policy_phase_known_after_internal_s'] for c in cases]
    # No production changes: direct description proves what the already-read
    # internal ID/phase could express, independently from public A/B agreement.
    raw=example_raw['slots'][0];now=example_raw['read_ended'];runtime=ObservationRuntime(frames)
    own=runtime._actor(raw,0,now)[0];other=ObservationRuntime(frames)._actor(raw,1,now)[0]
    phase_from_actual_clock=frames.describe(raw['animation_internal_id'],raw['animation_elapsed_seconds'])
    direct_names,direct_values=runtime._semantic(phase_from_actual_clock,phase=raw['animation_elapsed_seconds'])
    checks.append(dict(name='same_phase_gate_for_self_and_enemy',passed=all(own[k]==other[k] for k in own if k.startswith('frame_') or k=='public_clock_match')))
    checks.append(dict(name='first_rows_keep_animation_and_attack_presence',passed=all(
        r['encoded']['self_frame_animation_known']==1 and r['encoded']['self_frame_attacks_known']==1
        and r['encoded']['self_frame_attack0_present']==1 for r in first_rows)))
    upgraded=schema['schema']=='pvpbot2_observation_v2_internal_clock'
    if upgraded:
        checks.append(dict(name='unmatched_observed_internal_phase_and_windows_preserved',passed=all(
            r['encoded']['self_frame_phase_known']==1 and r['encoded']['self_frame_attack0_start_over_3']>0
            and r['encoded']['self_frame_attack0_end_over_3']>0 for r in early_rows if r['public_clock_mismatch'])))
    else:
        checks.append(dict(name='unmatched_phase_and_relative_times_zeroed',passed=all(
            not r['encoded']['self_frame_phase_known'] and not r['encoded']['self_frame_attack0_start_over_3']
            and not r['encoded']['self_frame_attack0_end_over_3'] for r in early_rows if r['only_public_match_blocks_phase'])))
    checks.append(dict(name='internally_observed_ring_indices_consistent',passed=all(
        r['write_index']==(r['read_index']+1)%10 for r in early_rows if r['usable_internal_clock'])))
    signatures={aid:tuple(runtime._semantic(frames.describe(aid,None),phase=None)[1])
                for aid in range(27032000,27032060,10)}
    checks.append(dict(name='six_r1_unknown_phase_semantic_vectors_alias',passed=len(set(signatures.values()))==1))
    assert all(check['passed'] for check in checks),checks
    summary=dict(actions=len(cases),first_internal_phase_valid=sum(r['encoded']['self_frame_phase_known'] for r in first_rows),
        first_internal_public_mismatch=sum(r['public_clock_mismatch'] for r in first_rows),
        first_internal_animation_changed=sum(r['encoded']['self_animation_changed'] for r in first_rows),
        first100ms_sample_count=len(early_rows),first100ms_phase_hidden_only_by_mismatch=sum(r['only_public_match_blocks_phase'] for r in early_rows),
        first100ms_policy_valid=sum(r['policy_valid'] for r in early_rows),
        first_policy_phase_delay_after_internal_s=dict(min=min(all_phase_delays),max=max(all_phase_delays),
            sorted=sorted(all_phase_delays)),
        first100ms_from_press_without_target=sum(not any(r['raw_internal_id']==c['realized_internal_id'] for r in c['first_press_100ms']) for c in cases),
        phase_unknown_r1_semantic_unique_vectors=len(set(signatures.values())))
    result=dict(created_utc=datetime.now(timezone.utc).isoformat(),read_only_replay=True,production_files_modified_by_this_replay=False,
        observer_sha256=digest(ROOT/'pvpbot2/observation_runtime.py'),
        reader_sha256=digest(ROOT/'pvpbot/memory/elden_ring.py'),mapping_sha256=digest(mapping_path),
        frame_catalog_sha256=frames.manifest['catalog']['sha256'],schema_manifest=schema,
        summary=summary,checks=checks,cases=cases,clock_recovery_diagnostics=recoveries,
        real_sample_phase_comparison=dict(run=cases[0]['run'],sample_sequence=example_raw['sequence'],
            raw_internal_id=raw['animation_internal_id'],raw_phase_s=raw['animation_elapsed_seconds'],
            current_actor_features=own,actual_internal_phase_semantics=dict(zip(direct_names,direct_values)),
            note='counterfactual encoding diagnostic only; reads the recorded internal clock, not a future script'),
        scope='23 local-self Light requests. Shared _actor role fixture verifies identical gating for enemy; does not assert cross-machine latency equality.')
    target='audit_v2_internal_clock.json' if upgraded else 'audit.json'
    (output/target).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(summary=summary,checks=checks),indent=2))


if __name__=='__main__':main()
