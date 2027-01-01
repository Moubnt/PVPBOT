"""Offline Light-to-animation evidence from completed/prefix P0 JSONL logs."""
import argparse
from collections import defaultdict
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pvpbot2.frame_data import FrameData


def read_prefix(path):
    data=path.read_bytes();complete=data[:data.rfind(b'\n')+1]
    rows=[json.loads(line) for line in complete.splitlines() if line.strip()]
    return rows,dict(path=str(path),bytes_read=len(data),complete_prefix_bytes=len(complete),
                     complete_prefix_sha256=hashlib.sha256(complete).hexdigest(),rows=len(rows))


def stamp(row):return row['slots'][0]['sample_ended']


def valid_clock(row):
    slot=row['slots'][0];phase=slot.get('animation_elapsed_seconds')
    return bool(slot.get('animation_clock_observed') and isinstance(slot.get('animation_internal_id'),int)
                and isinstance(phase,(int,float)) and math.isfinite(phase) and phase>=0)


def context(row,at):
    if row is None:return None
    own,enemy=row['slots']
    return dict(sample_sequence=row['sequence'],sample_ended=stamp(row),age_s=at-stamp(row),
                mode=row['mode'],self_hp=own['hp'],enemy_hp=enemy['hp'],self_identity=own['local_id'],
                animation_a=own['animation_a'],animation_b=own['animation_b'],
                internal_id=own['animation_internal_id'],phase_s=own['animation_elapsed_seconds'],
                phase_valid=valid_clock(row),phase_tae=None if not valid_clock(row) else own['animation_elapsed_seconds']*30,
                stamina_raw=own['stamina_raw'],max_stamina=own['max_stamina'],
                locked=own['locked'],held=row['input'].get('held'),pending=row['input'].get('pending'),
                policy_enabled=row['input'].get('enabled'),
                distance_xz=math.hypot(own['position_x']-enemy['position_x'],own['position_z']-enemy['position_z']))


def epochs(samples):
    result=[];last=None;last_phase=None;last_at=None;previous=None
    for sample in samples:
        if not valid_clock(sample):continue
        own=sample['slots'][0];aid=own['animation_internal_id'];phase=own['animation_elapsed_seconds']
        restart=aid==last and last_phase is not None and phase<last_phase-.1
        new=aid!=last or restart
        if new and 27030000<=aid<27040000:
            result.append(dict(animation_id=aid,first=context(sample,stamp(sample)),
                prior_clock_at=last_at,prior_internal_id=last,prior_phase_s=last_phase,
                same_id_restart=restart,initial_phase_small=phase<=.1,
                unknown_or_gap_before_s=None if last_at is None else stamp(sample)-last_at))
        last,last_phase,last_at,previous=aid,phase,stamp(sample),sample
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',nargs='+',default=['p0_death_006','p0_death_007'])
    parser.add_argument('--output',type=Path,default=ROOT/'runs/light_mapping_20260916')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    table=FrameData.load();reports=[];groups=defaultdict(list);all_records=[]
    for name in args.runs:
        directory=ROOT/'runs'/name/'learner'
        samples,sample_source=read_prefix(directory/'samples.jsonl')
        events,event_source=read_prefix(directory/'input_events.jsonl')
        onsets=epochs(samples)
        actions=[e for e in events if e.get('event')=='action_sampled' and e['request']['tactic']==2]
        presses=[e for e in events if e.get('event')=='key_event' and e.get('key')=='light' and e['operation']=='press']
        records=[]
        for index,action in enumerate(actions):
            rid=action['request']['request_id'];request_at=action['monotonic']
            press=next((e for e in presses if e['request_id']==rid),None)
            release=next((e for e in events if e.get('event')=='key_event' and e.get('key')=='light'
                          and e['operation']=='release' and e['request_id']==rid),None)
            press_at=None if press is None else press['monotonic']
            next_press=next((e['monotonic'] for e in presses if press_at is not None and e['monotonic']>press_at),
                            stamp(samples[-1]))
            matches=[] if press_at is None else [e for e in onsets if press_at<e['first']['sample_ended']<next_press]
            pre_request=next((s for s in reversed(samples) if stamp(s)<=request_at),None)
            pre_press=None if press_at is None else next((s for s in reversed(samples) if stamp(s)<=press_at),None)
            record=dict(run=name,request=action,press=press,release=release,
                input_before_request=context(pre_request,request_at),
                input_before_press=None if press_at is None else context(pre_press,press_at),
                observed_onsets_until_next_press=matches,unique_observed_response=len(matches)==1,
                identification_scope='isolated recorded request between adjacent Light presses; not universal action guarantee',
                queue_delay_s=None if press_at is None else press_at-request_at,
                actual_hold_s=None if release is None or press_at is None else release['monotonic']-press_at,
                next_press_after_s=None if press_at is None else next_press-press_at)
            if len(matches)==1:
                onset=matches[0];aid=onset['animation_id'];first=onset['first']['sample_ended']
                before=next((s for s in reversed(samples) if stamp(s)<first and valid_clock(s)),None)
                a=next((s for s in samples if stamp(s)>=first and s['slots'][0]['animation_a']==aid),None)
                b=next((s for s in samples if stamp(s)>=first and s['slots'][0]['animation_b']==aid),None)
                record.update(realized_internal_id=aid,
                    first_internal_observed_after_press_s=first-press_at,
                    first_internal_observed_after_request_s=first-request_at,
                    onset_detection_interval_after_press_s=[max(0,stamp(before)-press_at) if before else None,first-press_at],
                    first_a_observed_after_press_s=None if a is None else stamp(a)-press_at,
                    first_b_observed_after_press_s=None if b is None else stamp(b)-press_at,
                    runtime_phase_backprojection_is_not_exact_latency=True,
                    source_frame_semantics=table.describe(record['input_before_press']['internal_id'],
                                                        record['input_before_press']['phase_s']),
                    realized_frame_semantics=table.describe(aid,0))
                source=record['input_before_press']['internal_id']
                groups[(source,aid)].append(record)
            records.append(record)
        reports.append(dict(run=name,sources=[sample_source,event_source],requests=len(actions),
                            observed_animation_epochs=onsets,records=records))
        all_records.extend(records)
    mapping=[]
    for (source,target),records in sorted(groups.items()):
        phases=[r['input_before_press']['phase_s'] for r in records if r['input_before_press']['phase_valid']]
        delays=[r['first_internal_observed_after_press_s'] for r in records]
        mapping.append(dict(context_internal_id=source,candidate_light_animation_id=target,observations=len(records),
            records=[dict(run=r['run'],request_id=r['request']['request']['request_id']) for r in records],
            context_phase_s_min=min(phases),context_phase_s_max=max(phases),
            observed_internal_delay_s_min=min(delays),observed_internal_delay_s_max=max(delays),
            source_context=dict(direction_none=True,sprint_none=True,policy_held_movement=False,
                                weapon_animation_family=27,script_interval_nominal_s=.9),
            verified_within_observed_context_only=True,general_cancel_buffer_mapping_verified=False,
            candidate_properties=table.describe(target,0)))
    result=dict(created_utc=datetime.now(timezone.utc).isoformat(),read_only_offline=True,
        frame_version=table.version,frame_catalog_sha256=table.manifest['catalog']['sha256'],
        user_weapon_label='火焰枪小刺',equipment_id_observed=False,observed_animation_family=27,
        game_mod_full_frame_match_verified=False,policy_or_reward_prediction=False,
        total_requests=len(all_records),unique_observed_responses=sum(r['unique_observed_response'] for r in all_records),
        mapping=mapping,runs=reports,
        limitations=['Two scripted stationary-target bouts, nominal 0.9s press cadence; no timing sweep.',
                     'Input-to-observed-animation evidence, not a future damage/hit predictor.',
                     'Internal IDs can appear before A/B; missing clock samples are not new same-ID starts.',
                     'No running/crouching/rolling/jumping/interrupt/guard/stance switch coverage.',
                     'Unknown context should retain unknown candidate binding rather than assume R1 1.',
                     'Current animation alone does not prove one unique next Light at every possible phase.',
                     'Frame-table cancel starts are source semantics, not confirmed runtime acceptance thresholds.',
                     'Mechanical scripts have no PPO log-probabilities and are not PPO training trajectories.'])
    (args.output/'light_mapping.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(total_requests=result['total_requests'],unique=result['unique_observed_responses'],
                         mapping=[{k:v for k,v in row.items() if k!='candidate_properties'} for row in mapping]),indent=2))


if __name__=='__main__':main()
