"""Summarize a closed opponent worker's local, private evidence; no input control."""
import argparse
from collections import Counter, defaultdict
import json
import statistics
from pathlib import Path


def audit(directory):
    status = json.loads((directory/'status.json').read_text(encoding='utf-8-sig'))
    counts, animations, starts, finishes, requests, phases, actions = (Counter() for _ in range(7))
    finish_details, unexpected, timings = [], [], []
    observe_to_decision, decision_to_prepared = [], []
    decision_intervals, sequence_gaps = [], Counter()
    previous_decision = None
    coverage_trace, charge2_trace = [], []
    samples = 0
    for line in (directory/'opponent_private.jsonl').open(encoding='utf-8'):
        row = json.loads(line)
        event = row.get('event'); counts[event] += 1
        if str(event).startswith('coverage_'):
            coverage_trace.append({k:v for k,v in row.items() if k not in ('gate','actual_mask')})
        if event == 'full_tactic_decision':
            gates=row.get('gates',{});clock=gates.get('source_clock') or {}
            if clock.get('animation_id')==27032510:
                charge2_trace.append(dict(clock=clock,action=row.get('action'),
                    mask=row.get('actual_mask'),gate=gates['actions']['charge_evade']))
        if event == 'coverage_animation_observed': animations[str(row['animation_id'])] += 1
        if event == 'coverage_attack_phase_observed': phases[str(row['animation_id'])] += 1
        if event == 'coverage_plan_started': starts[row['name']] += 1
        if event == 'coverage_plan_finished':
            finishes[row['name']] += 1; finish_details.append(row)
        if event == 'coverage_input_attempt':
            requests[row['plan']] += 1
            if row.get('gate', {}).get('allowed') is False: unexpected.append(row)
        if event == 'frozen_model_decision':
            samples += 1
            actions[str(row['sampled_action'])] += 1
            observe_to_decision.append(1000*(row['sampled_at']-row['observation_at']))
            decision_to_prepared.append(1000*(row['intent_prepared_at']-row['sampled_at']))
            if previous_decision is not None and previous_decision['round_id']==row['round_id']:
                decision_intervals.append(1000*(row['observation_at']-previous_decision['observation_at']))
                sequence_gaps[row['observation_sequence']-previous_decision['observation_sequence']] += 1
            previous_decision = row
            if len(timings) < 3: timings.append(row)
    released = (status.get('runtime', {}).get('enabled') is False
                and status['runtime'].get('held') == []
                and status['runtime'].get('pending') == {}
                and status.get('os_keys') == [])
    def distribution(values):
        ordered=sorted(values)
        return dict(count=len(values), median_ms=statistics.median(values),
            p95_ms=ordered[min(len(values)-1,int(.95*len(values)))],max_ms=max(values)) if values else {}
    return dict(phase=status.get('phase'), error=status.get('error'), released=released,
                counts=dict(counts), observed_animations=dict(animations),
                observed_attack_phases=dict(phases), actions=dict(actions),
                observation_to_decision=distribution(observe_to_decision),
                decision_to_prepared=distribution(decision_to_prepared),
                decision_intervals=distribution(decision_intervals), sequence_gaps=dict(sequence_gaps),
                coverage_trace=coverage_trace, charge2_trace=charge2_trace,
                plans_started=dict(starts), plans_finished=dict(finishes),
                plan_requests=dict(requests), finishes=finish_details,
                denied_gate_requests=unexpected, example_model_decisions=timings)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.directory)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k not in
                     ('finishes', 'example_model_decisions', 'denied_gate_requests',
                      'coverage_trace','charge2_trace','actions')}, ensure_ascii=False))
