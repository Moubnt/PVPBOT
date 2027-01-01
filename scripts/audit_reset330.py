"""Read-only, instance-level reset eligibility/selection/completion audit."""
from pathlib import Path
import argparse
import collections
import json


def audit(run):
    run = Path(run)
    instances = []
    rows = collections.Counter()
    completed = collections.Counter()
    for line in (run/'events.jsonl').open(encoding='utf-8'):
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue  # current file may end with one not-yet-flushed record
        if event.get('event') == 'guard_reset_option_finished':
            state = event.get('state') or {}
            ident = state.get('source_animation_id')
            completed[f'{ident}:{event.get("status")}'] += 1
            for item in reversed(instances):
                if item.get('guard_request_id') == state.get('guard_request_id'):
                    item['execution_status'] = event.get('status')
                    item['execution_reason'] = event.get('reason')
                    receipt = event.get('receipt') or {}
                    new = receipt.get('new_light') or {}
                    item['actual_Guard_then_new_Light1'] = bool(
                        event.get('status') == 'completed' and receipt.get('guard_observed')
                        and new.get('clock', {}).get('animation_id') == 27032000
                        and new.get('started_at', 0) > item['source_started_at'] + .1)
                    break
        if event.get('event') != 'full_tactic_decision':
            continue
        cue = event.get('guard_reset_exploration') or {}
        if not cue:
            continue
        gate = event.get('guard_reset_only_source') or {}
        ident = gate.get('source_animation_id')
        rows[f'{ident}:{gate.get("reason")}'] += 1
        if not gate.get('allowed') or not event['actual_mask'][22]:
            continue
        start = gate.get('source_started_at')
        if not isinstance(start, (int, float)):
            continue
        item = next((x for x in reversed(instances)
                     if x['actor_id'] == gate['actor_id'] and x['source_animation_id'] == ident
                     and abs(x['source_started_at']-start) < .04), None)
        if item is None:
            item = dict(actor_id=gate['actor_id'], source_animation_id=ident, source_started_at=start,
                        legal_rows=0, eligible_mixture_rows=0, selected_guard=False,
                        max_mixture_fraction=0., execution_status=None)
            instances.append(item)
        item['legal_rows'] += 1
        alpha = cue.get('mixture_fraction', 0.)
        item['eligible_mixture_rows'] += alpha > 0
        item['max_mixture_fraction'] = max(item['max_mixture_fraction'], alpha)
        if event['action'][2] == 10:
            item['selected_guard'] = True
            item['guard_request_id'] = event['action_id']
    grouped = {}
    for ident in sorted({x['source_animation_id'] for x in instances}):
        group = [x for x in instances if x['source_animation_id'] == ident]
        grouped[str(ident)] = dict(legal_independent_attacks=len(group),
            hit_or_roll_mixture_eligible=sum(x['max_mixture_fraction'] > 0 for x in group),
            selected_guard=sum(x['selected_guard'] for x in group),
            declared_completed_reset=sum(x['execution_status'] == 'completed' for x in group),
            actual_completed_reset=sum(x.get('actual_Guard_then_new_Light1', False) for x in group))
    return dict(run=str(run), groups=grouped, instances=instances,
                diagnostic_decision_rows=dict(rows), completion_events=dict(completed),
                interpretation='independent source attacks; observed mix is authorization, not PPO progress; HP and spacing require companion audits')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.run)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result['groups'], ensure_ascii=False))
