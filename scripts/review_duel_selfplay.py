"""Review completed duel phases by learner and immutable opponent identity."""
from pathlib import Path
import collections
import json
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from run_duel_selfplay import read,write,LEDGER


def review():
    ledger=read(LEDGER);exams=[];updates=[];runs=set()
    for phase in ledger['history']:
        if not Path(phase['chain']).parent.name.startswith(f'spacing328_c{ledger["cycle"]:03d}_'):
            continue
        chain=read(phase['chain'])
        for attempt in chain['attempts']:
            if attempt.get('run'):runs.add((phase['role'],attempt['run'],chain['fixed']['frozen_opponent_bundle']))
        if chain.get('last_fixed_evaluation'):
            runs.add((phase['role'],chain['last_fixed_evaluation'],chain['fixed']['frozen_opponent_bundle']))
    for role,name,bundle in sorted(runs):
        run=Path(name);summary=read(run/'run_summary.json')
        for batch in summary.get('training_batches',[]):
            rollout=batch['rollout']
            if not rollout.get('optimizer_completed'):continue
            end=next(e for e in batch['recent_collector_events'] if e.get('event')=='native_optimizer_end' and e.get('policy_version')==batch['policy_version'])
            updates.append(dict(role=role,run=name,version=batch['policy_version'],
                trusted_submitted_rows=rollout['actual_steps'],Adam=rollout['native_optimizer_step_calls'],
                optimizer_seconds=end['optimizer_wall_seconds']))
        for exam in summary.get('evaluations',[]):
            for result in exam['results']:
                rows=result['rows']
                if len(rows)!=6:continue
                metrics=[r['actual_metrics'] for r in rows]
                # Full-refresh starts are checked by the existing paired protocol;
                # these denominators are also checked against actual return below.
                norms=[m['damage_dealt']/m['initial_hp'][1]-m['damage_taken']/m['initial_hp'][0] for m in metrics]
                errors=[]
                for row,m,norm in zip(rows,metrics,norms):
                    cost=sum(m.get(k,0.) for k in ('roll_request_cost_total','turn_stumble_cost_total',
                        'guard_break_cost_total','combat_preference_cost_total','frame_wait_cost_total','rolling_roll_request_cost_total'))
                    errors.append(abs(row['return']-(norm+{'win':1.,'loss':-1.}.get(m['outcome'],0)-cost
                        +m.get('damage_reward_shaping_adjustment_total',0.))))
                if max(errors)>1e-6:raise ValueError('HP/return reconstruction inconsistent; inspect denominator and costs')
                whiffs=collections.Counter()
                for m in metrics:
                    whiffs.update(m.get('light_whiff_results',{}))
                exams.append(dict(role=role,run=name,version=exam['policy_version'],label=exam['label'],
                    opponent_bundle=bundle,opponent_manifest_sha256=metrics[0]['opponent_model_manifest_sha256'],
                    games=6,seeds=[r['action_seed'] for r in rows],
                    outcomes=dict(collections.Counter(m['outcome'] or 'time_limit' for m in metrics)),
                    mean_raw_HP=statistics.mean(m['damage_dealt']-m['damage_taken'] for m in metrics),
                    mean_normalized_HP=statistics.mean(norms),light_requests=sum(m.get('light_requests',0) for m in metrics),
                    light_resolution=dict(whiffs),
                    whiff_fraction_among_classified=whiffs['whiff']/sum(whiffs[k] for k in ('whiff','damage_observed','evaded')) if sum(whiffs[k] for k in ('whiff','damage_observed','evaded')) else None,
                    return_reconstruction_error=max(errors),
                    not_standing_whiff_or_clean_punish_proof=True))
    totals={role:dict(PPO_calls=sum(u['role']==role for u in updates),
        trusted_submitted_rows=sum(u['trusted_submitted_rows'] for u in updates if u['role']==role),
        Adam=sum(u['Adam'] for u in updates if u['role']==role),
        optimization_seconds=sum(u['optimizer_seconds'] for u in updates if u['role']==role)) for role in ('main','adversary','clone')}
    report=dict(totals=totals,updates=updates,exams=exams,
        note='Only compare same learner role, opponent SHA, cadence and seeds. Standing whiffs/recovery require audit321/audit265 animation evidence; reward counts alone do not prove spacing.')
    # Read-only follow-up to the user's reset exploration change. This counts
    # attack instances, while older per-decision diagnostics remain separate.
    if ledger.get('exploration_revision', 0) >= 330:
        from audit_reset332 import audit
        report['reset332'] = [dict(role=role, opponent_bundle=bundle, **audit(name))
                              for role, name, bundle in sorted(runs)
                              if (Path(name)/'events.jsonl').exists()]
    output=ROOT/'runs/analysis/full_tactics_001/spacing163/audit328'/f'review_cycle{ledger["cycle"]:03d}.json'
    write(output,report)
    print(json.dumps(dict(output=str(output),totals=totals,exams=exams),ensure_ascii=False))


if __name__=='__main__':review()
