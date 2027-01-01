"""Explicit boundary promotion from fixed-opponent, two-seed evidence.

Import is pure. No change unless --apply, no live controller, no stop and strong
actual HP evidence for the exact saved main candidate. Older bundles are kept.
"""
from pathlib import Path
import argparse,sys,statistics,json,math
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'runs/analysis/full_tactics_001/spacing163')]
from run_duel_selfplay import read,write,sha,export_bundle,PLAN,LEDGER
from pvpbot2.hp_audit import record_damage_edge


def qualifies(exams):
    if len(exams)!=2:return False
    keys=('version','opponent_manifest_sha256','configuration_sha256','decision_period_s','protocol')
    if any(exams[0].get(k) is None or exams[0].get(k)!=exams[1].get(k) for k in keys):return False
    if exams[0]['decision_period_s']!=.1:return False
    a,b=(e.get('seeds',[]) for e in exams)
    if len(a)!=6 or len(b)!=6 or len(set(a+b))!=12:return False
    if any(e.get('role')!='main' or e.get('games')!=6 or e.get('trusted') is not True for e in exams):return False
    if any(e['mean_normalized_HP']<.1 or e['mean_raw_HP']<=0 for e in exams):return False
    return (statistics.mean(e['mean_normalized_HP'] for e in exams)>=.2
            and statistics.mean(e['mean_raw_HP'] for e in exams)>=500
            and sum(e.get('outcomes',{}).get('win',0) for e in exams)>=9)


def main():
    import run_long265 as ctl
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--runs',nargs=2,type=Path,required=True)
    parser.add_argument('--apply',action='store_true');args=parser.parse_args()
    ledger=read(LEDGER);plan=read(PLAN);candidate=Path(ledger['main_checkpoint']);proof=ctl.verify_checkpoint(candidate)
    exams=[]
    for run in args.runs:
        summary=read(run/'run_summary.json');cfg=read(run/'configuration.json')
        if summary['status']!='stopped_after_bounded_run' or summary.get('error') or summary.get('checkpoint_failures'):
            raise ValueError('evaluation not complete')
        if summary.get('training_batches') or cfg['mode']!='evaluate':raise ValueError('use independent frozen exams')
        initial=summary['initial_checkpoint_metadata']
        # Full source identity, not just a reused policy version number.
        if initial['manifest']['policy_version']!=proof['policy_version']:raise ValueError('wrong candidate version')
        if initial['files']!=read(candidate/'manifest.json')['files']:raise ValueError('different candidate weights/RNG')
        frozen=cfg['frozen_model_opponent']; manifest_path=ROOT/frozen['manifest_path']
        if sha(manifest_path)!=frozen['manifest_sha256']:raise ValueError('opponent identity changed')
        period=read(manifest_path)['decision_period_s']
        shape=cfg['full_tactics_configuration']['sha256']
        if shape!=initial['manifest']['full_tactics_configuration']['sha256']:raise ValueError('evaluation configuration mismatch')
        arguments=cfg['arguments']
        protocol=dict(learner_period_s=arguments['control_period_seconds'],
            runtime_code_sha256=cfg['code_sha256'],
            roll_timing_sha256=sha(arguments['roll_timing_config']),
            whiff_cost_hp=arguments['attack_whiff_cost_hp'],roll_cost=arguments['roll_request_cost'],
            trial_seconds=cfg['trial_horizons']['evaluation_trial_seconds'],
            equipment_sha256=frozen['equipment_sha256'],deterministic=frozen['deterministic'])
        if protocol['trial_seconds']!=180:raise ValueError('not a six by 180 second exam')
        all_rows=[x for exam in summary.get('evaluations',[]) for result in exam['results'] for x in result['rows']]
        if len(all_rows)!=6:raise ValueError('expected exactly six independent games per run')
        ids={x['episode_id'] for x in all_rows};edges={}
        with (run/'transitions.jsonl').open(encoding='utf8') as stream:
            for line in stream:
                t=json.loads(line)
                if t.get('event')!='transition' or t['before']['episode_id'] not in ids:continue
                ep=t['before']['episode_id']
                for h in t.get('hp_events',[]):
                    if h['kind']=='damage' and h['scope']=='combat':
                        if h.get('max_hp',0)<=0 or not math.isfinite(h['amount']):raise ValueError('invalid damage edge')
                        record_damage_edge(edges, ep, h)
        for exam in summary.get('evaluations',[]):
            for result in exam['results']:
                rows=result['rows']
                if len(rows)!=6:continue
                metrics=[x['actual_metrics'] for x in rows]
                from collections import Counter
                if len({x['episode_id'] for x in rows})!=6 or result['policy_kind']!='model' or result['evaluation_trial_seconds']!=180:
                    raise ValueError('wrong evaluation protocol')
                if exam['policy_version']!=proof['policy_version']:raise ValueError('wrong evaluated version')
                norm=[]
                for m in metrics:
                    if m['opponent_model_manifest_sha256']!=frozen['manifest_sha256'] or m['outcome'] not in ('win','loss','draw','timeout','mutual_death','simultaneous_death'):
                        raise ValueError('inconsistent opponent or outcome')
                    ee=[h for key,h in edges.items() if key[0]==m['episode_id']]
                    for actor,key in [('self','damage_taken'),('enemy','damage_dealt')]:
                        if abs(sum(h['amount'] for h in ee if h['actor']==actor)-m[key])>.01:raise ValueError('raw HP ledger mismatch')
                    norm.append(sum((1 if h['actor']=='enemy' else -1)*h['amount']/h['max_hp'] for h in ee))
                exams.append(dict(run=str(run),role='main',version=exam['policy_version'],games=6,trusted=True,
                  configuration_sha256=shape,decision_period_s=period,protocol=protocol,
                  opponent_manifest_sha256=metrics[0]['opponent_model_manifest_sha256'],seeds=[x['action_seed'] for x in rows],
                  mean_raw_HP=statistics.mean(m['damage_dealt']-m['damage_taken'] for m in metrics),
                  mean_normalized_HP=statistics.mean(norm),outcomes=dict(Counter(m['outcome'] for m in metrics))))
    passed=qualifies(exams);report=dict(candidate=str(candidate),candidate_manifest_sha256=sha(candidate/'manifest.json'),exams=exams,qualified=passed,applied=False)
    if args.apply:
        if not passed:raise ValueError('large-advantage evidence not satisfied')
        if ledger['status'] not in ('prepared','completed_cycle','completed_time_limit'):raise ValueError('not a settled boundary')
        ctl.assert_no_local_controller()
        if ctl.stop_reason(ROOT):raise ValueError('user stop active')
        for run in args.runs:ctl.assert_local_release(run)
        ctl.authenticated_peer(args.runs[-1])
        # Compare against the newest historical opponent; never promote by beating
        # a forgotten weaker anchor while ignoring the current training level.
        pool=plan.get('anchor_pool',[plan['anchor_bundle']]);target=read(pool[-1])
        if exams[0]['opponent_manifest_sha256']!=target['manifest_sha256']:raise ValueError('not latest pool opponent')
        bundle=export_bundle(candidate,ROOT/'runs/frozen_opponents'/f'duel333_anchor_main_v{proof["policy_version"]}',plan['anchor_bundle'])
        if bundle not in pool:pool.append(bundle)
        retired=[]
        while len(pool)>3:retired.append(pool.pop(1))
        plan['anchor_pool']=pool;plan.setdefault('anchor_pool_retired',[]).extend(retired)
        report.update(applied=True,bundle=bundle,pool=pool)
        plan.setdefault('anchor_promotions',[]).append(report);write(PLAN,plan)
    output=ROOT/'runs/training_tracks/duel328'/f'promotion_v{proof["policy_version"]}.json';write(output,report);print(output)


if __name__=='__main__':main()
