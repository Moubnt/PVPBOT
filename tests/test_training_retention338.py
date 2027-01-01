import json
from pathlib import Path
from scripts.retain_training_logs import eligible, maintain


def run(root, cycle, *, status='stopped_after_bounded_run', optimized=True):
    name=f'spacing328_c{cycle:03d}_main_clone_s01_a01'
    path=root/'runs/live'/name; (path/'learner').mkdir(parents=True)
    (path/'run_summary.json').write_text(json.dumps(dict(status=status,training_batches=[dict(rollout=dict(optimizer_completed=optimized))])))
    job=root/'runs/jobs'/name;job.mkdir(parents=True)
    (job/'completion.json').write_text(json.dumps(dict(returncode=0)))
    for rel in ['learner/samples.jsonl','transitions.jsonl','events.jsonl','model.zip']:
        (path/rel).write_text('preserve or explicitly prune')
    return path


def test_retention_preserves_recent_failed_unoptimized_and_nonraw(tmp_path):
    old=run(tmp_path,1);recent=run(tmp_path,9);bad=run(tmp_path,2,status='resource_stop');partial=run(tmp_path,3,optimized=False)
    paths=eligible(tmp_path,10,keep_cycles=6)
    assert set(paths)=={old/'learner/samples.jsonl',old/'transitions.jsonl'}
    report=maintain(tmp_path,10,tmp_path/'inventory.json',apply=True)
    assert len(report['files'])==2 and all(x['deleted'] for x in report['files'])
    assert (old/'model.zip').exists() and (old/'events.jsonl').exists()
    for folder in [recent,bad,partial]:assert (folder/'transitions.jsonl').exists()
    assert eligible(tmp_path,10)==[]


def test_detailed_retention_records_removed_events_and_preserves_models(tmp_path):
    old=run(tmp_path,1)
    result=maintain(tmp_path,10,tmp_path/'detailed.json',apply=True,include_detailed=True)
    assert len(result['files'])==3 and not (old/'events.jsonl').exists()
    assert (old/'model.zip').exists()
    receipt=json.loads((old/'raw_log_retention.json').read_text())
    assert receipt['raw_replay_available'] is False
    assert receipt['inventories']==[str(tmp_path/'detailed.json')]
