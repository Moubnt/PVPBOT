import json
from pathlib import Path
import pytest
from scripts.prune_historical_training import inventory, apply_inventory, checked_file


def create_run(root, name='spacing328_c001_main_clone_s01_a01', status='stopped_after_bounded_run', batches=True):
    run=root/'runs/live'/name
    (run/'learner').mkdir(parents=True)
    (run/'events.jsonl').write_text('old raw trace')
    (run/'learner/review.mp4').write_text('keep recording')
    for index, tag in [(1,'initial'), (2,'batch_0001'), (3,'batch_0002')]:
        cp=run/'candidates'/f'{index:04d}_{tag}';cp.mkdir(parents=True)
        (cp/'manifest.json').write_text(json.dumps(dict(manifest=dict(policy_version=index))))
        for name in ['model.zip','extra_state.pkl','rng.pkl']:(cp/name).write_text('checkpoint payload')
    summary=dict(status=status, latest_recoverable_candidate=str(cp),
        training_batches=[dict(rollout=dict(optimizer_completed=True))] if batches else [])
    (run/'run_summary.json').write_text(json.dumps(summary))
    job=root/'runs/jobs'/run.name;job.mkdir(parents=True)
    (job/'completion.json').write_text(json.dumps(dict(returncode=0)))
    return run


def test_only_successful_old_allowlisted_files_are_pruned(tmp_path):
    old=create_run(tmp_path)
    recent=create_run(tmp_path,'spacing328_c029_clone_s01_a01')
    failed=create_run(tmp_path,'spacing328_c002_clone_s01_a01',status='failed_or_interrupted')
    evaluation=create_run(tmp_path,'spacing328_c003_clone_s01_a01',batches=False)
    human=create_run(tmp_path,'spacing335_human_session03')
    p=inventory(tmp_path,cycle=30,protected=set())
    assert len(p['files'])==7
    result=apply_inventory(tmp_path,p,tmp_path/'applied.json')
    assert result['deleted_files']==7
    assert (old/'candidates/0003_batch_0002/model.zip').exists()
    assert (old/'candidates/0001_initial/manifest.json').exists()
    assert json.loads((old/'candidates/0001_initial/pruned_checkpoint.json').read_text())['recoverable'] is False
    assert (old/'learner/review.mp4').exists()
    assert json.loads((old/'storage_retention339.json').read_text())['status']=='completed'
    for run in [recent,failed,evaluation,human]: assert (run/'events.jsonl').exists()


def test_referenced_checkpoint_and_its_raw_evidence_remain(tmp_path):
    run=create_run(tmp_path); source=run/'candidates/0001_initial'
    p=inventory(tmp_path,cycle=30,protected={source})
    assert len(p['files'])==3
    assert all(Path(x['path']).parent.name=='0002_batch_0001' for x in p['files'])


def test_changed_candidate_aborts_before_any_deletion(tmp_path):
    run=create_run(tmp_path); p=inventory(tmp_path,cycle=30,protected=set())
    (run/'events.jsonl').write_text('changed since manifest')
    with pytest.raises(RuntimeError,match='changed'):apply_inventory(tmp_path,p,tmp_path/'applied.json')
    assert (run/'candidates/0001_initial/model.zip').exists()


def test_changed_run_summary_aborts_before_any_deletion(tmp_path):
    run=create_run(tmp_path); p=inventory(tmp_path,cycle=30,protected=set())
    (run/'run_summary.json').write_text('{}')
    with pytest.raises(RuntimeError,match='changed'):apply_inventory(tmp_path,p,tmp_path/'applied.json')
    assert (run/'events.jsonl').exists()


def test_refuses_outside_workspace_and_nonallowlisted_file(tmp_path):
    run=create_run(tmp_path)
    with pytest.raises(ValueError):checked_file(tmp_path,run/'learner/review.mp4')
    outside=tmp_path/'outside.jsonl';outside.write_text('keep')
    with pytest.raises(ValueError):checked_file(tmp_path,outside)


def test_legacy_requires_age_and_current_curriculum_is_not_legacy(tmp_path):
    old=create_run(tmp_path,'spacing258_two_hour_learning')
    new=create_run(tmp_path,'spacing338_human1248_fixed1243_a01')
    assert not inventory(tmp_path,cycle=30,protected=set(),legacy_before=0)['files']
    p=inventory(tmp_path,cycle=30,protected=set(),legacy_before=10**12)
    assert len(p['files'])==7 and all(x['run']==str(old) for x in p['files'])
