"""A change in HP must not silently mix two different frozen exams."""
from pathlib import Path
import pytest
from scripts.desk import resume_exam as resume, tactical_review
from scripts.train_human_clone import sha


def test_no_separate_health_control_keeps_original(tmp_path,monkeypatch):
    marker=dict(exam='original')
    monkeypatch.setattr(resume.s,'before_exam',lambda _:marker)
    assert resume.recovery_reference(tmp_path,{},None,None,None)==(marker,None)


def test_separate_health_control_requires_both_sources_and_six_healthy_games(tmp_path,monkeypatch):
    monkeypatch.setattr(resume,'ROOT',tmp_path)
    d=resume.s.desk
    original=dict(exam='before_training.json',opponent_sha='op')
    monkeypatch.setattr(resume.s,'before_exam',lambda _:original)
    file=tmp_path/'runs/live/ref/evaluations/frozen.json'
    target=tmp_path/'target'
    d.save(file,dict(version=5));d.save(target/'manifest.json',dict(version=6))
    record=dict(fixed=dict(frozen_opponent_bundle='ref'))
    source=dict(path='previous',manifest_sha256='parent',policy_version=5)
    row=dict(exam=str(file),version=5,opponent_sha='op')
    def verified(path,bundle,seed,exam):
        assert (path,bundle,seed,exam)==(Path('previous'),Path('ref'),744194,file)
        return row
    monkeypatch.setattr(tactical_review,'verified_exam',verified)
    health=[2090,2887]
    report=dict(max_hp=health,games=[dict(accounted=True) for _ in range(6)])
    monkeypatch.setattr(tactical_review,'review',lambda row:report)
    ctl=dict(health=health,chain=str(tmp_path),source_hash='parent',target_hash=sha(target/'manifest.json'),
             pending=dict(source=str(target),policy_version=6),exam_hash=sha(file),exam=row)
    def check(**changes):
        d.save(tmp_path/'separate_health_control.json',dict(ctl,**changes))
        return resume.recovery_reference(tmp_path,record,source,target,health)
    result,info=check()
    assert result==row and info['original_exam']==original['exam'] and info['health']==health
    for delta in [dict(health=[2612,2887]),dict(source_hash='wrong'),dict(target_hash='other'),
                  dict(exam_hash='changed'),dict(pending=dict(source=str(target),policy_version=7)),
                  dict(exam=dict(row,opponent_sha='other')),dict(chain='mismatch')]:
        with pytest.raises(ValueError):check(**delta)
    report['games'][0]['opening_max_hp']=[2612,2887]
    with pytest.raises(ValueError):check()
    report['games'][0]=dict(accounted=False)
    with pytest.raises(ValueError):check()
    report['games'].pop(0)
    with pytest.raises(ValueError):check()
