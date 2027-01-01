"""Freeze the source on a matched exam, then continue a supervised candidate with native PPO."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from pvpbot2 import desk_session as session
from pvpbot2 import training_desk as desk
from pvpbot2.input_runtime import WindowsControlMutex
from scripts.desk import tactical_review as tactics
from scripts.desk.branch_segments import series
from scripts.desk.compare_human_branch import exam_plan


def launch(candidate, previous_run, opponent, reference_only=False):
    plan,_,bundle,comparison=exam_plan(candidate,opponent,744194)
    dest=comparison/'native_continuation'
    source=Path(plan['source'])
    if previous_run.parent!=ROOT/'runs/live':
        raise ValueError('需要最近一次双端释放的实战目录')
    co=desk.Coordinator(print)
    options=desk.read(session.OPTIONS)
    options.update(mirror_selfplay=True,ds_fault=True,ds_round=False)

    def baseline(coordinator):
        coordinator.guard()
        ctl=desk.legacy();ctl.assert_no_local_controller()
        ctl.assert_local_release(previous_run);ctl.authenticated_peer(previous_run)
        from scripts.train_live import source_manifest
        identity=[plan['base_sha'],plan['opponent_sha'],plan['seed'],source_manifest(ROOT)]
        ref=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:20]
        first=ROOT/'runs/live'/('mirror_reference_'+ref)
        result=series(source,bundle,plan['seed'],first,previous_run,tactics.HOME/'source_exams'/ref)
        if result['checkpoint_sha256']!=plan['base_sha'] or result['opponent_sha']!=plan['opponent_sha']:
            raise ValueError('冻结源或对手不一致')
        measured=tactics.review(result)
        if not all(g['accounted'] for g in measured['games']):
            raise ValueError('实际双方血量事件不完整')
        path=tactics.HOME/'matched_references'/measured['protocol']
        if (path/'review.json').exists():
            cached=desk.read(path/'review.json')
            if cached['review_version']!=measured['review_version'] or cached['version']>measured['version']:
                raise ValueError('已有同条件基线与源版本冲突')
        else:
            tactics.videos(measured,path)
            desk.save(path/'review.json',measured)
        desk.save(dest/'baseline.json',dict(exam=result,review=str(path/'review.json'),plan=plan))
        coordinator.guard()

    if reference_only:
        mutex=WindowsControlMutex('Global\\PVPBOT2_DESK_SESSION_V1')
        mutex.acquire()
        try:baseline(co)
        finally:mutex.close()
    else:
        session.run(co,options,prepare_course=baseline,initial_checkpoint=candidate)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate',type=Path,required=True)
    parser.add_argument('--previous-run',type=Path,required=True)
    parser.add_argument('--opponent',choices=('anchor','clone'),default='anchor')
    parser.add_argument('--reference-only',action='store_true')
    args=parser.parse_args()
    launch(args.candidate.resolve(strict=True),args.previous_run.resolve(strict=True),args.opponent,args.reference_only)
