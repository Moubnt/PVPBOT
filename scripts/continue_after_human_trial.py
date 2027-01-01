"""Resume the mirror desk after a completed human trial and a new clone fit."""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pvpbot2 import desk_clone, desk_session as session, training_desk as desk


def prepare(co,human,clone):
    ctl=desk.legacy()
    import run_duel_selfplay as duel
    co.guard()
    ctl.assert_no_local_controller()
    state=desk.read(ROOT/'runs/当前状态.json')
    receipt=desk.read(human/'human_trial_receipt.json')
    folder=clone.parent
    archive=folder/'previous_human_trial.json'
    trial=desk.read(session.HUMAN_TRIAL if session.HUMAN_TRIAL.exists() else archive)
    checkpoint=Path(trial['checkpoint'])
    if (state.get('integration_owner')!='human335_capture_review' or state.get('active_run')
            or Path(state['human_capture_run']).resolve()!=human or receipt['version']!=trial['version']
            or receipt['checkpoint_sha256']!=duel.sha(checkpoint/'manifest.json')
            or receipt['PPO_updates'] or receipt['human_wins']+receipt['model_wins']>6
            or len(receipt['model_outcomes'])!=6):
        raise RuntimeError('真人场、冻结模型或控制权交接不匹配')
    ctl.assert_local_release(human)
    ctl.authenticated_peer(human)
    report=desk.read(clone/'BC_report.json')
    train=desk.read(Path(report['train_dataset'])/'manifest.json')
    validation=desk.read(Path(report['validation_dataset'])/'manifest.json')
    inputs=(human/'human_partner/human_inputs.jsonl').resolve(strict=True)
    recorded=duel.sha(inputs)
    if (report['learning_role']!='human_clone' or report['new_PPO'] or
            any(desk_clone.split_evidence(split).get(inputs)!=recorded for split in (train,validation)) or
            report['train_sha']!=train['dataset_sha256'] or report['validation_sha']!=validation['dataset_sha256'] or
            report['final']['validation']['event_weighted_NLL']>=report['initial']['validation']['event_weighted_NLL']):
        raise RuntimeError('新陪练没有通过整局留出拟合核验')
    co.guard()
    if archive.exists() and desk.read(archive)!=trial:raise ValueError('旧候选归档不一致')
    desk.save(archive,trial)
    desk.save(folder/'human_clone_receipt.json',dict(weapon=desk.MIRROR,checkpoint=str(clone),
             demonstration=str(human),report=str(clone/'BC_report.json')))
    if session.HUMAN_TRIAL.exists():
        if desk.read(session.HUMAN_TRIAL)!=trial:raise ValueError('候选在交接时发生变化')
        session.HUMAN_TRIAL.unlink()
    ctl.old.update_state(automatic_training_hold=False,human_capture_requested=False,integration_in_progress=False,
                         integration_owner='training_desk',status='mirror_training_after_human_review')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('human',type=Path)
    parser.add_argument('clone',type=Path)
    args=parser.parse_args()
    options=session.options(desk.read(session.OPTIONS))
    options.update(rounds=6,mirror_selfplay=True,ds_round=False,ds_fault=True)
    session.run(desk.Coordinator(print),options,
                prepare_course=lambda co:prepare(co,args.human.resolve(),args.clone.resolve()))
