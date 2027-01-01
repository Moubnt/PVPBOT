"""Run the training desk's saved in-room session from a console."""
from pathlib import Path
import argparse
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pvpbot2 import desk_session as session
from pvpbot2 import training_desk as desk

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--rounds',type=int)
    parser.add_argument('--prepare',action='store_true',help='重启两个游戏并按录像步骤准备房间')
    parser.add_argument('--mirror-until-trial',action='store_true',help='内战自动续批，产生真人试打候选时停下')
    parser.add_argument('--from-checkpoint',type=Path,help='本次内战从指定主线候选开局，保留原有冻结成绩')
    args = parser.parse_args()
    values = desk.read(session.OPTIONS) if session.OPTIONS.exists() else session.DEFAULTS.copy()
    if args.rounds is not None:
        values['rounds'] = args.rounds
    if args.mirror_until_trial:
        values.update(mirror_selfplay=True,ds_round=False,ds_fault=True)
        desk.save(session.OPTIONS,session.options(values))
    session.run(desk.Coordinator(print),values,cold=args.prepare,initial_checkpoint=args.from_checkpoint)
