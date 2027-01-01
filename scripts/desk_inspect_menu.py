"""Run one observed game-menu step on an authenticated node."""
from pathlib import Path
import argparse
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pvpbot2.training_desk import Coordinator,Peer,Worker,legacy

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('role',choices=('host','peer'))
    parser.add_argument('commands',nargs='*')
    a=parser.parse_args()
    co=Coordinator(print)
    co.guard()
    legacy().assert_no_local_controller()
    peer=Peer() if a.role=='peer' else None
    w=Worker(peer,a.role,'menu',step=' '.join(a.commands))
    w.wait(24,co.guard)
    if a.role=='peer':peer.pull(w.rel+'/game.jpg',w.folder/'game.jpg')
    print(w.folder/'game.jpg')

if __name__=='__main__':main()
