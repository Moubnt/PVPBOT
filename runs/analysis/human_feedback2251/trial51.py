"""Offline by default. On explicit live requests use the exact previously acknowledged manual stop."""
from pathlib import Path
import argparse,sys,json
from hashlib import sha256
from unittest.mock import patch
T=Path(__file__).resolve().parent
R=T.parents[2]
sys.path.insert(0,str(R))
from runs.analysis.human_restart import human as h
from runs.analysis.reconnect2250.resume import ack, rid, fingerprint
def verified_receipt():
    if not __debug__:raise RuntimeError('checks require assertions')
    proof=h.read(ack)
    h.need(proof==dict(run=rid,ack=fingerprint,scope='dual_evaluation') and h.d.sha(h.d.a.F10)==fingerprint,
           'new stop or invalid previous acknowledgement')
    h.need(not (R/'runs/STOP').exists() and not (R/'runs/PAUSE').exists(),'stop or pause active')
    first=h.D/'next_v2250_01'
    resumed=h.D/'next_v2250_03'
    stale=h.read(first/'release.json')
    latest=h.read(resumed/'release.json')
    h.need(stale['host'] and stale['peer_verified'] and not stale['errors'] and stale['abort']=='InterruptedError',
           'missing release of manual pause')
    h.need(latest['peer_verified'] and latest['host'] and not latest['errors'] and not latest['abort']
           and latest['returncode']==0 and len(h.read(resumed/'result.json')['outcomes'])==12,
           'missing release of completed trial')
    return proof
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--version',type=int,choices=[2251],required=True)
    ap.add_argument('--episodes',type=int,default=6,choices=range(1,13))
    ap.add_argument('--tag',required=True)
    ap.add_argument('--live',action='store_true')
    a=ap.parse_args()
    a.jump_branch=False
    verified_receipt()
    if not a.live:
        _,spec,receipt=h._paired_trial(a)
        print('Validated profile',spec['weights_version'],spec['variant'])
        print(receipt['summary'])
        return
    with patch.object(h.d.probe,'MANUAL_FILE',ack),patch.object(h.d.probe,'MANUAL_ID',rid),patch.object(h.d.probe,'MANUAL_SHA',fingerprint):
        return h.live(a)
if __name__=='__main__':main()
