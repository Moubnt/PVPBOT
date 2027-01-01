"""Validate a frozen V2252 human trial offline. Live play requires the explicit --live flag."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

T = Path(__file__).resolve().parent
R = T.parents[2]
sys.path.insert(0, str(R))
from runs.analysis.human_feedback2251 import trial51 as previous
from runs.analysis.human_feedback2252 import registry52
from runs.analysis.human_restart import human as h


def verified_receipt():
    # Includes the exact acknowledged V2250 F10, STOP/PAUSE and both prior releases.
    proof = previous.verified_receipt()
    for tag, (version, run_id) in registry52.BLOCKS.items():
        folder = h.D / tag
        release = h.read(folder / 'release.json')
        result = h.read(folder / 'result.json')
        source = result['source']
        h.need(release['host'] is True and release['peer_verified'] is True
               and not release['errors'] and not release['abort'] and release['returncode'] == 0,
               f'missing release for {tag}')
        h.need(result['run_id'] == run_id and result['partner'] == 'human'
               and result['updates'] == 0 and len(result['outcomes']) == 6
               and source['weights_version'] == version == 2251 and source['learning'] is False
               and source['checkpoint_sha256'] == registry52.PARENT
               and source['components_sha256'] == registry52.INHERITED,
               f'invalid frozen trial receipt for {tag}')
    h.need(set(registry52.BLOCKS) == {'next_v2251_01', 'next_v2251_02'}, 'missing V2251 block')
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--version', type=int, choices=[2252], required=True)
    parser.add_argument('--episodes', type=int, default=6, choices=range(1, 13))
    parser.add_argument('--tag', required=True)
    parser.add_argument('--live', action='store_true')
    args = parser.parse_args()
    args.jump_branch = False
    verified_receipt()
    if not args.live:
        _, spec, receipt = h._paired_trial(args)
        print('Validated profile', spec['weights_version'], spec['variant'])
        print(receipt['summary'])
        return
    with (patch.object(h.d.probe, 'MANUAL_FILE', previous.ack),
          patch.object(h.d.probe, 'MANUAL_ID', previous.rid),
          patch.object(h.d.probe, 'MANUAL_SHA', previous.fingerprint)):
        return h.live(args)


if __name__ == '__main__':
    main()
