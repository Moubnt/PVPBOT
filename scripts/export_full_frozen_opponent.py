"""Export a SHA-bound current full policy and its exact observable contract."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

from pvpbot2.full_opponent_backend import backend_options, SCHEMA
from pvpbot2.frame_coverage_opponent import current_thrust_catalog
from pvpbot2.frame_data import FrameData


def export(source, destination, *, expected_sha256, decision_period_s=1/30):
    raw = (source/'manifest.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected_sha256:
        raise ValueError('trusted source checkpoint manifest changed')
    metadata = json.loads(raw)
    for name, sha in metadata['files'].items():
        if Path(name).name!=name or hashlib.sha256((source/name).read_bytes()).hexdigest()!=sha:
            raise ValueError('source checkpoint file mismatch')
    if metadata['normalization']['kind']!='fixed':raise ValueError('unsupported normalization')
    manifest=dict(schema=SCHEMA,source=dict(policy_version=metadata['manifest']['policy_version'],
        checkpoint_manifest_sha256=expected_sha256, model_zip_sha256=metadata['files']['model.zip']),
        backend_options=backend_options(metadata,ROOT),normalization=metadata['normalization']['config'],
        weights_sha256=metadata['files']['model.zip'],decision_period_s=decision_period_s,
        coverage_catalog=current_thrust_catalog(FrameData.load(),exclude_empty_fp=bool(
            metadata['manifest']['full_tactics_configuration']['config'].get('fp_resource_version'))),learning=False)
    destination.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(source/'model.zip',destination/'model.zip')
    (destination/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    return dict(path=str(destination),sha256=hashlib.sha256((destination/'manifest.json').read_bytes()).hexdigest())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True)
    p.add_argument('--destination',type=Path,required=True);p.add_argument('--expected-sha256',required=True)
    p.add_argument('--decision-period-seconds',type=float,default=1/30)
    a=p.parse_args();print(json.dumps(export(a.source,a.destination,expected_sha256=a.expected_sha256,
        decision_period_s=a.decision_period_seconds)))
