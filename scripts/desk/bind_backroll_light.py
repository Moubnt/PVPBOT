"""Create a separate same-weights checkpoint with a calibrated learner action contract."""
import argparse
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import shutil
import sys
import uuid

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from pvpbot2 import training_desk as desk
from pvpbot2.backroll_light import BackrollLight,VERSION,SPRINT_VERSION
from pvpbot2.frame_data import FrameData


def bind(source,dest,evidence,*,version=VERSION):
    source=source.resolve(strict=True);dest=dest.resolve()
    if dest.exists():raise FileExistsError(dest)
    old=desk.legacy().verify_checkpoint(source)
    files={p.resolve(strict=True).relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest() for p in evidence}
    contract=dict(version=version,evidence=files)
    if version==SPRINT_VERSION:
        os_files=[p.parent/'os_keys.jsonl' for p in evidence if any('light_sprint' in t['case'] for t in desk.read(p)['trials'])]
        if not os_files:raise ValueError('missing real Space matrix capture')
        contract['os_key_evidence']={p.resolve(strict=True).relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest() for p in os_files}
    BackrollLight(ROOT,contract,FrameData.load())
    meta=deepcopy(desk.read(source/'manifest.json'));m=meta['manifest'];cfg=deepcopy(m['full_tactics_configuration']['config'])
    if 'backroll_light' in cfg:raise ValueError('source already contains buffered Light contract')
    cfg['backroll_light']=contract
    stage=dest.with_name(f'.{dest.name}.partial-{uuid.uuid4().hex}');stage.mkdir(parents=True)
    config=dest/'configuration.json';desk.save(stage/config.name,cfg)
    for fname,digest in meta['files'].items():
        shutil.copy2(source/fname,stage/fname)
        if sha256((stage/fname).read_bytes()).hexdigest()!=digest:raise ValueError('checkpoint payload changed')
    m['full_tactics_configuration']=dict(path=str(config),sha256=sha256((stage/config.name).read_bytes()).hexdigest(),config=cfg)
    m['arguments']['full_tactics_config']=str(config)
    m['backroll_rule_migration']=dict(source=str(source),source_manifest_sha256=old['manifest_sha256'],
        backend_contract=version,policy_weights_optimizer_rng_and_normalization_unchanged=True,ppo_updates=0)
    desk.save(stage/'manifest.json',meta);stage.rename(dest)
    return desk.legacy().verify_checkpoint(dest)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--destination',type=Path,required=True);parser.add_argument('--evidence',type=Path,nargs='+',required=True)
    parser.add_argument('--version',choices=(VERSION,SPRINT_VERSION),default=VERSION)
    args=parser.parse_args();print(bind(args.source,args.destination,args.evidence,version=args.version))
