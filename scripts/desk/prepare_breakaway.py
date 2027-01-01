"""Bind the peer rule to the measured mirror equipment and observation schema."""
from pathlib import Path
import hashlib
import os
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from pvpbot2 import breakaway_opponent as rule, desk_session as s
from pvpbot2.frozen_model_assets import preflight_bundle


def prepare(variant='wall'):
    d=s.desk
    if variant=='anchor':
        from pvpbot2 import desk_mirror
        from pvpbot2.anchor_pressure_opponent import CONFIG,BASE_SHA
        course=d.read(desk_mirror.COURSE)
        base=d.read(Path(course['anchor_bundle']))
        if base['manifest_sha256']!=course['anchor_sha']:raise ValueError('固定陪练的身份发生变化')
        config=CONFIG
    else:
        config={'wall':rule.ESCAPE_CONFIG,'pressure':rule.PRESSURE_CONFIG}[variant]
        base=d.read(s.opponent_assets(d.MIRROR)/'bundle.json')
    preflight_bundle(ROOT,base)
    manifest=d.read(ROOT/base['manifest_path'])
    if variant=='anchor':
        if manifest['weights_sha256']!=BASE_SHA or manifest['source']['policy_version']!=1391:
            raise ValueError('陪练变体需要原冻结 v1391')
        manifest.update(rule_opponent=config,rule_scope='Frozen v1391 at its original cadence with observable recovery counters and wall escapes.')
    else:
        manifest.update(rule_opponent=config,decision_period_s=1/30,
                        rule_scope='Weights provide the observation contract. The peer uses the frozen breakaway rule.')
    dest=d.STATE/'mirror_selfplay'/config['version']
    dest.mkdir(exist_ok=True)
    weights=dest/'model.zip'
    if not weights.exists():os.link((ROOT/base['manifest_path']).with_name('model.zip'),weights)
    filename=dest/'manifest.json'
    if filename.exists():
        if d.read(filename)!=manifest:raise ValueError('immutable opponent changed')
    else:d.save(filename,manifest)
    bundle=dict(base,manifest_path=filename.relative_to(ROOT).as_posix(),
                manifest_sha256=hashlib.sha256(filename.read_bytes()).hexdigest())
    preflight_bundle(ROOT,bundle)
    result=dest/'bundle.json'
    if result.exists():
        if d.read(result)!=bundle:raise ValueError('immutable bundle changed')
    else:d.save(result,bundle)
    return result

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant',choices=('wall','pressure','anchor'),default='wall')
    print(prepare(parser.parse_args().variant))
