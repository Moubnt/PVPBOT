"""Validate the sealed V2255 artifacts. Only --install writes the new package."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from runs.analysis.human_feedback2255 import registry55 as r

T, SEALED, FOLDER = r.T, r.SEALED, r.FOLDER
REGISTRY = T/'registry55.py'


def require(condition, reason):
    if not condition:
        raise ValueError('V2255 package: '+reason)


def encode(obj):
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode()


def verify_inputs():
    from pvpbot2.guard_direction_policy import GuardDirectionPolicy
    from pvpbot2.roll_turn_option import RollTurnOption
    from runs.analysis.human_feedback2255.newdata import cache55
    from runs.analysis.human_feedback2249.build.offline49 import offline_only
    offline_only()
    expected=r.sha(SEALED/'checkpoint/manifest.json')
    require(r.verify_core(SEALED,expected),'unverified core')
    card=r.read(T/'batch.json')
    payload=r.read(SEALED/'data.json')
    fit=payload['fit']
    require(r.check_selection(fit) and r.valid_parameters(fit),'unverified selection')
    require(fit['state']==r.sha(T/'trial01/state.pt') and fit['inputs']==r.sha(T/'inputs55.py'),'wrong state')
    require(r.sha(T/'latest.json')==fit['latest'] and r.read(T/'selection.json')['reference']==r.sha(T/'reference.json'),'invalid replay')
    require(r.sha(T/'newdata/cache55.py')==card['builder'],'mapper')
    cache55.validate_card(r.read(T/'newdata/pool.json'))
    for ep in card['episodes']:
        for side in ('host','human'):
            if side not in ep:continue
            row=ep[side]
            root=r.batch_folder(ep['group'])
            source=(root/row['name']).resolve(strict=True)
            require(source.parent==root.resolve() and r.sha(source)==row['sha'],'changed input '+row['name'])
    require(fit['calibration48_sha']==r.sha(T/'trial01'/r.CALIBRATION)==r.sha(r.prev.FOLDER/'checkpoint'/r.CALIBRATION),'changed calibration')
    guard=r.prev.FOLDER/'guard.json'
    turn=r.prev.FOLDER/'turn.json'
    components=dict(version=2255, refresh=r.refresh_receipt(), alignment_sha=r.alignment_receipt(),
                    checkpoint_sha256=expected, source_files=r.runtime_files(),
                    sealed_receipt_sha=r.sha(SEALED/'ready.json'), jump_sha=r.sha(SEALED/'jump.json'),
                    guard_sha=r.sha(guard), turn_sha=r.sha(turn),
                    calibration48_sha=r.sha(SEALED/'checkpoint'/r.CALIBRATION),
                    calibration48_code=r.sha(r.CALIBRATION_CODE),
                    replay_loader_sha=r.sha(T/'source55.py'))
    GuardDirectionPolicy.load(guard,seed=1)
    RollTurnOption.load(turn,seed=2)
    return components


def pinned_code(raw, expected, components_sha):
    """Allow only a first pin, or a byte-identical verification of the existing one."""
    for name, previous, value in [('EXPECTED',r.EXPECTED,expected),('COMPONENT_SHA',r.COMPONENT_SHA,components_sha)]:
        require(previous in ('UNSEALED',value),'refusing to replace registered '+name)
        token=f"{name} = '{previous}'".encode('ascii')
        require(raw.count(token)==1,'unexpected pin location '+name)
        raw=raw.replace(token,f"{name} = '{value}'".encode('ascii'))
    compile(raw,str(REGISTRY),'exec')
    return raw


def validate_or_install(install=False):
    if not __debug__:
        raise RuntimeError('run without -O')
    c=verify_inputs()
    expected=c['checkpoint_sha256']
    encoded=encode(c)
    component_sha=hashlib.sha256(encoded).hexdigest()
    original=REGISTRY.read_bytes()
    pinned=pinned_code(original,expected,component_sha)
    receipt=dict(r.read(SEALED/'ready.json'),path=str(FOLDER/'checkpoint'),
                 guard_sha=c['guard_sha'],turn_sha=c['turn_sha'],components_sha=component_sha)
    if FOLDER.exists():
        require(FOLDER.resolve()==FOLDER and r.verify_package(FOLDER,expected,component_sha),
                'existing package differs, refusing to overwrite')
    elif install:
        # The directory rename and registry replace are separately atomic. An
        # interrupted install leaves the actor disabled until an identical rerun.
        with TemporaryDirectory(dir=r.H,prefix='.v2255-') as temp:
            stage=Path(temp)/'v2255'
            (stage/'checkpoint').mkdir(parents=True)
            for name in (*r.NATIVE_FILES,r.CALIBRATION):
                shutil.copyfile(SEALED/'checkpoint'/name,stage/'checkpoint'/name)
            for name in ('data.json','jump.json'):
                shutil.copyfile(SEALED/name,stage/name)
            for name in ('guard','turn'):
                root=r.prev.FOLDER
                shutil.copyfile(root/(name+'.json'),stage/(name+'.json'))
            (stage/'components.json').write_bytes(encoded)
            (stage/'ready.json').write_bytes(encode(receipt))
            require(r.verify_package(stage,expected,component_sha),'staged artifact validation')
            r.load_options(stage,'stage-verification')
            require(not FOLDER.exists() and REGISTRY.read_bytes()==original,'concurrent installation')
            stage.rename(FOLDER)
    if install:
        require(r.verify_package(FOLDER,expected,component_sha),'installed artifact validation')
        if original!=pinned:
            temp=REGISTRY.with_name('.registry55-'+uuid4().hex+'.tmp')
            try:
                temp.write_bytes(pinned)
                require(REGISTRY.read_bytes()==original,'concurrent registry update')
                temp.replace(REGISTRY)
            finally:
                temp.unlink(missing_ok=True)
        r.EXPECTED, r.COMPONENT_SHA=expected,component_sha
        require(r.checked()[0]==receipt,'wrong registered receipt')
    return dict(version=2255,installed=FOLDER.is_dir() and r.EXPECTED==expected and r.COMPONENT_SHA==component_sha,
                checkpoint_sha256=expected, components_sha=component_sha,guard_sha=c['guard_sha'],
                turn_sha=c['turn_sha'],jump_sha=c['jump_sha'],source_files=len(c['source_files']),
                calibration48_sha=c['calibration48_sha'],calibration48_code=c['calibration48_code'],
                replay_loader_sha=c['replay_loader_sha'], refresh=c['refresh'], alignment_sha=c['alignment_sha'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--install',action='store_true',help='write a new version only, never replace a prior model')
    print(json.dumps(validate_or_install(parser.parse_args().install),indent=2))
