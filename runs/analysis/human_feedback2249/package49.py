"""Validate the sealed V2249 artifacts. Only --install writes the new package."""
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
from runs.analysis.human_feedback2249 import registry49 as r

T, SEALED, FOLDER = r.T, r.SEALED, r.FOLDER
REGISTRY = T/'registry49.py'


def require(condition, reason):
    if not condition:
        raise ValueError('V2249 package: '+reason)


def encode(obj):
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode()


def verify_light_calibration(card,fit):
    selection=r.read(T/'selection.json')
    require('local_trainer' in fit and 'trainer' in selection,'missing selected light calibration')
    require(all(r.verified_helper(k,v) for k,v in selection['helpers'].items()),'selected helpers changed')
    sources=r.read(T/'cross.json')['sources']
    require(all(r.verified_helper(k,v) for k,v in sources.items() if not (T/k).resolve().is_relative_to(T)),
            'unverified external reference')
    trainer=(T/fit['local_trainer']).resolve(strict=True)
    require(trainer.parent==T and trainer.suffix=='.py'
            and r.check_selection(fit) and fit['local_trainer']==selection['trainer']==trainer.name
            and fit['local_code']==selection['calibration_code']==r.sha(trainer)
            and fit['local_refit_equal'] and fit['local_kind']==selection['calibration']
            and 0<fit['local_steps']==selection['epochs'],'light head calibration mismatch')
    evidence=T/'space.json'
    require(fit['local_evidence']==selection['evidence']==r.sha(evidence),
            'light head evidence changed')
    ledger=r.read(evidence)
    require(ledger['data']==r.sha(T/'space.npz') and ledger['code']==r.sha(T/'space49.py')
            and ledger['source']==r.sha(T/'pool.json'),'light head feature provenance')
    require(card['sources']['next_v2248_01']['profile']==r.PARENT and
            card['sources']['next_v2247_01']['profile']==r.DATA_2247!=r.PARENT and
            card['sources']['next_v2246_01']['profile']==r.DATA_2246!=r.PARENT and
            card['sources']['next_v2245_01']['profile']==r.DATA_2245!=r.PARENT and
            card['sources']['next_v2244_01']['profile']==r.DATA_2244!=r.PARENT and
            card['sources']['next_v2243_01']['profile']==r.DATA_2243!=r.PARENT and
            card['sources']['next_v2242_01']['profile']==r.DATA_2242!=r.PARENT and
            card['sources']['next_v2241_01']['profile']==r.DATA_2241!=r.PARENT and
            card['sources']['next_v2240_01']['profile']==r.DATA_2240!=r.PARENT and
            card['sources']['next_v2239_01']['profile']==r.DATA_2239!=r.PARENT and
            card['sources']['next_v2237_01']['profile']==r.DATA_2237!=r.PARENT and
            card['sources']['next_v2238_01']['profile']==r.DATA_2238!=r.PARENT,
            'behavior policies differ from the frozen trials')
    inputs={}
    for tag,origin in card['sources'].items():
        source=(T.parent/origin['batch']).resolve(strict=True)
        require(source.parent.parent==T.parent and r.sha(source)==origin['batch_sha'],
                'source changed for '+tag)
        games=[e for e in r.read(source)['episodes'] if e['group']==tag]
        require(len(games)==12 and {e['local'] for e in games}==set(range(1,13)),
                'incomplete source for '+tag)
        for game in games:
            inputs[game['episode']]=game['host']['sha']
    require(len(inputs)==216==fit['local_games'] and inputs==ledger['inputs'],
            'light head training roster')


def verify_inputs():
    from runs.analysis.human_restart import binding
    from pvpbot2.guard_direction_policy import GuardDirectionPolicy
    from pvpbot2.roll_turn_option import RollTurnOption
    expected = r.sha(SEALED/'checkpoint/manifest.json')
    require(r.verify_core(SEALED,expected),'sealed native checkpoint or training lineage changed')
    source = r.read(SEALED/'data.json')
    require(source['parent_profile']==binding.identity(2248,True),'parent actor')
    require(source['build']==r.sha(T/'seal49.py'),'seal implementation')
    require(source['offline_state_sha']==r.sha(T/'trial01/state.pt'),'training state')
    card = r.read(T/'batch.json')
    from runs.analysis.human_feedback2249.handoff49 import verified_trials, verify_parts
    verify_parts(verified_trials(),card['episodes'],card['sources'])
    require(source['episodes']==card['episodes'] and source['paired_inputs']==card['sources']
            and source['physical_mapper']==card['physical_program'] and not card['projection']
            and not card['manual_examples'] and card['base_version']==2248,'paired source roster')
    require(source['fit']==r.read(T/'trial01/fit.json')
            and source['fit']['dataset']==r.sha(T/'batch.json')
            and source['distribution_check']==r.read(T/'trial01/drift.json'),'fit or drift')
    verify_light_calibration(card,source['fit'])
    fit=source['fit']
    calibration=r.read_calibration(SEALED,r.read(SEALED/'checkpoint/manifest.json')['manifest'])
    require(calibration==fit['calibration48']==r.read(T/'trial01'/r.CALIBRATION)
            and fit['calibration48_sha']==r.sha(SEALED/'checkpoint'/r.CALIBRATION)==r.sha(T/'trial01'/r.CALIBRATION)
            and fit['calibration48_code']==r.sha(r.CALIBRATION_CODE),'reset calibration differs from frozen V2248 weights')
    window=r.read(T/'window.json')
    require(window['program']==r.sha(T/'window49.py') and window['src']==r.sha(T/'space.json') and
            window['data']==r.sha(T/'window.npy'),'roll feature provenance')
    sel=r.read(T/'selection.json')
    require(fit['roll_refit_equal'] and fit['roll_evidence']==sel['roll_evidence']==r.sha(T/'window.json') and
            fit['roll_code']==sel['roll_code']==r.sha(T/'roll49.py') and
            fit['roll_kind']==sel['roll'] and 0<fit['roll_steps']==sel['roll_steps'],'roll fit identity')
    import numpy as np
    whitelist=r.read(T/'mirror/whitelist.json')
    require(set(whitelist)==set(card['sources']) and all(
            set(by_game)=={str(i) for i in range(1,13)} for by_game in whitelist.values()),
            'incomplete human replay roster')
    require(not card['training'] and not card['old_ppo_replays'] and card['filter_sha']==r.sha(T/'mirror/whitelist.json'),
            'incorrect frozen replay filter')
    for ep in card['episodes']:
        for side in ('host','human'):
            if side not in ep:continue
            record=ep[side]
            path=(T/'batches'/record['name']).resolve(strict=True)
            require(path.parent==(T/'batches').resolve() and record['side']==side
                    and r.sha(path)==record['sha'],'paired batch '+record['name'])
            if side=='human':
                trusted=whitelist[ep['group']][str(ep['local'])]
                with np.load(path,allow_pickle=False) as data:
                    ids=data['seq'][data['j']]
                    require(len(ids)==len(set(trusted))==len(trusted)==record['n']
                            and np.array_equal(ids,sorted(trusted)), 'unmatched human motion')
    guard=r.prev.FOLDER/'guard.json'
    turn=r.prev.FOLDER/'turn.json'
    components=dict(version=2249, checkpoint_sha256=expected, source_files=r.runtime_files(),
                    sealed_receipt_sha=r.sha(SEALED/'ready.json'), jump_sha=r.sha(SEALED/'jump.json'),
                    guard_sha=r.sha(guard), turn_sha=r.sha(turn),
                    calibration48_sha=r.sha(SEALED/'checkpoint'/r.CALIBRATION),
                    calibration48_code=r.sha(r.CALIBRATION_CODE),
                    replay_loader_sha=r.sha(T/'source49.py'))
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
        with TemporaryDirectory(dir=r.H,prefix='.v2249-') as temp:
            stage=Path(temp)/'v2249'
            (stage/'checkpoint').mkdir(parents=True)
            for name in (*r.NATIVE_FILES,r.CALIBRATION):
                shutil.copyfile(SEALED/'checkpoint'/name,stage/'checkpoint'/name)
            for name in ('data.json','jump.json'):
                shutil.copyfile(SEALED/name,stage/name)
            for name in ('guard','turn'):
                shutil.copyfile(r.prev.FOLDER/(name+'.json'),stage/(name+'.json'))
            (stage/'components.json').write_bytes(encoded)
            (stage/'ready.json').write_bytes(encode(receipt))
            require(r.verify_package(stage,expected,component_sha),'staged artifact validation')
            r.load_options(stage,'stage-verification')
            require(not FOLDER.exists() and REGISTRY.read_bytes()==original,'concurrent installation')
            stage.rename(FOLDER)
    if install:
        require(r.verify_package(FOLDER,expected,component_sha),'installed artifact validation')
        if original!=pinned:
            temp=REGISTRY.with_name('.registry49-'+uuid4().hex+'.tmp')
            try:
                temp.write_bytes(pinned)
                require(REGISTRY.read_bytes()==original,'concurrent registry update')
                temp.replace(REGISTRY)
            finally:
                temp.unlink(missing_ok=True)
        r.EXPECTED, r.COMPONENT_SHA=expected,component_sha
        require(r.checked()[0]==receipt,'wrong registered receipt')
    return dict(version=2249,installed=FOLDER.is_dir() and r.EXPECTED==expected and r.COMPONENT_SHA==component_sha,
                checkpoint_sha256=expected, components_sha=component_sha,guard_sha=c['guard_sha'],
                turn_sha=c['turn_sha'],jump_sha=c['jump_sha'],source_files=len(c['source_files']),
                calibration48_sha=c['calibration48_sha'],calibration48_code=c['calibration48_code'],
                replay_loader_sha=c['replay_loader_sha'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--install',action='store_true',help='write a new version only, never replace a prior model')
    print(json.dumps(validate_or_install(parser.parse_args().install),indent=2))
