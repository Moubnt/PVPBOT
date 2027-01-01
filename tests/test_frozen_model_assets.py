"""Exact local files and fake paired RPC. No credentials, device or network."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from pvpbot2 import frozen_model_assets as module
from pvpbot2.reactive_assets import CODE_PATHS as REACTIVE_CODE_PATHS
from pvpbot2.live_candidates import (VERSION, LIGHT_EVIDENCE, LIGHT_EVIDENCE_SHA256,
    ROLLING_LIGHT_EVIDENCE, ROLLING_LIGHT_EVIDENCE_SHA256)
from pvpbot2.roll_primitive import ACTUATOR_VERSION, DEFAULT_SOURCE_EVIDENCE

ROOT=Path(__file__).resolve().parents[1]
sha=lambda raw:hashlib.sha256(raw).hexdigest()


@pytest.fixture
def bundle(tmp_path,monkeypatch):
    files={p:b'# not executed\n' for p in (*module.WORKER_PATHS,*module.CODE_PATHS,
                                         *REACTIVE_CODE_PATHS)}
    for p in (LIGHT_EVIDENCE,ROLLING_LIGHT_EVIDENCE): files[p]=(ROOT/p).read_bytes()
    for p in (DEFAULT_SOURCE_EVIDENCE,'runs/p0/roll_short_003/roll_evidence.json','runs/p0/roll_001/summary.json'):
        files[p]=b'{"fixture":"public evidence"}'
    files.update({'data/frame_data/1.17/animations.json':b'{}',
        'data/frame_data/1.17/EquipParamWeapon.json':b'[]',
        'data/frame_data/1.17/catalog.json.gz':b'fixture catalog',
        'data/frame_data/legacy/frame_data.py':b'# fixture parser'})
    frame={'schema':'pvpbot2_frame_snapshot_v1','version':'1.17',
        'sources':[{'file':name,'sha256':sha(files['data/frame_data/1.17/'+name])}
                   for name in ('animations.json','EquipParamWeapon.json')],
        'catalog':{'file':'catalog.json.gz','sha256':sha(b'fixture catalog')},
        'legacy_reuse':[{'file':'legacy/frame_data.py','sha256':sha(b'# fixture parser')}]}
    files['data/frame_data/1.17/manifest.json']=json.dumps(frame).encode()
    manifest={'normalization':{'schema':{'prefix_schema':{'frame_catalog_sha256':sha(b'fixture catalog')}}},
              'weights_sha256':sha(b'fixture npz')}
    files['runs/export/actor.npz']=b'fixture npz'
    files['runs/export/manifest.json']=json.dumps(manifest).encode()
    equipment={'schema':'frozen_model_equipment_binding_v1','configuration_id':'fixed-f27-fixture',
        'node_id':'partner','self_name':'ExampleGuest','enemy_name':'ExampleHost','fixed_setup_verified':True,
        'inventory_ids_verified':False,'evidence_source':'user_declared_and_mechanical_f27',
        'self_light_animation':27032000,'frame_version':'1.17','frame_animations_sha256':sha(b'{}'),
        'frame_catalog_sha256':sha(b'fixture catalog'),'game_profile_sha256':'f'*64,
        'candidate_version':VERSION,'candidate_evidence_sha256':LIGHT_EVIDENCE_SHA256,
        'rolling_light_evidence_sha256':ROLLING_LIGHT_EVIDENCE_SHA256,'actuator_version':ACTUATOR_VERSION,
        'roll_direction_hold_s':.1,'evidence_refs':[]}
    files['runs/export/equipment.json']=json.dumps(equipment).encode()
    for name,raw in files.items():
        p=tmp_path/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
    private=tmp_path/'configs/local/dual_machine_link.json';private.parent.mkdir(parents=True)
    private.write_bytes(b'private fixture stays local')
    settings={'manifest_path':'runs/export/manifest.json','manifest_sha256':sha(files['runs/export/manifest.json']),
        'equipment_path':'runs/export/equipment.json','equipment_sha256':sha(files['runs/export/equipment.json']),
        'configuration_id':'fixed-f27-fixture','deterministic':False}
    # Real NPZ/architecture/source validation is covered by frozen_actor tests;
    # this fixture isolates only file selection and transfer behavior.
    monkeypatch.setattr('pvpbot2.frozen_actor_numpy.FrozenActor.load',lambda *a,**k:object())
    return tmp_path,files,settings,equipment


class Node:
    def __init__(self,files):
        self.files=dict(files);self.files['configs/local/game_semantics.json']=b'keep peer profile'
        self.calls=[];self.pushes=[];self.bad_ack=False;self.corrupt=False;self.on_manifest=None
    def rpc(self,host,config,method,args,*,timeout_s):
        assert method=='manifest' and timeout_s==120
        self.calls.append(deepcopy(args))
        result={p:{'size':len(self.files[p]),'sha256':sha(self.files[p])}for p in args['paths']if p in self.files}
        if self.on_manifest:
            hook,self.on_manifest=self.on_manifest,None;hook()
        return {'manifest':result}
    def push(self,root,host,config,path):
        name=path.relative_to(root).as_posix()
        assert not name.startswith('configs/local/')
        data=path.read_bytes();self.pushes.append(name)
        self.files[name]=b'corrupt' if self.corrupt else data
        return {'path':name,'size':len(data),'sha256':'0'*64 if self.bad_ack else sha(data)}


def sync(bundle,node):
    root,_,settings,_=bundle
    return module.sync_frozen_model_assets(root,'fake-peer',{'secret':'never-output'},settings,
                                         rpc_call=node.rpc,push_file=node.push)


def frozen_backroll_fixture(bundle, version):
    from pvpbot2.backroll_light import SPRINT_VERSION
    root,files,settings,_=bundle
    names=['runs/calibration/roll_light.json','runs/calibration/os_keys.jsonl']
    for name in names:
        p=root/name
        p.parent.mkdir(exist_ok=True,parents=True)
        p.write_bytes(name.encode())
    actor=json.loads(files['runs/export/manifest.json'])
    config={'evidence_sha256':{}}
    if version is not None:
        config['backroll_light']=dict(version=version,evidence={names[0]:sha(names[0].encode())})
        if version==SPRINT_VERSION:
            config['backroll_light']['os_key_evidence']={names[1]:sha(names[1].encode())}
    actor.update(schema='pvpbot2_frozen_full_policy_v1',learning=False,decision_period_s=1/30,
                 backend_options={'full_tactics_config':config})
    actor['normalization']['action_dimensions']=[9,3,15]
    (root/'runs/export/model.zip').write_bytes(b'fixture npz')
    encoded=json.dumps(actor).encode()
    (root/settings['manifest_path']).write_bytes(encoded)
    settings['manifest_sha256']=sha(encoded)
    return names


@pytest.mark.parametrize('mode,wanted',[('old',0),('v1',1),('v2',2)])
def test_full_frozen_transfers_only_its_own_backroll_evidence(bundle,mode,wanted):
    from pvpbot2.backroll_light import VERSION,SPRINT_VERSION
    names=frozen_backroll_fixture(bundle,{'old':None,'v1':VERSION,'v2':SPRINT_VERSION}[mode])
    node=Node({})
    receipt=sync(bundle,node)
    assert receipt['complete'] and [n for n in names if n in node.files]==names[:wanted]
    for name in names[:wanted]:
        assert node.files[name]==name.encode()
        assert next(r for r in receipt['files'] if r['path']==name)['verified']
    assert sync(bundle,node)['uploaded_files']==0


def test_frozen_v2_refuses_changed_physical_keys_before_sync(bundle):
    from pvpbot2.backroll_light import SPRINT_VERSION
    names=frozen_backroll_fixture(bundle,SPRINT_VERSION)
    (bundle[0]/names[1]).write_bytes(b'changed')
    node=Node({})
    with pytest.raises(ValueError):sync(bundle,node)
    assert node.calls==[] and node.pushes==[]


def test_all_matching_skip_and_fresh_readback_without_profile_write(bundle):
    root,files,settings,_=bundle;node=Node(files)
    result=sync(bundle,node)
    assert result['complete'] and result['uploaded_files']==0 and len(node.calls)==2
    assert not node.pushes and node.files['configs/local/game_semantics.json']==b'keep peer profile'
    assert not any(p.startswith('configs/local/')for c in node.calls for p in c['paths'])
    assert 'never-output' not in json.dumps(result)
    assert module.preflight_bundle(root,settings)==settings


def test_changed_asset_only_uploaded_and_final_hash_matches(bundle):
    _,files,_,_=bundle;node=Node(files)
    node.files['pvpbot2/frozen_model_opponent.py']=b'old version'
    result=sync(bundle,node)
    assert result['uploaded_files']==1 and node.pushes==['pvpbot2/frozen_model_opponent.py']
    assert all(r['verified']for r in result['files'])


@pytest.mark.parametrize('problem',['bad_ack','corrupt'])
def test_failure_retains_completed_evidence(bundle,problem):
    node=Node({});setattr(node,problem,True)
    with pytest.raises(module.FrozenModelAssetError)as caught:sync(bundle,node)
    assert caught.value.evidence['complete'] is False
    assert node.files['configs/local/game_semantics.json']==b'keep peer profile'


def test_source_mutation_during_rpc_is_rejected(bundle):
    root,files,_,_=bundle;node=Node(files)
    node.on_manifest=lambda:(root/'pvpbot2/frozen_model_opponent.py').write_bytes(b'changed during RPC')
    with pytest.raises(module.FrozenModelAssetError):sync(bundle,node)


@pytest.mark.parametrize('problem',['path_escape','private_path','wrong_equipment_hash','configuration',
                                   'inventory_claim','unknown_schema','unsupported_hold','extra_bundle_key'])
def test_bad_preflight_stops_before_rpc(bundle,problem):
    root,_,settings,equipment=bundle;node=Node({})
    if problem=='path_escape':settings['manifest_path']='../outside/manifest.json'
    if problem=='private_path':settings['equipment_path']='configs/local/game_semantics.json'
    if problem=='wrong_equipment_hash':settings['equipment_sha256']='0'*64
    if problem=='configuration':settings['configuration_id']='different'
    if problem=='inventory_claim':equipment['inventory_ids_verified']=True
    if problem=='unknown_schema':equipment['schema']='unknown'
    if problem=='unsupported_hold':equipment['roll_direction_hold_s']=.5
    if problem=='extra_bundle_key':settings['unexpected']=True
    if problem in ('inventory_claim','unknown_schema','unsupported_hold'):
        raw=json.dumps(equipment).encode();(root/'runs/export/equipment.json').write_bytes(raw)
        settings['equipment_sha256']=sha(raw)
    with pytest.raises(ValueError):sync(bundle,node)
    assert not node.calls and not node.pushes


def test_explicit_evidence_cannot_escape_to_local_configuration(bundle):
    root,_,settings,equipment=bundle
    equipment['evidence_refs']=[{'path':'configs/local/dual_machine_link.json','sha256':'a'*64}]
    raw=json.dumps(equipment).encode();(root/'runs/export/equipment.json').write_bytes(raw)
    settings['equipment_sha256']=sha(raw)
    with pytest.raises(ValueError):module.preflight_bundle(root,settings)


def test_exact_four_worker_flags(bundle):
    root,_,settings,_=bundle
    flags=module.worker_flags(module.preflight_bundle(root,settings))
    assert flags[::2]==['--frozen-model-manifest','--frozen-model-manifest-sha256',
                       '--frozen-model-equipment','--frozen-model-equipment-sha256']


def test_import_no_remote_torch_or_game():
    result=subprocess.run([sys.executable,'-c','import sys; import pvpbot2.frozen_model_assets; '
        'assert "pvpbot.remote.client" not in sys.modules; assert "torch" not in sys.modules; '
        'assert "pymem" not in sys.modules'],capture_output=True,text=True,timeout=15)
    assert result.returncode==0,result.stderr
