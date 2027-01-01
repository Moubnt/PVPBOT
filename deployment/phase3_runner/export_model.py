"""Maintainer-side export. The public client consumes data-only model packs.
Do not distribute local profile files, raw trajectories or Python checkpoints.
"""
from pathlib import Path
import argparse
import ast
import hashlib
import io
import json
import re
import shutil
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(path):
    return json.loads(path.read_bytes())

def save(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')), encoding='utf8')

def copy(origin, target):
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(origin,target)

def clean(data):
    # Provenance paths only. Retain vocabulary ordering, recompute its derived
    # schema fingerprints and leave all actual tensor inputs intact.
    from pvpbot2.animation_categories import _hash
    mapping={}
    def visit(item):
        if isinstance(item,dict):
            d={k:visit(v) for k,v in item.items()}
            if 'sha256' in item and d!=item and item['sha256']==_hash({k:v for k,v in item.items() if k!='sha256'}):
                d['sha256']=_hash({k:v for k,v in d.items() if k!='sha256'})
                mapping[item['sha256']]=d['sha256']
            return d
        if isinstance(item,list):return [visit(v) for v in item]
        if isinstance(item,str):
            s=item.replace(str(ROOT)+'\\','').replace(ROOT.as_posix()+'/','')
            if re.search(r'(?i)\b[A-Z]:[\\/]',s):raise ValueError('Private path in exported configuration')
            return mapping.get(s,s)
        return item
    return visit(data)

def export_tables(dest, backend):
    frames=backend.frames
    origin=frames.root
    folder=dest/'data/frame_data/1.17'
    manifest=frames.manifest
    m={k:manifest[k] for k in ('schema','version','catalog','game_mod_match','tae_hz','interval_semantics')}
    m['legacy_reuse']=[dict(file='legacy/frame_data.py',sha256=sha(origin.parent/'legacy/frame_data.py'))]
    copy(origin.parent/'legacy/frame_data.py',folder.parent/'legacy/frame_data.py')
    copy(origin/m['catalog']['file'],folder/m['catalog']['file'])
    flags={k:dict(events=[f for f in ('activeFrames','iframes','hyperArmour','cancels')
                          if f in (v.get('events') or {})]) for k,v in frames.raw_entries.items()}
    save(folder/'events.json',flags)
    m['sources']=[dict(file='events.json',sha256=sha(folder/'events.json'))]
    m['attribution']='Elden Ring Frame Data Explorer 1.17 • https://er-frame-data.nyasu.business/'
    save(folder/'manifest.json',m)
    pool=read(ROOT/'configs/local/game_semantics.json')
    files=[]
    for item in pool['files']:
        parts=Path(item['path']).parts
        files.append(dict(path=Path(*parts[parts.index('ModFiles'):]).as_posix(),
                          sha256=item['sha256'],require_loaded=item['require_loaded']))
    save(dest/'configs/pool_files.json',dict(enabled=True,schema=pool['schema'],mechanism_id=pool['mechanism_id'],files=files))
    for name in ['actions/base_actions.toml','precision24/physics.json','precision24/roll_motion.json',
                 'precision24/first_light.json','space24/timing.json','space24/mirror.json']:
        copy(ROOT/'configs'/name,dest/'configs'/name)

def export(dest,v):
    import torch
    import numpy as np
    from pvpbot2.full_opponent_backend import FullOpponentBackend,backend_options
    from pvpbot2.neutral_light_readout import NeutralLightPolicy
    from pvpbot2.guard_direction_policy import GuardDirectionPolicy
    from pvpbot2.roll_turn_option import RollTurnOption
    from runs.analysis.human_feedback2248 import calibration48
    from runs.analysis.human_feedback2231 import jump_policy
    torch.set_num_threads(1)
    path=ROOT/f'runs/analysis/human_restart/v{v}'
    target=dest/f'models/V{v}'
    checkpoint=path/'checkpoint'
    ready=read(path/'ready.json')
    info=read(path/'components.json')
    m=read(checkpoint/'manifest.json')
    model=checkpoint/'model.zip'
    if not (v==ready['version'] and sha(checkpoint/'manifest.json')==ready['sha']==info['checkpoint_sha256']
            and sha(model)==m['files']['model.zip'] and sha(path/'components.json')==ready['components_sha']
            and sha(checkpoint/'calibration48.json')==info['calibration48_sha']
            and sha(ROOT/'runs/analysis/human_feedback2248/calibration48.py')==info['calibration48_code']):
        raise ValueError('checkpoint identity or calibration mismatch')
    for name,expected in info['source_files'].items():
        if sha(ROOT/'pvpbot2'/name)!=expected:raise ValueError(name)
    for stem in ('jump','turn','guard'):
        if sha(path/f'{stem}.json')!=ready[stem+'_sha'] or ready[stem+'_sha']!=info[stem+'_sha']:
            raise ValueError(stem)
        copy(path/f'{stem}.json',target/f'{stem}.json')
    copy(checkpoint/'calibration48.json',target/'calibration48.json')
    with zipfile.ZipFile(model) as zip_in:
        kwargs=json.loads(zip_in.read('data'))['policy_kwargs']
        state=torch.load(io.BytesIO(zip_in.read('policy.pth')),map_location='cpu',weights_only=True)
    opt=backend_options(m,ROOT)
    data=dict(backend_options=opt,normalization=m['manifest']['fixed_normalization'],source=dict(
        policy_version=v, checkpoint=ready['sha'], weights_sha256=sha(model)),policy_kwargs=kwargs)
    native=FullOpponentBackend(ROOT,dest.parent/'export_test',data)
    b=native.backend
    proof=dict(catalog=b.frames.manifest['catalog']['sha256'],evidence=opt['full_tactics_config']['evidence_sha256'],
               backroll=opt['full_tactics_config']['backroll_light'],ranges=[[list(k),list(q)] for k,q in b.backroll_light.ranges.items()])
    b.roll_turn_option=RollTurnOption.load(path/'turn.json')
    GuardDirectionPolicy.load(path/'guard.json')
    p=NeutralLightPolicy(b.observation_space,b.action_space,lambda _:1e-4,**kwargs)
    p.load_state_dict(state,strict=True)
    p.eval().requires_grad_(False)
    p.frozen_human_native_roll=True
    b.full_tactic_manager.guard_mix_prior=calibration48.attach(p,read(checkpoint/'calibration48.json'))
    j=jump_policy.Adapter(b,read(path/'jump.json'))
    # Check numeric parity with a native frozen actor before distribution.
    from probe_policy import parity
    data['reference']=parity(p,j)
    data['proof']=proof
    portable=clean(data)
    # Redacting the absolute source path changes the vocabulary digest.
    # Re-seal only the non-trainable uint8 schema fingerprints. All learned
    # values, feature indices, scales and token indices must pass strict load.
    redacted=NeutralLightPolicy(b.observation_space,b.action_space,lambda _:1e-4,**portable['policy_kwargs'])
    changed=[]
    for k,vbuf in redacted.named_buffers():
        if k in state and k.endswith('fingerprint') and not torch.equal(state[k],vbuf):
            if vbuf.dtype!=torch.uint8 or state[k].shape!=vbuf.shape:raise ValueError(k)
            state[k]=vbuf.detach().clone()
            changed.append(k)
    redacted.load_state_dict(state,strict=True)
    if not all(torch.equal(vp,dict(p.named_parameters())[k]) for k,vp in redacted.named_parameters()):
        raise ValueError('Tensor changed during export')
    portable['redacted_schema_buffers']=changed
    save(target/'model.json',portable)
    np.savez_compressed(target/'weights.npz',**{k:v.cpu().numpy() for k,v in state.items()})
    save(target/'index.json',dict(version=v,source=data['source'],files={n:sha(target/n) for n in
         ('guard.json','turn.json','jump.json','calibration48.json','weights.npz','model.json')}))
    export_tables(dest,b)
    print('exported',v,sha(target/'index.json'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest',type=Path)
    p.add_argument('versions',type=int,nargs='+')
    a=p.parse_args()
    for version in a.versions:export(a.dest.resolve(),version)
