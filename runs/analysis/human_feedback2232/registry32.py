"""The human-only V2232 candidate; this entry never selects or promotes a release."""
from pathlib import Path
import json,hashlib
T=Path(__file__).resolve().parent
H=T.parent/'human_restart'
ROOT=T.parents[2]
PARENT='f8a51232405977c5920f6fb2575c0e3dff98d816ab5c9957a6d49652d8124460'
EXPECTED='73c793937821dd16357cec8446dbacfb97ea01ad8ea2e27b9607abefb5a92f5f'
INHERITED='159b82e970cee281b4dfb265fc51daa7c02c27f3a5184baa804ed05f3663662e'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def validate_data(digest,manifest,receipt):
    folder=H/'v2232'
    aux=manifest['auxiliary_trial']
    payload=read(folder/'data.json')
    eps=payload['episodes']
    return (digest==EXPECTED==receipt['sha'] and receipt['scope']=='human_only'
        and manifest['policy_version']==payload['policy_version']==2232 and receipt['parent']==aux['parent_sha']==PARENT
        and aux['source_weights_version']==payload['source_version']==2231 and aux['old_ppo_replays']==0
        and payload['parent_profile']['branch']=='V2231b' and payload['parent_profile']['adapter_manifest']==INHERITED
        and payload['jump_weights_sha256']==receipt['jump_sha']==sha(folder/'jump.json')==manifest['jump_weights_sha256']
        and payload['jump_files']=={f:sha(T/f)for f in ('jump32.py','learn_jump32.py','probe32.py')}
        and payload['source_sha']==PARENT and payload['extra_labels']==payload['extra_rules']==0
        and aux['data_sha256']==sha(folder/'data.json') and payload['human_only'] and not payload['machine_training']
        and len(eps)==len({ep['episode']for ep in eps})==12
        and {(ep['group'],ep['local'])for ep in eps}=={('next_v2231b_01',i)for i in range(1,13)}
        and all(ep['host']['n']>0 and ep['human']['n']>0 and ep['version']==2231 for ep in eps)
        and aux['training_stats']['samples']=={side:sum(ep[side]['n']for ep in eps)for side in ('host','human')}
        and not receipt['automatic_promotion'] and receipt['requires_frozen_validation'])
def verified_model(model,manifest):
    from pvpbot2.neutral_light_readout import verified_model as check_heads
    path=H/'v2231/checkpoint/manifest.json'
    if sha(path)!=PARENT:return False
    original=read(path)['manifest']
    aux=manifest.get('auxiliary_trial') or {}
    # Both fixed layers keep the original fits, which are authenticated against
    # the actual parent. Verify the candidate lineage independently, unchanged.
    return (model.boundary_policy_version==manifest.get('policy_version')==2232
        and aux.get('source_weights_version')==2231 and aux.get('parent_sha')==manifest.get('human_restart_parent_sha256')==PARENT
        and aux.get('new_ppo_updates')==aux.get('old_ppo_replays')==0 and not aux.get('automatic_promotion',True)
        and all(manifest.get(k)==original[k]for k in ('policy_class','neutral_light_readout','running_heavy_readout','full_tactics_configuration','fixed_normalization','frame_data','policy_training_scope'))
        and check_heads(model,read(H/'v2229/checkpoint/manifest.json')['manifest']))
def trial_receipt():
    from runs.analysis.human_restart import binding
    ck,digest,_=binding.actor(2232)
    if digest!=EXPECTED:raise ValueError('candidate identity changed')
    return dict(tags=[],mode='human_only',machine_training=False,machine_evaluation=False,
                summary='Paired offline update from 12 human games. Frozen human trial, strength untested.',
                manifest_sha256=digest,automatic_promotion=False)

def checked():
    from runs.analysis.human_feedback2231.branch import checked as parent
    r=read(H/'v2232/ready.json')
    src=H/'v2232/checkpoint/manifest.json'
    if sha(src)!=EXPECTED or not validate_data(EXPECTED,read(src)['manifest'],r):
        raise ValueError("invalid V2232 branch")
    w=read(H/'v2232/jump.json')
    if (w['format']!='v2232_residual_exchange_v1' or w['parent']!=INHERITED or w['prior']!=parent()[1]
        or set(w['heads'])!={'still','run','light','heavy','defer'}):
        raise ValueError("wrong jump profile")
    return r,w
def identity(base):
    if base['weights_version']!=2232 or base['peer']!='human' or base['learning'] or base['checkpoint_sha256']!=EXPECTED:
        raise ValueError("wrong base")
    r,_=checked()
    sig=hashlib.sha256((EXPECTED+INHERITED+r['jump_sha']+sha(Path(__file__))+base['signature']).encode('ascii')).hexdigest()
    return dict(base,variant='v2232_joint_feedback',jump_only=False,branch='V2232',signature=sig,
        inherited_adapter=INHERITED,jump_weights_sha256=r['jump_sha'])
def attach(backend,spec):
    from runs.analysis.human_restart.binding import identity as original
    from .jump32 import Adapter
    if spec!=original(2232,True) or getattr(backend,'jump_only_attached',False) or getattr(backend,'jump_policy_v2231b',None):
        raise ValueError("invalid V2232 attachment")
    _,weights=checked()
    backend.jump_policy_v2231b=Adapter(backend,weights)
