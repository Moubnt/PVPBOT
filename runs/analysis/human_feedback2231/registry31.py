"""The human-only V2231 candidate; this entry never selects or promotes a release."""
from pathlib import Path
import json,hashlib
T=Path(__file__).resolve().parent
H=T.parent/'human_restart'
ROOT=T.parents[2]
PARENT='5d631e9ef38b58fb80a480914309a0ddcb78db7dd14a8590d0f4ddb9dfbb9e59'
EXPECTED='f8a51232405977c5920f6fb2575c0e3dff98d816ab5c9957a6d49652d8124460'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def validate_data(digest,manifest,receipt):
    folder=H/'v2231'
    aux=manifest['auxiliary_trial']
    payload=read(folder/'data.json')
    eps=payload['episodes']
    return (digest==EXPECTED==receipt['sha'] and receipt['scope']=='human_only'
        and manifest['policy_version']==payload['policy_version']==2231 and receipt['parent']==aux['parent_sha']==PARENT
        and aux['source_weights_version']==payload['source_version']==2230 and aux['old_ppo_replays']==0
        and payload['source_sha']==PARENT and payload['extra_labels']==payload['extra_rules']==0
        and aux['data_sha256']==sha(folder/'data.json') and payload['human_only'] and not payload['machine_training']
        and len(eps)==len({ep['episode']for ep in eps})==12
        and {(ep['group'],ep['local'])for ep in eps}=={(f'next_v2230_0{j}',i)for j,a in [(1,3),(2,9)] for i in range(1,a+1)}
        and all(ep['host']['n']>0 and ep['human']['n']>0 and ep['version']==2230 for ep in eps)
        and aux['training_stats']['samples']=={side:sum(ep[side]['n']for ep in eps)for side in ('host','human')}
        and not receipt['automatic_promotion'] and receipt['requires_frozen_validation'])
def verified_model(model,manifest):
    from pvpbot2.neutral_light_readout import verified_model as check_heads
    path=H/'v2230/checkpoint/manifest.json'
    if sha(path)!=PARENT:return False
    original=read(path)['manifest']
    aux=manifest.get('auxiliary_trial') or {}
    # Both fixed layers keep the original fits, which are authenticated against
    # the actual parent. Verify the candidate lineage independently, unchanged.
    return (model.boundary_policy_version==manifest.get('policy_version')==2231
        and aux.get('source_weights_version')==2230 and aux.get('parent_sha')==manifest.get('human_restart_parent_sha256')==PARENT
        and aux.get('new_ppo_updates')==aux.get('old_ppo_replays')==0 and not aux.get('automatic_promotion',True)
        and all(manifest.get(k)==original[k]for k in ('policy_class','neutral_light_readout','running_heavy_readout','full_tactics_configuration','fixed_normalization','frame_data','policy_training_scope'))
        and check_heads(model,read(H/'v2229/checkpoint/manifest.json')['manifest']))
def trial_receipt():
    from runs.analysis.human_restart import binding
    ck,digest,_=binding.actor(2231)
    if digest!=EXPECTED:raise ValueError('candidate identity changed')
    return dict(tags=[],mode='human_only',machine_training=False,machine_evaluation=False,
                summary='Paired offline update from 12 human games. Frozen human trial, strength untested.',
                manifest_sha256=digest,automatic_promotion=False)
