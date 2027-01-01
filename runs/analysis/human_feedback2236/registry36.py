"""Digest-bound V2236 human trial. Import performs no IO and starts no device."""
from hashlib import sha256
import json
from pathlib import Path

T = Path(__file__).resolve().parent
ROOT = T.parents[2]
H = T.parent/'human_restart'
FOLDER = H/'v2236'
SEALED = T/'trial01/sealed'
PARENT = '88d5868a2c5fb5190562aedeb399411f19be270b76c82d5a6b16698e456db3b7'
INHERITED = '62681f2c2732ce18575dc98900fa1135811cb6caa3e5683456870022d3e30d60'
EXPECTED = 'cb7e980823d63a293610d0f15dd041d9258f9945b11e5048274acb0deec36f9e'
COMPONENT_SHA = '720443aa9924569b73ea22339e00d698a68ff6adee3346fac41cdd668d613f3d'

from runs.analysis.human_feedback2234 import registry34 as prev
NATIVE_FILES, RUNTIME = prev.NATIVE_FILES, prev.RUNTIME
def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def runtime_files():
    return {name+'.py':sha(ROOT/'pvpbot2'/(name+'.py')) for name in RUNTIME}


def verify_core(folder, expected):
    """Check the frozen parent, all original checkpoint bytes and training ledger."""
    from runs.analysis.human_feedback2231 import branch
    ck=folder/'checkpoint'
    doc=read(ck/'manifest.json')
    m=doc['manifest']
    aux=m['auxiliary_trial']
    rc=read(SEALED/'ready.json')
    payload=read(folder/'data.json')
    parent=payload['parent_profile']
    eps=payload['episodes']
    jm,jw=branch.checked()
    jump=sha(folder/'jump.json')
    old=T.parent/'human_feedback2231'
    stats=aux['training_stats']
    return (prev.EXPECTED==PARENT and prev.COMPONENT_SHA==INHERITED
        and prev.verify_package(prev.FOLDER,PARENT,INHERITED)
        and payload['fit']['cross_sha']==sha(T/'cross.json')
        and payload['fit']['driver']==sha(T/'train36.py')
        and expected==sha(ck/'manifest.json')==rc['sha']
        and all(sha(ck/name)==sha(SEALED/'checkpoint'/name) for name in NATIVE_FILES)
        and all(doc['files'][name]==sha(ck/name) for name in NATIVE_FILES[:-1])
        and Path(rc['path'])==SEALED/'checkpoint' and Path(aux['data'])==SEALED/'data.json'
        and aux['data_sha256']==sha(folder/'data.json')==sha(SEALED/'data.json')
        and m['policy_version']==payload['policy_version']==rc['version']==2236
        and m['policy_id']=='human_restart_v2236' and rc['scope']=='human_only'
        and rc['requires_frozen_validation'] and not rc['automatic_promotion']
        and all(rc[k] for k in ('weights_checked','rng_checked','native_checkpoint','optimizer_checked'))
        and aux['adapter']==rc['adapter']==payload['rule_signature']
        and not aux['automatic_promotion'] and aux['new_ppo_updates']==aux['old_ppo_replays']==0
        and payload['source_version']==aux['source_weights_version']==parent['weights_version']==2234
        and parent['branch']=='V2234' and not parent['learning']
        and PARENT==sha(H/'v2234/checkpoint/manifest.json')==rc['parent']==aux['parent_sha']
        ==payload['source_sha']==parent['checkpoint_sha256']==m['human_restart_parent_sha256']
        and INHERITED==parent['components_sha256']==m['inherited_adapter']==rc['inherited_adapter']
        and jump==sha(SEALED/'jump.json')==rc['jump_sha']==jm['weights']==parent['jump_weights_sha256']
        ==m['jump_weights_sha256']==payload['jump_weights_sha256'] and read(folder/'jump.json')==jw
        and payload['jump_branch_frozen'] and payload['jump_files']=={
            n:sha(old/n) for n in ('contexts.py','jump_policy.py','fit_jump.py')}
        and payload['physical_mapper']=={
            'player31.py':sha(old/'player31.py'), 'batch31.py':sha(old/'batch31.py'),
            'build_human_clone_dataset.py':sha(ROOT/'scripts/build_human_clone_dataset.py')}
        and not payload['mapping_projected'] and payload['extra_rules']==payload['extra_labels']==0
        and payload['human_only'] and not payload['machine_training'] and not payload['automatic_promotion']
        and stats['paired'] and stats['games']==24 and len(eps)==len({e['episode']for e in eps})
        and {(e['group'],e['local'],e['version']) for e in eps if 'host' in e}==
            {(f'next_v{v}_01',i,v) for i in range(1,13) for v in (2234,2235)}
        and sum('host'in e for e in eps)==24
        and all(e[k]['n']>0 and e[k]['partial']==0 for e in eps for k in ('host','human') if k in e)
        and all(e['human']['n']==e['human']['legacy_verified_rows']<=e['human']['physical_candidates']
                for e in eps if 'human' in e)
        and stats['samples']=={k:sum(e[k]['n'] for e in eps if k in e) for k in ('host','human')}
        and payload['fit']['filter_sha']==sha(T/'mirror/whitelist.json')
        and payload['fit']['credit_sha']==sha(T/'credit36.py')
        and payload['fit']['dataset']==sha(T/'batch.json')
        and stats['offline_state_sha']==payload['offline_state_sha']==payload['fit']['state']
        and Path(payload['offline_state'])==T/'trial01/state.pt')


def verify_package(folder, expected, components_sha):
    if components_sha!=sha(folder/'components.json') or not verify_core(folder,expected):
        return False
    receipt=read(folder/'ready.json')
    c=read(folder/'components.json')
    return (c['version']==2236 and c['checkpoint_sha256']==expected
            and c['source_files']==runtime_files() and c['sealed_receipt_sha']==sha(SEALED/'ready.json')
            and c['guard_sha']==sha(folder/'guard.json')==sha(prev.FOLDER/'guard.json')==prev.read(prev.FOLDER/'ready.json')['guard_sha']
            and c['turn_sha']==sha(folder/'turn.json')==sha(prev.FOLDER/'turn.json')==prev.read(prev.FOLDER/'ready.json')['turn_sha']
            and c['jump_sha']==sha(folder/'jump.json')
            and receipt==dict(read(SEALED/'ready.json'),path=str(FOLDER/'checkpoint'),
                              guard_sha=c['guard_sha'],turn_sha=c['turn_sha'],components_sha=components_sha))


def validate_data(digest,manifest,receipt):
    if not EXPECTED==digest==receipt.get('sha') or EXPECTED=='UNSEALED':
        return False
    return (receipt==read(FOLDER/'ready.json')
            and manifest==read(FOLDER/'checkpoint/manifest.json')['manifest']
            and verify_package(FOLDER,EXPECTED,COMPONENT_SHA))


def verified_model(model,manifest):
    from pvpbot2.neutral_light_readout import verified_model as check_heads
    path=H/'v2234/checkpoint/manifest.json'
    if sha(path)!=PARENT:
        return False
    original=read(path)['manifest']
    aux=manifest.get('auxiliary_trial') or {}
    fixed=('policy_class','neutral_light_readout','running_heavy_readout','full_tactics_configuration',
           'fixed_normalization','frame_data','policy_training_scope','arguments')
    return (model.boundary_policy_version==manifest.get('policy_version')==2236
            and aux.get('source_weights_version')==2234
            and aux.get('parent_sha')==manifest.get('human_restart_parent_sha256')==PARENT
            and aux.get('new_ppo_updates')==aux.get('old_ppo_replays')==0
            and not aux.get('automatic_promotion',True)
            and all(manifest.get(k)==original[k] for k in fixed)
            and check_heads(model,read(H/'v2229/checkpoint/manifest.json')['manifest']))


def checked():
    if EXPECTED=='UNSEALED' or not verify_package(FOLDER,EXPECTED,COMPONENT_SHA):
        raise ValueError('invalid V2236 frozen trial or execution components')
    return read(FOLDER/'ready.json'),read(FOLDER/'jump.json')


def trial_receipt():
    from runs.analysis.human_restart import binding
    _,digest,_=binding.actor(2236)
    if digest!=EXPECTED:
        raise ValueError('changed V2236 checkpoint')
    return dict(tags=[],mode='human_only',machine_training=False,machine_evaluation=False,
                summary='24 host matches plus screened paired demonstrations. V2234 jump and both movement options retained. Frozen trial pending.',
                manifest_sha256=digest,components_sha=COMPONENT_SHA,automatic_promotion=False)


def identity(base):
    if (base['weights_version']!=2236 or base['peer']!='human' or base['learning']
            or base['checkpoint_sha256']!=EXPECTED):
        raise ValueError('invalid V2236 base')
    receipt,_=checked()
    signature=sha256((EXPECTED+COMPONENT_SHA+INHERITED+sha(__file__)+base['signature']).encode('ascii')).hexdigest()
    return dict(base,variant='v2236_paired',branch='V2236',signature=signature,jump_only=False,
                inherited_adapter=INHERITED,jump_weights_sha256=receipt['jump_sha'],
                guard_sha256=receipt['guard_sha'],turn_sha256=receipt['turn_sha'],
                components_sha256=COMPONENT_SHA)


def load_options(folder,run_id):
    from pvpbot2.guard_direction_policy import GuardDirectionPolicy
    from pvpbot2.roll_turn_option import RollTurnOption
    def seed(label):
        return int.from_bytes(sha256(f'V2236/{label}/{run_id}'.encode()).digest()[:4],'big')
    return (GuardDirectionPolicy.load(folder/'guard.json',seed=seed('guard')),
            RollTurnOption.load(folder/'turn.json',seed=seed('turn')))


arm_guard = prev.arm_guard


def attach(backend,spec):
    from runs.analysis.human_restart.binding import identity as original
    from runs.analysis.human_feedback2231.jump_policy import Adapter
    if (spec!=original(2236,True) or getattr(backend,'jump_only_attached',False)
            or getattr(backend,'jump_policy_v2231b',None) is not None
            or getattr(backend,'roll_turn_option',None) is not None):
        raise ValueError('invalid V2236 attachment')
    _,jump=checked()
    guard,turn=load_options(FOLDER,backend.run_id)
    arm_guard(backend,guard)
    backend.jump_policy_v2231b=Adapter(backend,jump)
    backend.roll_turn_option=turn
