"""Digest-bound V2233 human trial. Import performs no IO and starts no device."""
from hashlib import sha256
import json
from pathlib import Path

T = Path(__file__).resolve().parent
ROOT = T.parents[2]
H = T.parent/'human_restart'
FOLDER = H/'v2233'
SEALED = T/'trial01/sealed'
PARENT = 'f8a51232405977c5920f6fb2575c0e3dff98d816ab5c9957a6d49652d8124460'
INHERITED = '159b82e970cee281b4dfb265fc51daa7c02c27f3a5184baa804ed05f3663662e'
# Sealed only by the explicit package33 --install operation.
EXPECTED = 'c4d5253b21d32f459be77e81b3d6ace88bb764c55650723d71fcbce924f93d9e'
COMPONENT_SHA = '49d885c109cae856222c319cd3579207a70093b4f8c01d4bd794e35a19049b0a'

NATIVE_FILES = ('model.zip', 'extra_state.pkl', 'rng.pkl', 'manifest.json')
RUNTIME = ('guard_direction_policy', 'guard_reset_option', 'guard_reset_execution',
           'input_runtime', 'full_pvp_env', 'full_tactics', 'full_tactic_contract',
           'roll_turn_sequence', 'roll_turn_option', 'defense_cadence',
           'frozen_human_drain', 'local_game', 'guarded_roll', 'tactic_confirmation',
           'sprint_attack_gate', 'heavy_tap_scope', 'melee_hurt_scope',
           'boundary_ppo', 'full_tactic_policy')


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
    return (expected==sha(ck/'manifest.json')==rc['sha']
        and all(sha(ck/name)==sha(SEALED/'checkpoint'/name) for name in NATIVE_FILES)
        and all(doc['files'][name]==sha(ck/name) for name in NATIVE_FILES[:-1])
        and Path(rc['path'])==SEALED/'checkpoint' and Path(aux['data'])==SEALED/'data.json'
        and aux['data_sha256']==sha(folder/'data.json')==sha(SEALED/'data.json')
        and m['policy_version']==payload['policy_version']==rc['version']==2233
        and m['policy_id']=='human_restart_v2233' and rc['scope']=='human_only'
        and rc['requires_frozen_validation'] and not rc['automatic_promotion']
        and all(rc[k] for k in ('weights_checked','rng_checked','native_checkpoint','optimizer_checked'))
        and aux['adapter']==rc['adapter']==payload['rule_signature']
        and not aux['automatic_promotion'] and aux['new_ppo_updates']==aux['old_ppo_replays']==0
        and payload['source_version']==aux['source_weights_version']==parent['weights_version']==2231
        and parent['branch']=='V2231b' and not parent['learning']
        and PARENT==sha(H/'v2231/checkpoint/manifest.json')==rc['parent']==aux['parent_sha']
        ==payload['source_sha']==parent['checkpoint_sha256']==m['human_restart_parent_sha256']
        and INHERITED==parent['adapter_manifest']==m['inherited_adapter']==rc['inherited_adapter']
        and jump==sha(SEALED/'jump.json')==rc['jump_sha']==jm['weights']==parent['jump_weights_sha256']
        ==m['jump_weights_sha256']==payload['jump_weights_sha256'] and read(folder/'jump.json')==jw
        and payload['jump_branch_frozen'] and payload['jump_files']=={
            n:sha(old/n) for n in ('contexts.py','jump_policy.py','fit_jump.py')}
        and payload['physical_mapper']=={
            'player31.py':sha(old/'player31.py'), 'batch31.py':sha(old/'batch31.py'),
            'build_human_clone_dataset.py':sha(ROOT/'scripts/build_human_clone_dataset.py')}
        and not payload['mapping_projected'] and payload['extra_rules']==payload['extra_labels']==0
        and payload['human_only'] and not payload['machine_training'] and not payload['automatic_promotion']
        and stats['paired'] and len(eps)==len({e['episode'] for e in eps})==stats['games']==24
        and {(e['group'],e['local'],e['version']) for e in eps}==
            {(g,i,v) for g,v in [('next_v2231b_01',2231),('next_v2232_01',2232)] for i in range(1,13)}
        and all(e['host']['n']>0 and e['human']['n']==e['human']['legacy_verified_rows']>0
                and e['human']['partial']==0 and e['host']['partial']==0 for e in eps)
        and stats['samples']=={k:sum(e[k]['n'] for e in eps) for k in ('host','human')}
        and stats['offline_state_sha']==payload['offline_state_sha']==payload['fit']['state']
        and Path(payload['offline_state'])==T/'trial01/state.pt')


def verify_package(folder, expected, components_sha):
    if components_sha!=sha(folder/'components.json') or not verify_core(folder,expected):
        return False
    receipt=read(folder/'ready.json')
    c=read(folder/'components.json')
    return (c['version']==2233 and c['checkpoint_sha256']==expected
            and c['source_files']==runtime_files() and c['sealed_receipt_sha']==sha(SEALED/'ready.json')
            and c['guard_sha']==sha(folder/'guard.json')==sha(T/'guard/guard.json')
            and c['turn_sha']==sha(folder/'turn.json')==sha(T/'turn/turn.json')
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
    path=H/'v2231/checkpoint/manifest.json'
    if sha(path)!=PARENT:
        return False
    original=read(path)['manifest']
    aux=manifest.get('auxiliary_trial') or {}
    fixed=('policy_class','neutral_light_readout','running_heavy_readout','full_tactics_configuration',
           'fixed_normalization','frame_data','policy_training_scope','arguments')
    return (model.boundary_policy_version==manifest.get('policy_version')==2233
            and aux.get('source_weights_version')==2231
            and aux.get('parent_sha')==manifest.get('human_restart_parent_sha256')==PARENT
            and aux.get('new_ppo_updates')==aux.get('old_ppo_replays')==0
            and not aux.get('automatic_promotion',True)
            and all(manifest.get(k)==original[k] for k in fixed)
            and check_heads(model,read(H/'v2229/checkpoint/manifest.json')['manifest']))


def checked():
    if EXPECTED=='UNSEALED' or not verify_package(FOLDER,EXPECTED,COMPONENT_SHA):
        raise ValueError('invalid V2233 frozen trial or execution components')
    return read(FOLDER/'ready.json'),read(FOLDER/'jump.json')


def trial_receipt():
    from runs.analysis.human_restart import binding
    _,digest,_=binding.actor(2233)
    if digest!=EXPECTED:
        raise ValueError('changed V2233 checkpoint')
    return dict(tags=[],mode='human_only',machine_training=False,machine_evaluation=False,
                summary='24 paired human episodes. V2231b jump weights retained. Frozen trial pending.',
                manifest_sha256=digest,components_sha=COMPONENT_SHA,automatic_promotion=False)


def identity(base):
    if (base['weights_version']!=2233 or base['peer']!='human' or base['learning']
            or base['checkpoint_sha256']!=EXPECTED):
        raise ValueError('invalid V2233 base')
    receipt,_=checked()
    signature=sha256((EXPECTED+COMPONENT_SHA+INHERITED+sha(__file__)+base['signature']).encode('ascii')).hexdigest()
    return dict(base,variant='v2233_verified_turn',branch='V2233',signature=signature,jump_only=False,
                inherited_adapter=INHERITED,jump_weights_sha256=receipt['jump_sha'],
                guard_sha256=receipt['guard_sha'],turn_sha256=receipt['turn_sha'],
                components_sha256=COMPONENT_SHA)


def load_options(folder,run_id):
    from pvpbot2.guard_direction_policy import GuardDirectionPolicy
    from pvpbot2.roll_turn_option import RollTurnOption
    def seed(label):
        return int.from_bytes(sha256(f'V2233/{label}/{run_id}'.encode()).digest()[:4],'big')
    return (GuardDirectionPolicy.load(folder/'guard.json',seed=seed('guard')),
            RollTurnOption.load(folder/'turn.json',seed=seed('turn')))


def arm_guard(backend,guard):
    """The evaluator attaches before FullPVPBackend.start creates LocalGame."""
    option=backend.full_tactic_manager.guard_reset_option
    if option is None or not option.deferred_intent or option.direction_policy is not None:
        raise ValueError('incompatible V2233 Guard option')
    def enable():
        option.enable_direction_policy(guard)
        execution=backend.local.runtime._guard_reset_execution
        if option.direction_policy is not guard or execution.allow_directional is not True:
            raise RuntimeError('V2233 guard direction not enabled')
    if getattr(getattr(backend,'local',None),'runtime',None) is not None:
        enable()
        return
    start=backend.start
    def start_with_guard(*args,**kwargs):
        result=start(*args,**kwargs)
        try:
            enable()
        except BaseException:
            backend.stop('V2233_guard_setup_failed')
            backend.close()
            raise
        return result
    backend.start=start_with_guard


def attach(backend,spec):
    from runs.analysis.human_restart.binding import identity as original
    from runs.analysis.human_feedback2231.jump_policy import Adapter
    if (spec!=original(2233,True) or getattr(backend,'jump_only_attached',False)
            or getattr(backend,'jump_policy_v2231b',None) is not None
            or getattr(backend,'roll_turn_option',None) is not None):
        raise ValueError('invalid V2233 attachment')
    _,jump=checked()
    guard,turn=load_options(FOLDER,backend.run_id)
    arm_guard(backend,guard)
    backend.jump_policy_v2231b=Adapter(backend,jump)
    backend.roll_turn_option=turn
