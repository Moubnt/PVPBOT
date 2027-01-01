"""Digest-bound V2249 human trial. Import performs no IO and starts no device."""
from hashlib import sha256
import json
from pathlib import Path

T = Path(__file__).resolve().parent
ROOT = T.parents[2]
H = T.parent/'human_restart'
FOLDER = H/'v2249'
SEALED = T/'trial01/sealed'
DATA_2242 = '3723bd486ca52a98d4e3b333bf13ddde38f7400241c6272750a1df6dca6fd832'
DATA_2237 = 'f779bff3a1a2d3f521df5d5295f17d4718890d8eefd88b1c73c920765065903b'
DATA_2238 = 'c1e1e26f518ec2fba07c820365ea6caf97730732879bd0759ce14d5ae6f23bea'
DATA_2239 = '92ec1fb4600176a92ff2cedf96692a757ac1eb754fb1b4930b6cf93c12dbd7a1'
DATA_2240 = 'e0deff24b396083aef717f70316316d222e3d23d9ae24b07f26d040da540e4bd'
DATA_2241 = '6712a76b5b522403e08b9d5742d81ef89f66e2202d07a45c56b57a6880b82f0e'
DATA_2243 = '94e78731dc39adc5b42e77d730ccceca63b9a4445270b7d616d4ebc52aa375c6'
DATA_2244 = '02ec379f77ffd67cba83993ea066c2af8469da80ca5b21a2517a5dc9c4656fd9'
DATA_2245 = '987c780123d50c665eeccd617dae0992e809b5a7fe7668c8756cb55af9823584'
DATA_2246 = 'fbf1cbcb6e13ade143c675f5772d9b662bcf3c2807c8ac25144204fcdd3f8b06'
DATA_2247 = '670ab02b39acc58c7075b40f4b8cfc47096899fdb104872e663907b2618a4d09'
PARENT = '9f5ca3b33ef6125e07ffb4e1a401ad4d2d5d973ba5bb94a0d3b889cb35fe10be'
INHERITED = '73a6637d7d30abcdf7fe3347fc5364388b24c4139af82f74ffc388b84bdeab7d'
EXPECTED = '31b51e9f244df45a974ed51ef0511d74aea80e687c5a3a3ecf9aa2ced9cde163'
COMPONENT_SHA = '53f75c96aa85cbc47fe6d29fcd5bf5d2a6a8c5e46ae63c53d1564a5960cd6a48'

# V2239 inherited from V2237. All twelve trials supply behavior data.
from runs.analysis.human_feedback2248 import registry48 as prev
NATIVE_FILES, RUNTIME = prev.NATIVE_FILES, prev.RUNTIME
def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def runtime_files():
    return {name+'.py':sha(ROOT/'pvpbot2'/(name+'.py')) for name in RUNTIME}


CALIBRATION='calibration48.json'
CALIBRATION_CODE=prev.T/'calibration48.py'


def read_calibration(folder,manifest):
    """Check both the serialized prior and the implementation against the sealed manifest."""
    aux=manifest.get('auxiliary_trial',{})
    if manifest.get('policy_version')!=2249 or aux.get('source_weights_version')!=2248:
        raise ValueError('reset calibration version mismatch')
    path=folder/'checkpoint'/CALIBRATION
    raw=path.read_bytes()
    if (path.resolve()!=path or sha256(raw).hexdigest()!=aux.get('calibration48_sha')
            or sha(SEALED/'checkpoint'/CALIBRATION)!=aux.get('calibration48_sha')
            or sha(prev.FOLDER/'checkpoint'/CALIBRATION)!=aux.get('calibration48_sha')
            or sha(CALIBRATION_CODE)!=aux.get('calibration48_code')):
        raise ValueError('changed V2249 reset calibration')
    from runs.analysis.human_feedback2248.calibration48 import validated
    payload=json.loads(raw)
    validated(payload)
    return payload


def _bind_prior(policy,payload,manager=None):
    # Normalized distribution and executor audit must read identical coefficients.
    from runs.analysis.human_feedback2248.calibration48 import attach
    prior=attach(policy,payload)
    if manager is not None:
        if getattr(manager,'guard_mix_prior',None) is None:
            raise ValueError('missing V2249 guard mix audit')
        if manager.config['guard_reset_exploration']!=policy.guard_reset_exploration:
            raise ValueError('different V2249 guard mix configuration')
        manager.guard_mix_prior=prior
    return prior


def apply_calibration(model,manifest,backend=None):
    """Bind an installed and pinned V2249 policy after a trusted native load."""
    path=FOLDER/'checkpoint/manifest.json'
    if (EXPECTED=='UNSEALED' or getattr(model,'boundary_policy_version',None)!=2249
            or sha(path)!=EXPECTED or read(path)['manifest']!=manifest):
        raise ValueError('unregistered or mismatched V2249 reset calibration')
    manager=None
    if backend is not None:
        manager=getattr(backend,'full_tactic_manager',None)
        if manager is None:
            raise ValueError('missing V2249 tactics manager')
    return _bind_prior(model.policy,read_calibration(FOLDER,manifest),manager)


def sync_replay(model,metadata,backend):
    """Call immediately after make_backend and before reading the first observation."""
    return apply_calibration(model,metadata['manifest'],backend)


def trial_ids():
    return [f'{rid}:D_pvp:{i}' for rid,n in (
        ('live_20261231T070402_087328Z',1),('live_20261231T071141_823131Z',11)
    ) for i in range(1,n+1)]


def valid_split(episodes):
    current=[(ep['local'],ep['episode']) for ep in episodes if ep['version']==2248 and 'host' in ep]
    return sorted(current)==list(enumerate(trial_ids(),1))


ANCHOR_STATE=T.parent/'human_feedback2241/trial01/state.pt'
ANCHOR_DIGEST='5c5de7b96c579842288aa4ff23cf07d51d59d9f9a7a423e4e0ba84a61eefd8a0'


def verified_helper(key,digest):
    path=(T/key).resolve(strict=True)
    if path==ANCHOR_STATE:
        return digest==ANCHOR_DIGEST==read(H/'v2241/data.json')['offline_state_sha']==sha(path)
    return (path.is_relative_to(T) or path==CALIBRATION_CODE) and sha(path)==digest


def check_selection(fit):
    # The signed training ledger commits to a particular selection file. Allow
    # different training recipes only when that file and the code agree.
    location=T/'selection.json'
    if sha(location)!=fit['selection_sha']:return False
    sel=read(location)
    trainer=(T/sel['trainer']).resolve(strict=True)
    helpers=sel['helpers']
    return (trainer.parent==T and trainer.name==sel['trainer']==fit['local_trainer']
        and trainer.suffix=='.py' and sha(trainer)==sel['calibration_code']==fit['local_code']
        and fit['local_kind']==sel['calibration'] and fit['setting']==sel['mode']
        and fit['local_steps']==sel['epochs']>0 and fit['local_evidence']==sel['evidence']
        and fit['roll_kind']==sel['roll'] and fit['roll_steps']==sel['roll_steps']>0
        and fit['roll_code']==sel['roll_code'] and fit['roll_evidence']==sel['roll_evidence']
        and fit['cross_sha']==sel['cross_sha']
        and helpers and all(verified_helper(k,v) for k,v in helpers.items()))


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
    try:
        read_calibration(folder,m)
    except (ValueError,TypeError,KeyError,OSError):
        return False
    return (prev.EXPECTED==PARENT and prev.COMPONENT_SHA==INHERITED
        and prev.verify_package(prev.FOLDER,PARENT,INHERITED)
        and payload['fit']['parent']==payload['source_version']==2248
        and payload['fit']['source']==PARENT
        and payload['fit']['policy']==2249
        and payload['fit']['physical_only'] and payload['fit']['jump_branch_frozen']
        and payload['fit']['extra_labels']==payload['fit']['extra_rules']==payload['fit']['ppo_updates']==0
        and payload['fit']['cross_sha']==sha(T/'cross.json')
        and payload['fit']['driver']==sha(T/'train49.py')
        and expected==sha(ck/'manifest.json')==rc['sha']
        and all(sha(ck/name)==sha(SEALED/'checkpoint'/name) for name in NATIVE_FILES)
        and all(doc['files'][name]==sha(ck/name) for name in NATIVE_FILES[:-1])
        and Path(rc['path'])==SEALED/'checkpoint' and Path(aux['data'])==SEALED/'data.json'
        and aux['data_sha256']==sha(folder/'data.json')==sha(SEALED/'data.json')
        and m['policy_version']==payload['policy_version']==rc['version']==2249
        and m['policy_id']=='human_restart_v2249' and rc['scope']=='human_only'
        and rc['requires_frozen_validation'] and not rc['automatic_promotion']
        and all(rc[k] for k in ('weights_checked','rng_checked','native_checkpoint','optimizer_checked'))
        and aux['adapter']==rc['adapter']==payload['rule_signature']
        and not aux['automatic_promotion'] and aux['new_ppo_updates']==aux['old_ppo_replays']==0
        and payload['source_version']==aux['source_weights_version']==parent['weights_version']==2248
        and parent['branch']=='V2248' and not parent['learning']
        and PARENT==sha(H/'v2248/checkpoint/manifest.json')==rc['parent']==aux['parent_sha']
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
        and stats['paired'] and stats['games']==144 and len(eps)==len({e['episode']for e in eps})
        and {(e['group'],e['local'],e['version']) for e in eps if 'host' in e}==
            {(f'next_v{v}_01',i,v) for i in range(1,13) for v in (2237,2238,2239,2240,2241,2242,2243,2244,2245,2246,2247,2248)}
        and sum('host'in e for e in eps)==144 and valid_split(eps) and prev.valid_split(eps) and prev.prev.valid_split(eps) and prev.prev.prev.valid_split(eps) and prev.prev.prev.prev.valid_split(eps) and prev.prev.prev.prev.prev.valid_split(eps) and prev.prev.prev.prev.prev.prev.valid_split(eps)
        and payload['paired_inputs']['next_v2248_01']['profile']==PARENT
        and payload['paired_inputs']['next_v2247_01']['profile']==DATA_2247==prev.PARENT!=PARENT
        and payload['paired_inputs']['next_v2246_01']['profile']==DATA_2246==prev.DATA_2246!=PARENT
        and payload['paired_inputs']['next_v2245_01']['profile']==DATA_2245==prev.DATA_2245!=PARENT
        and payload['paired_inputs']['next_v2244_01']['profile']==DATA_2244==prev.DATA_2244!=PARENT
        and payload['paired_inputs']['next_v2243_01']['profile']==DATA_2243==prev.DATA_2243!=PARENT
        and payload['paired_inputs']['next_v2242_01']['profile']==DATA_2242==prev.DATA_2242!=PARENT
        and payload['paired_inputs']['next_v2241_01']['profile']==DATA_2241!=PARENT
        and payload['paired_inputs']['next_v2240_01']['profile']==DATA_2240!=PARENT
        and payload['paired_inputs']['next_v2239_01']['profile']==DATA_2239!=PARENT
        and payload['paired_inputs']['next_v2237_01']['profile']==DATA_2237!=PARENT
        and payload['paired_inputs']['next_v2238_01']['profile']==DATA_2238!=PARENT
        and set(payload['paired_inputs'])=={f'next_v{v}_01' for v in ('2231b','2232','2233','2234','2235','2236','2237','2238','2239','2240','2241','2242','2243','2244','2245','2246','2247','2248')}
        and all(e['group'] in payload['paired_inputs'] and e['local'] in range(1,13)
                and e['group']==('next_v2231b_01' if e['version']==2231 else f"next_v{e['version']}_01") for e in eps)
        and len({(e['group'],e['local']) for e in eps})==len(eps)
        and all(stats['samples'][k]>0 and payload['fit']['effective_train_counts'][k]>0 for k in ('host','human'))
        and all(e[k]['n']>0 and e[k]['partial']==0 for e in eps for k in ('host','human') if k in e)
        and all(e['human']['n']==e['human']['legacy_verified_rows']<=e['human']['physical_candidates']
                for e in eps if 'human' in e)
        and payload['fit']['samples']==stats['samples']=={k:sum(e[k]['n'] for e in eps if k in e) for k in ('host','human')}
        and payload['fit']['full_game_count']==144
        and payload['fit']['local_games']==216
        and payload['fit']['local_refit_equal'] and payload['fit']['roll_refit_equal']
        and check_selection(payload['fit'])
        and payload['fit']['local_evidence']==sha(T/'space.json')
        and payload['fit']['roll_code']==sha(T/'roll49.py')
        and payload['fit']['roll_evidence']==sha(T/'window.json')
        and payload['fit']['filter_sha']==sha(T/'mirror/whitelist.json')
        and payload['fit']['credit_sha']==sha(T/'credit49.py')
        and payload['fit']['fit']==sha(T/'fit49.py')
        and payload['fit']['dataset']==sha(T/'batch.json')
        and stats['offline_state_sha']==payload['offline_state_sha']==payload['fit']['state']
        and Path(payload['offline_state'])==T/'trial01/state.pt')


def verify_package(folder, expected, components_sha):
    if components_sha!=sha(folder/'components.json') or not verify_core(folder,expected):
        return False
    receipt=read(folder/'ready.json')
    c=read(folder/'components.json')
    return (c['version']==2249 and c['checkpoint_sha256']==expected
            and c['source_files']==runtime_files() and c['sealed_receipt_sha']==sha(SEALED/'ready.json')
            and c['guard_sha']==sha(folder/'guard.json')==sha(prev.FOLDER/'guard.json')==prev.read(prev.FOLDER/'ready.json')['guard_sha']
            and c['turn_sha']==sha(folder/'turn.json')==sha(prev.FOLDER/'turn.json')==prev.read(prev.FOLDER/'ready.json')['turn_sha']
            and c['jump_sha']==sha(folder/'jump.json')
            and c['calibration48_sha']==sha(folder/'checkpoint'/CALIBRATION)
            and c['calibration48_code']==sha(CALIBRATION_CODE)
            and c['replay_loader_sha']==sha(T/'source49.py')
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
    path=H/'v2248/checkpoint/manifest.json'
    if sha(path)!=PARENT:
        return False
    original=read(path)['manifest']
    aux=manifest.get('auxiliary_trial') or {}
    fixed=('policy_class','neutral_light_readout','running_heavy_readout','full_tactics_configuration',
           'fixed_normalization','frame_data','policy_training_scope','arguments')
    valid=(model.boundary_policy_version==manifest.get('policy_version')==2249
            and aux.get('source_weights_version')==2248
            and aux.get('parent_sha')==manifest.get('human_restart_parent_sha256')==PARENT
            and aux.get('new_ppo_updates')==aux.get('old_ppo_replays')==0
            and not aux.get('automatic_promotion',True)
            and all(manifest.get(k)==original[k] for k in fixed)
            and check_heads(model,read(H/'v2229/checkpoint/manifest.json')['manifest']))

    if valid:
        apply_calibration(model,manifest)
    return valid


def checked():
    if EXPECTED=='UNSEALED' or not verify_package(FOLDER,EXPECTED,COMPONENT_SHA):
        raise ValueError('invalid V2249 frozen trial or execution components')
    return read(FOLDER/'ready.json'),read(FOLDER/'jump.json')


def trial_receipt():
    from runs.analysis.human_restart import binding
    _,digest,_=binding.actor(2249)
    return _receipt_for_digest(digest)


def _receipt_for_digest(digest):
    if digest!=EXPECTED or EXPECTED=='UNSEALED':
        raise ValueError('changed V2249 checkpoint')
    return dict(tags=[],mode='human_only',machine_training=False,machine_evaluation=False,
                summary='V2248 parent and options. 144 host matches from V2237 through V2248 plus screened human demonstrations. Frozen trial pending.',
                manifest_sha256=digest,components_sha=COMPONENT_SHA,automatic_promotion=False)


def identity(base):
    return _identity_from_checked(base,checked()[0])


def _identity_from_checked(base,receipt):
    # Called with an actor-checked receipt in the same operation. Never cached.
    if receipt['sha']!=EXPECTED or receipt['components_sha']!=COMPONENT_SHA or EXPECTED=='UNSEALED':
        raise ValueError('unverified V2249 receipt')
    if (base['weights_version']!=2249 or base['peer']!='human' or base['learning']
            or base['checkpoint_sha256']!=EXPECTED):
        raise ValueError('invalid V2249 base')
    signature=sha256((EXPECTED+COMPONENT_SHA+INHERITED+sha(__file__)+base['signature']).encode('ascii')).hexdigest()
    return dict(base,variant='v2249_paired',branch='V2249',signature=signature,jump_only=False,
                inherited_adapter=INHERITED,jump_weights_sha256=receipt['jump_sha'],
                guard_sha256=receipt['guard_sha'],turn_sha256=receipt['turn_sha'],
                components_sha256=COMPONENT_SHA,
                calibration48_sha=sha(FOLDER/'checkpoint'/CALIBRATION),
                calibration48_code=sha(CALIBRATION_CODE))


def load_options(folder,run_id):
    from pvpbot2.guard_direction_policy import GuardDirectionPolicy
    from pvpbot2.roll_turn_option import RollTurnOption
    def seed(label):
        return int.from_bytes(sha256(f'V2249/{label}/{run_id}'.encode()).digest()[:4],'big')
    return (GuardDirectionPolicy.load(folder/'guard.json',seed=seed('guard')),
            RollTurnOption.load(folder/'turn.json',seed=seed('turn')))


arm_guard = prev.arm_guard


def attach(backend,spec,*,model,metadata):
    from runs.analysis.human_restart.binding import identity as original
    if spec!=original(2249,True):
        raise ValueError('invalid V2249 descriptor')
    _attach_after_identity(backend,spec,model=model,metadata=metadata)


def _attach_after_identity(backend,spec,*,model,metadata):
    from runs.analysis.human_feedback2231.jump_policy import Adapter
    if (getattr(backend,'jump_only_attached',False)
            or getattr(backend,'jump_policy_v2231b',None) is not None
            or getattr(backend,'roll_turn_option',None) is not None):
        raise ValueError('invalid V2249 attachment')
    if (EXPECTED=='UNSEALED' or spec['checkpoint_sha256']!=EXPECTED or spec['components_sha256']!=COMPONENT_SHA
            or sha(FOLDER/'components.json')!=COMPONENT_SHA):
        raise ValueError('invalid V2249 package at attachment')
    for name,key in [('guard','guard_sha256'),('turn','turn_sha256'),('jump','jump_weights_sha256')]:
        if sha(FOLDER/(name+'.json'))!=spec[key]:
            raise ValueError('changed V2249 option: '+name)
    if (sha(FOLDER/'checkpoint'/CALIBRATION)!=spec['calibration48_sha']
            or sha(CALIBRATION_CODE)!=spec['calibration48_code']):
        raise ValueError('wrong V2249 calibration profile')
    sync_replay(model,metadata,backend)
    jump=read(FOLDER/'jump.json')
    guard,turn=load_options(FOLDER,backend.run_id)
    arm_guard(backend,guard)
    backend.jump_policy_v2231b=Adapter(backend,jump)
    backend.roll_turn_option=turn
