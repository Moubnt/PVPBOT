"""Digest-bound V2244 human trial. Import performs no IO and starts no device."""
from hashlib import sha256
import json
from pathlib import Path

T = Path(__file__).resolve().parent
ROOT = T.parents[2]
H = T.parent/'human_restart'
FOLDER = H/'v2244'
SEALED = T/'trial01/sealed'
DATA_2242 = '3723bd486ca52a98d4e3b333bf13ddde38f7400241c6272750a1df6dca6fd832'
DATA_2237 = 'f779bff3a1a2d3f521df5d5295f17d4718890d8eefd88b1c73c920765065903b'
DATA_2238 = 'c1e1e26f518ec2fba07c820365ea6caf97730732879bd0759ce14d5ae6f23bea'
DATA_2239 = '92ec1fb4600176a92ff2cedf96692a757ac1eb754fb1b4930b6cf93c12dbd7a1'
DATA_2240 = 'e0deff24b396083aef717f70316316d222e3d23d9ae24b07f26d040da540e4bd'
DATA_2241 = '6712a76b5b522403e08b9d5742d81ef89f66e2202d07a45c56b57a6880b82f0e'
PARENT = '94e78731dc39adc5b42e77d730ccceca63b9a4445270b7d616d4ebc52aa375c6'
INHERITED = '0ea5e2a8f16fa3c33e5734e60fb886ff0cbac284856169aa99a43f37d6876f0d'
EXPECTED = '02ec379f77ffd67cba83993ea066c2af8469da80ca5b21a2517a5dc9c4656fd9'
COMPONENT_SHA = 'd9dd2faea5950b8752e999018ecef3424f0833a5a56291ae5d62d159bc8bc555'

# V2239 inherited from V2237. All seven trials supply behavior data.
from runs.analysis.human_feedback2243 import registry43 as prev
NATIVE_FILES, RUNTIME = prev.NATIVE_FILES, prev.RUNTIME
def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def runtime_files():
    return {name+'.py':sha(ROOT/'pvpbot2'/(name+'.py')) for name in RUNTIME}


# A failed fifth round in the first run must never replace the first resumed round.
def trial_ids():
    return [f'{rid}:D_pvp:{index}' for rid,n in (
        ('live_20261230T143548_036452Z',4),('live_20261230T145009_217588Z',8)
    ) for index in range(1,n+1)]


def valid_split(episodes):
    current=[(ep['local'],ep['episode']) for ep in episodes if ep['version']==2243 and 'host' in ep]
    return sorted(current)==list(enumerate(trial_ids(),1))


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
        and payload['fit']['parent']==payload['source_version']==2243
        and payload['fit']['source']==PARENT
        and payload['fit']['policy']==2244
        and payload['fit']['physical_only'] and payload['fit']['jump_branch_frozen']
        and payload['fit']['extra_labels']==payload['fit']['extra_rules']==payload['fit']['ppo_updates']==0
        and payload['fit']['cross_sha']==sha(T/'cross.json')
        and payload['fit']['driver']==sha(T/'train44.py')
        and expected==sha(ck/'manifest.json')==rc['sha']
        and all(sha(ck/name)==sha(SEALED/'checkpoint'/name) for name in NATIVE_FILES)
        and all(doc['files'][name]==sha(ck/name) for name in NATIVE_FILES[:-1])
        and Path(rc['path'])==SEALED/'checkpoint' and Path(aux['data'])==SEALED/'data.json'
        and aux['data_sha256']==sha(folder/'data.json')==sha(SEALED/'data.json')
        and m['policy_version']==payload['policy_version']==rc['version']==2244
        and m['policy_id']=='human_restart_v2244' and rc['scope']=='human_only'
        and rc['requires_frozen_validation'] and not rc['automatic_promotion']
        and all(rc[k] for k in ('weights_checked','rng_checked','native_checkpoint','optimizer_checked'))
        and aux['adapter']==rc['adapter']==payload['rule_signature']
        and not aux['automatic_promotion'] and aux['new_ppo_updates']==aux['old_ppo_replays']==0
        and payload['source_version']==aux['source_weights_version']==parent['weights_version']==2243
        and parent['branch']=='V2243' and not parent['learning']
        and PARENT==sha(H/'v2243/checkpoint/manifest.json')==rc['parent']==aux['parent_sha']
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
        and stats['paired'] and stats['games']==84 and len(eps)==len({e['episode']for e in eps})
        and {(e['group'],e['local'],e['version']) for e in eps if 'host' in e}==
            {(f'next_v{v}_01',i,v) for i in range(1,13) for v in (2237,2238,2239,2240,2241,2242,2243)}
        and sum('host'in e for e in eps)==84 and valid_split(eps) and prev.valid_split(eps)
        and payload['paired_inputs']['next_v2243_01']['profile']==PARENT
        and payload['paired_inputs']['next_v2242_01']['profile']==DATA_2242==prev.PARENT!=PARENT
        and payload['paired_inputs']['next_v2241_01']['profile']==DATA_2241!=PARENT
        and payload['paired_inputs']['next_v2240_01']['profile']==DATA_2240!=PARENT
        and payload['paired_inputs']['next_v2239_01']['profile']==DATA_2239!=PARENT
        and payload['paired_inputs']['next_v2237_01']['profile']==DATA_2237!=PARENT
        and payload['paired_inputs']['next_v2238_01']['profile']==DATA_2238!=PARENT
        and set(payload['paired_inputs'])=={f'next_v{v}_01' for v in ('2231b','2232','2233','2234','2235','2236','2237','2238','2239','2240','2241','2242','2243')}
        and all(e['group'] in payload['paired_inputs'] and e['local'] in range(1,13)
                and e['group']==('next_v2231b_01' if e['version']==2231 else f"next_v{e['version']}_01") for e in eps)
        and len({(e['group'],e['local']) for e in eps})==len(eps)
        and all(stats['samples'][k]>0 and payload['fit']['effective_train_counts'][k]>0 for k in ('host','human'))
        and all(e[k]['n']>0 and e[k]['partial']==0 for e in eps for k in ('host','human') if k in e)
        and all(e['human']['n']==e['human']['legacy_verified_rows']<=e['human']['physical_candidates']
                for e in eps if 'human' in e)
        and payload['fit']['samples']==stats['samples']=={k:sum(e[k]['n'] for e in eps if k in e) for k in ('host','human')}
        and payload['fit']['full_game_count']==84
        and payload['fit']['local_games']==156
        and payload['fit']['local_refit_equal'] and payload['fit']['roll_refit_equal']
        and payload['fit']['local_trainer']=='reserve44.py'
        and payload['fit']['local_kind']=='protect' and payload['fit']['roll_kind']=='middle'
        and payload['fit']['setting']=='cover'
        and all(sha(T/k)==v for k,v in read(T/'selection.json')['helpers'].items())
        and payload['fit']['local_code']==sha(T/'reserve44.py')
        and payload['fit']['local_evidence']==sha(T/'space.json')
        and payload['fit']['roll_code']==sha(T/'roll44.py')
        and payload['fit']['roll_evidence']==sha(T/'window.json')
        and payload['fit']['filter_sha']==sha(T/'mirror/whitelist.json')
        and payload['fit']['credit_sha']==sha(T/'credit44.py')
        and payload['fit']['fit']==sha(T/'fit44.py')
        and payload['fit']['selection_sha']==sha(T/'selection.json')
        and payload['fit']['dataset']==sha(T/'batch.json')
        and stats['offline_state_sha']==payload['offline_state_sha']==payload['fit']['state']
        and Path(payload['offline_state'])==T/'trial01/state.pt')


def verify_package(folder, expected, components_sha):
    if components_sha!=sha(folder/'components.json') or not verify_core(folder,expected):
        return False
    receipt=read(folder/'ready.json')
    c=read(folder/'components.json')
    return (c['version']==2244 and c['checkpoint_sha256']==expected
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
    path=H/'v2243/checkpoint/manifest.json'
    if sha(path)!=PARENT:
        return False
    original=read(path)['manifest']
    aux=manifest.get('auxiliary_trial') or {}
    fixed=('policy_class','neutral_light_readout','running_heavy_readout','full_tactics_configuration',
           'fixed_normalization','frame_data','policy_training_scope','arguments')
    return (model.boundary_policy_version==manifest.get('policy_version')==2244
            and aux.get('source_weights_version')==2243
            and aux.get('parent_sha')==manifest.get('human_restart_parent_sha256')==PARENT
            and aux.get('new_ppo_updates')==aux.get('old_ppo_replays')==0
            and not aux.get('automatic_promotion',True)
            and all(manifest.get(k)==original[k] for k in fixed)
            and check_heads(model,read(H/'v2229/checkpoint/manifest.json')['manifest']))


def checked():
    if EXPECTED=='UNSEALED' or not verify_package(FOLDER,EXPECTED,COMPONENT_SHA):
        raise ValueError('invalid V2244 frozen trial or execution components')
    return read(FOLDER/'ready.json'),read(FOLDER/'jump.json')


def trial_receipt():
    from runs.analysis.human_restart import binding
    _,digest,_=binding.actor(2244)
    return _receipt_for_digest(digest)


def _receipt_for_digest(digest):
    if digest!=EXPECTED or EXPECTED=='UNSEALED':
        raise ValueError('changed V2244 checkpoint')
    return dict(tags=[],mode='human_only',machine_training=False,machine_evaluation=False,
                summary='V2243 parent and options. 84 host matches from V2237 through V2243 plus screened human demonstrations. Frozen trial pending.',
                manifest_sha256=digest,components_sha=COMPONENT_SHA,automatic_promotion=False)


def identity(base):
    return _identity_from_checked(base,checked()[0])


def _identity_from_checked(base,receipt):
    # Called with an actor-checked receipt in the same operation. Never cached.
    if receipt['sha']!=EXPECTED or receipt['components_sha']!=COMPONENT_SHA or EXPECTED=='UNSEALED':
        raise ValueError('unverified V2244 receipt')
    if (base['weights_version']!=2244 or base['peer']!='human' or base['learning']
            or base['checkpoint_sha256']!=EXPECTED):
        raise ValueError('invalid V2244 base')
    signature=sha256((EXPECTED+COMPONENT_SHA+INHERITED+sha(__file__)+base['signature']).encode('ascii')).hexdigest()
    return dict(base,variant='v2244_paired',branch='V2244',signature=signature,jump_only=False,
                inherited_adapter=INHERITED,jump_weights_sha256=receipt['jump_sha'],
                guard_sha256=receipt['guard_sha'],turn_sha256=receipt['turn_sha'],
                components_sha256=COMPONENT_SHA)


def load_options(folder,run_id):
    from pvpbot2.guard_direction_policy import GuardDirectionPolicy
    from pvpbot2.roll_turn_option import RollTurnOption
    def seed(label):
        return int.from_bytes(sha256(f'V2244/{label}/{run_id}'.encode()).digest()[:4],'big')
    return (GuardDirectionPolicy.load(folder/'guard.json',seed=seed('guard')),
            RollTurnOption.load(folder/'turn.json',seed=seed('turn')))


arm_guard = prev.arm_guard


def attach(backend,spec):
    from runs.analysis.human_restart.binding import identity as original
    if spec!=original(2244,True):
        raise ValueError('invalid V2244 descriptor')
    _attach_after_identity(backend,spec)


def _attach_after_identity(backend,spec):
    from runs.analysis.human_feedback2231.jump_policy import Adapter
    if (getattr(backend,'jump_only_attached',False)
            or getattr(backend,'jump_policy_v2231b',None) is not None
            or getattr(backend,'roll_turn_option',None) is not None):
        raise ValueError('invalid V2244 attachment')
    if (EXPECTED=='UNSEALED' or spec['checkpoint_sha256']!=EXPECTED or spec['components_sha256']!=COMPONENT_SHA
            or sha(FOLDER/'components.json')!=COMPONENT_SHA):
        raise ValueError('invalid V2244 package at attachment')
    for name,key in [('guard','guard_sha256'),('turn','turn_sha256'),('jump','jump_weights_sha256')]:
        if sha(FOLDER/(name+'.json'))!=spec[key]:
            raise ValueError('changed V2244 option: '+name)
    jump=read(FOLDER/'jump.json')
    guard,turn=load_options(FOLDER,backend.run_id)
    arm_guard(backend,guard)
    backend.jump_policy_v2231b=Adapter(backend,jump)
    backend.roll_turn_option=turn
