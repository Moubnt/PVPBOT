"""Frozen human-only V2250. Resolve the complete lineage before every trial."""
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from runs.analysis.human_feedback2249 import registry49 as prev
from runs.analysis.human_feedback2249.registry49 import (
    DATA_2237, DATA_2238, DATA_2239, DATA_2240, DATA_2241, DATA_2242,
    DATA_2243, DATA_2244, DATA_2245, DATA_2246, DATA_2247,
    CALIBRATION, CALIBRATION_CODE, NATIVE_FILES, RUNTIME,
    read, sha, runtime_files, arm_guard,
)

T = Path(__file__).resolve().parent
ROOT = T.parents[2]
H = T.parent/'human_restart'
FOLDER = H/'v2250'
SEALED = T/'trial01/sealed'
DATA_2248 = prev.PARENT
PARENT = '31b51e9f244df45a974ed51ef0511d74aea80e687c5a3a3ecf9aa2ced9cde163'
INHERITED = '53f75c96aa85cbc47fe6d29fcd5bf5d2a6a8c5e46ae63c53d1564a5960cd6a48'
EXPECTED = '1999c0022307921b232d680ce10de6e47a6cc40a7f1c7400d358e18da67dbc86'
COMPONENT_SHA = 'd1f53c2582f8dcf2e794e0b0d6891e4cd4deef2557dbbf2743f43ac9f029778e'

# V2241 also appears in the archive. Keep each new three-game trial separate.
BLOCKS = {
    'cmp2249_block1': (2249, 'live_20261231T083806_572563Z'),
    'cmp2241_block2': (2241, 'live_20261231T084657_789492Z'),
    'cmp2241_block3': (2241, 'live_20261231T085550_314288Z'),
    'cmp2249_block4': (2249, 'live_20261231T090337_672634Z'),
}
ARCHIVE_SHA = '05b012d82b0da354227e1f79e49201b1e55b0f4da7172014e2095e789c402b49'
GAMES = 156
ROLES = ('host', 'human')
CORE_PARAMETERS = frozenset(
    f'{head}.{layer}.{key}'
    for head in ('mlp_extractor.animation_policy', 'sprint_only_residual.net', 'tactic_only_residual.net')
    for layer in (0, 2)
    for key in ('weight', 'bias')
)
SPACING_PARAMETERS = frozenset(
    f'spacing_light_readout.net.{layer}.{key}'
    for layer in (0, 2) for key in ('weight', 'bias')
)
ELIGIBLE = CORE_PARAMETERS | SPACING_PARAMETERS


def _registered():
    return EXPECTED != 'UNSEALED' and COMPONENT_SHA != 'UNSEALED'


def read_calibration(folder,manifest):
    """Check both the serialized prior and the implementation against the sealed manifest."""
    aux=manifest.get('auxiliary_trial',{})
    if manifest.get('policy_version')!=2250 or aux.get('source_weights_version')!=2249:
        raise ValueError('reset calibration version mismatch')
    path=folder/'checkpoint'/CALIBRATION
    raw=path.read_bytes()
    if (path.resolve()!=path or sha256(raw).hexdigest()!=aux.get('calibration48_sha')
            or sha(SEALED/'checkpoint'/CALIBRATION)!=aux.get('calibration48_sha')
            or sha(prev.FOLDER/'checkpoint'/CALIBRATION)!=aux.get('calibration48_sha')
            or sha(CALIBRATION_CODE)!=aux.get('calibration48_code')):
        raise ValueError('changed V2250 reset calibration')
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
            raise ValueError('missing V2250 guard mix audit')
        if manager.config['guard_reset_exploration']!=policy.guard_reset_exploration:
            raise ValueError('different V2250 guard mix configuration')
        manager.guard_mix_prior=prior
    return prior


def apply_calibration(model,manifest,backend=None):
    """Bind an installed and pinned V2250 policy after a trusted native load."""
    path=FOLDER/'checkpoint/manifest.json'
    if (not _registered() or getattr(model,'boundary_policy_version',None)!=2250
            or sha(path)!=EXPECTED or read(path)['manifest']!=manifest):
        raise ValueError('unregistered or mismatched V2250 reset calibration')
    manager=None
    if backend is not None:
        manager=getattr(backend,'full_tactic_manager',None)
        if manager is None:
            raise ValueError('missing V2250 tactics manager')
    return _bind_prior(model.policy,read_calibration(FOLDER,manifest),manager)


def sync_replay(model,metadata,backend):
    """Call immediately after make_backend and before reading the first observation."""
    return apply_calibration(model,metadata['manifest'],backend)


def trial_ids():
    return [f'{rid}:D_pvp:{i}' for _, rid in BLOCKS.values() for i in range(1, 4)]


def valid_split(episodes):
    """Check the four new run IDs, policy assignments and local 1..3 indices."""
    current = [ep for ep in episodes if ep['group'] in BLOCKS]
    expected = {(tag, i): (version, f'{rid}:D_pvp:{i}')
                for tag, (version, rid) in BLOCKS.items() for i in range(1, 4)}
    return (len(current) == len(expected)
            and all('host' in ep for ep in current)
            and {(ep['group'], ep['local']): (ep['version'], ep['episode'])
                 for ep in current} == expected)


def _row_key(ep):
    return (ep['version'], ep['group'], ep['local'], ep['episode'],
            tuple((side, ep[side]['sha'], ep[side]['n']) for side in ROLES if side in ep))


def valid_roster(episodes, sources):
    """Compare the retained 144 host games and prior screened human rows by content."""
    archive = prev.T/'batch.json'
    if sha(archive) != ARCHIVE_SHA:
        return False
    prior = read(archive)
    historical = [ep for ep in episodes if ep['group'] not in BLOCKS]
    return (set(sources) == set(prior['sources']) | set(BLOCKS)
            and all(sources[tag]['profile'] == origin['profile']
                    for tag, origin in prior['sources'].items())
            and all(sources[tag]['profile'] == (PARENT if v == 2249 else DATA_2241)
                    for tag, (v, _) in BLOCKS.items())
            and len(episodes) == len({e['episode'] for e in episodes})
            and len(episodes) == len({(e['group'], e['local']) for e in episodes})
            and sum('host' in ep for ep in episodes) == GAMES
            and valid_split(episodes)
            and sorted(map(_row_key, historical)) == sorted(map(_row_key, prior['episodes']))
            and all(e[k]['side'] == k and e[k]['n'] > 0 and e[k]['partial'] == 0
                    for e in episodes for k in ROLES if k in e)
            and all(e['human']['n'] == e['human']['legacy_verified_rows'] <= e['human']['physical_candidates']
                    for e in episodes if 'human' in e))


def valid_results(episodes, sources):
    """Reconcile each new combat ledger with its local score and signed trial result."""
    # The protocol uses each machine's own sequence numbers. Compare amounts only.
    for tag, (version, run_id) in BLOCKS.items():
        folder = H/'human'/tag
        entry = sources[tag]
        if (entry['result'] != sha(folder/'result.json')
                or entry['release'] != sha(folder/'release.json')):
            return False
        result = read(folder/'result.json')
        release = read(folder/'release.json')
        score = result['human_trial_from_model_side']
        rows = sorted((e for e in episodes if e['group'] == tag), key=lambda e: e['local'])
        if not (result['updates'] == 0 and result['run_id'] == run_id
                and result['source']['weights_version'] == version
                and result['source']['checkpoint_sha256'] == entry['profile']
                and release['returncode'] == 0 and release['peer_verified']
                and not release['abort'] and not release['errors']
                and score['n'] == len(rows) == 3
                and result['outcomes'] == [e['result'] for e in rows]
                and score['damage_dealt'] == sum(e['dealt'] for e in rows)
                and score['damage_taken'] == sum(e['taken'] for e in rows)):
            return False
        for row in rows:
            for side in ROLES:
                if side not in row:
                    continue
                detail = row[side]
                dealt, taken = row['dealt'], row['taken']
                if side == 'human':
                    dealt, taken = taken, dealt
                if (detail['net_hp'] != dealt - taken
                        or sum(d for _, who, d, _ in detail['damage'] if who == 'own') != taken
                        or sum(d for _, who, d, _ in detail['damage'] if who == 'opponent') != dealt):
                    return False
    return True


def check_selection(fit):
    selection, comparison = T/'selection.json', T/'cross.json'
    if sha(selection) != fit['selection_sha'] or sha(comparison) != fit['cross_sha']:
        return False
    sel, cross = read(selection), read(comparison)
    return (sel['cross_sha'] == fit['cross_sha']
            and sel['mode'] == fit['setting']
            and sel['steps'] == fit['steps'] > 0
            and sel['rate'] == fit['rate'] > 0 and isfinite(fit['rate'])
            and sel['dataset'] == cross['dataset'] == fit['dataset'] == sha(T/'batch.json')
            and cross['code'] == fit['driver'] == sha(T/'train50.py')
            and fit['fit'] == sha(T/'fit50.py'))


def valid_parameters(fit):
    changed = fit['parameters']
    if not (changed and len(set(changed)) == len(changed) and set(changed) <= ELIGIBLE):
        return False
    if set(changed) & SPACING_PARAMETERS:
        return fit.get('spacing_fit') is True and fit.get('spacing_code') == sha(T/'spacing50.py')
    return True


def _verify_fit(payload, aux):
    fit, stats = payload['fit'], aux['training_stats']
    episodes, sources = payload['episodes'], payload['paired_inputs']
    if not (valid_parameters(fit) and fit['parameters'] == aux['weights_changed'] and check_selection(fit)):
        return False
    batch = read(T/'batch.json')
    drift = payload['distribution_check']
    pool = T/'newdata/pool.json'
    return (episodes == batch['episodes'] and sources == batch['sources']
            and batch['base_version'] == 2249 and batch['archive'] == ARCHIVE_SHA
            and not any(batch[k] for k in ('old_ppo_replays', 'training', 'projection', 'manual_examples'))
            and batch['pool'] == sha(pool)
            and all(sources[tag]['batch_sha'] == batch['pool'] for tag in BLOCKS)
            and [e for e in episodes if e['group'] in BLOCKS] == read(pool)['episodes']
            and valid_roster(episodes, sources) and valid_results(episodes, sources)
            and drift['script'] == sha(T/'check50.py')
            and stats['paired'] and stats['games'] == fit['full_game_count'] == GAMES
            and stats['steps'] == fit['steps']
            and all(0 < fit['effective_train_counts'][k] <= fit['samples'][k] for k in ROLES)
            and fit['samples'] == stats['samples'] ==
                {k: sum(e[k]['n'] for e in episodes if k in e) for k in ROLES}
            and fit['calibration48_sha'] == aux['calibration48_sha']
            and fit['calibration48_code'] == aux['calibration48_code']
            and stats['offline_state_sha'] == payload['offline_state_sha'] == fit['state']
            and Path(payload['offline_state']) == T/'trial01/state.pt')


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
    jm,jw=branch.checked()
    jump=sha(folder/'jump.json')
    old=T.parent/'human_feedback2231'
    try:
        read_calibration(folder,m)
    except (ValueError,TypeError,KeyError,OSError):
        return False
    return (prev.EXPECTED==PARENT and prev.COMPONENT_SHA==INHERITED
        and prev.verify_package(prev.FOLDER,PARENT,INHERITED)
        and payload['fit']['parent']==payload['source_version']==2249
        and payload['fit']['source']==PARENT
        and payload['fit']['policy']==2250
        and payload['fit']['physical_only'] and payload['fit']['jump_branch_frozen']
        and payload['fit']['extra_labels']==payload['fit']['extra_rules']==payload['fit']['ppo_updates']==0
        and expected==sha(ck/'manifest.json')==rc['sha']
        and all(sha(ck/name)==sha(SEALED/'checkpoint'/name) for name in NATIVE_FILES)
        and all(doc['files'][name]==sha(ck/name) for name in NATIVE_FILES[:-1])
        and Path(rc['path'])==SEALED/'checkpoint' and Path(aux['data'])==SEALED/'data.json'
        and aux['data_sha256']==sha(folder/'data.json')==sha(SEALED/'data.json')
        and m['policy_version']==payload['policy_version']==rc['version']==2250
        and m['policy_id']=='human_restart_v2250' and rc['scope']=='human_only'
        and rc['requires_frozen_validation'] and not rc['automatic_promotion']
        and all(rc[k] for k in ('weights_checked','rng_checked','native_checkpoint','optimizer_checked'))
        and aux['adapter']==rc['adapter']==payload['rule_signature']
        and not aux['automatic_promotion'] and aux['new_ppo_updates']==aux['old_ppo_replays']==0
        and payload['source_version']==aux['source_weights_version']==parent['weights_version']==2249
        and parent['branch']=='V2249' and not parent['learning']
        and PARENT==sha(H/'v2249/checkpoint/manifest.json')==rc['parent']==aux['parent_sha']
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
        and _verify_fit(payload, aux))


def verify_package(folder, expected, components_sha):
    if components_sha!=sha(folder/'components.json') or not verify_core(folder,expected):
        return False
    receipt=read(folder/'ready.json')
    c=read(folder/'components.json')
    return (c['version']==2250 and c['checkpoint_sha256']==expected
            and c['source_files']==runtime_files() and c['sealed_receipt_sha']==sha(SEALED/'ready.json')
            and c['guard_sha']==sha(folder/'guard.json')==sha(prev.FOLDER/'guard.json')==prev.read(prev.FOLDER/'ready.json')['guard_sha']
            and c['turn_sha']==sha(folder/'turn.json')==sha(prev.FOLDER/'turn.json')==prev.read(prev.FOLDER/'ready.json')['turn_sha']
            and c['jump_sha']==sha(folder/'jump.json')
            and c['calibration48_sha']==sha(folder/'checkpoint'/CALIBRATION)
            and c['calibration48_code']==sha(CALIBRATION_CODE)
            and c['replay_loader_sha']==sha(T/'source50.py')
            and receipt==dict(read(SEALED/'ready.json'),path=str(FOLDER/'checkpoint'),
                              guard_sha=c['guard_sha'],turn_sha=c['turn_sha'],components_sha=components_sha))


def validate_data(digest,manifest,receipt):
    if not _registered() or not EXPECTED==digest==receipt.get('sha'):
        return False
    return (receipt==read(FOLDER/'ready.json')
            and manifest==read(FOLDER/'checkpoint/manifest.json')['manifest']
            and verify_package(FOLDER,EXPECTED,COMPONENT_SHA))


def verified_model(model,manifest):
    if not _registered():
        return False
    from pvpbot2.neutral_light_readout import verified_model as check_heads
    path=H/'v2249/checkpoint/manifest.json'
    if sha(path)!=PARENT:
        return False
    original=read(path)['manifest']
    aux=manifest.get('auxiliary_trial') or {}
    fixed=('policy_class','neutral_light_readout','running_heavy_readout','full_tactics_configuration',
           'fixed_normalization','frame_data','policy_training_scope','arguments')
    valid=(model.boundary_policy_version==manifest.get('policy_version')==2250
            and aux.get('source_weights_version')==2249
            and aux.get('parent_sha')==manifest.get('human_restart_parent_sha256')==PARENT
            and aux.get('new_ppo_updates')==aux.get('old_ppo_replays')==0
            and not aux.get('automatic_promotion',True)
            and all(manifest.get(k)==original[k] for k in fixed)
            and check_heads(model,read(H/'v2229/checkpoint/manifest.json')['manifest']))

    if valid:
        apply_calibration(model,manifest)
    return valid


def checked():
    if not _registered() or not verify_package(FOLDER,EXPECTED,COMPONENT_SHA):
        raise ValueError('invalid V2250 frozen trial or execution components')
    return read(FOLDER/'ready.json'),read(FOLDER/'jump.json')


def trial_receipt():
    from runs.analysis.human_restart import binding
    _,digest,_=binding.actor(2250)
    return _receipt_for_digest(digest)


def _receipt_for_digest(digest):
    if not _registered() or digest!=EXPECTED:
        raise ValueError('changed V2250 checkpoint')
    return dict(tags=[],mode='human_only',machine_training=False,machine_evaluation=False,
                summary='V2249 parent. 144 prior host games plus 6 V2249 and 6 V2241 games with screened human observations. Frozen trial pending.',
                manifest_sha256=digest,components_sha=COMPONENT_SHA,automatic_promotion=False)


def identity(base):
    return _identity_from_checked(base,checked()[0])


def _identity_from_checked(base,receipt):
    # Called with an actor-checked receipt in the same operation. Never cached.
    if not _registered() or receipt['sha']!=EXPECTED or receipt['components_sha']!=COMPONENT_SHA:
        raise ValueError('unverified V2250 receipt')
    if (base['weights_version']!=2250 or base['peer']!='human' or base['learning']
            or base['checkpoint_sha256']!=EXPECTED):
        raise ValueError('invalid V2250 base')
    signature=sha256((EXPECTED+COMPONENT_SHA+INHERITED+sha(__file__)+base['signature']).encode('ascii')).hexdigest()
    return dict(base,variant='v2250_paired',branch='V2250',signature=signature,jump_only=False,
                inherited_adapter=INHERITED,jump_weights_sha256=receipt['jump_sha'],
                guard_sha256=receipt['guard_sha'],turn_sha256=receipt['turn_sha'],
                components_sha256=COMPONENT_SHA,
                calibration48_sha=sha(FOLDER/'checkpoint'/CALIBRATION),
                calibration48_code=sha(CALIBRATION_CODE))


def load_options(folder,run_id):
    from pvpbot2.guard_direction_policy import GuardDirectionPolicy
    from pvpbot2.roll_turn_option import RollTurnOption
    def seed(label):
        return int.from_bytes(sha256(f'V2250/{label}/{run_id}'.encode()).digest()[:4],'big')
    return (GuardDirectionPolicy.load(folder/'guard.json',seed=seed('guard')),
            RollTurnOption.load(folder/'turn.json',seed=seed('turn')))


def attach(backend,spec,*,model,metadata):
    from runs.analysis.human_restart.binding import identity as original
    if spec!=original(2250,True):
        raise ValueError('invalid V2250 descriptor')
    _attach_after_identity(backend,spec,model=model,metadata=metadata)


def _attach_after_identity(backend,spec,*,model,metadata):
    from runs.analysis.human_feedback2231.jump_policy import Adapter
    if (getattr(backend,'jump_only_attached',False)
            or getattr(backend,'jump_policy_v2231b',None) is not None
            or getattr(backend,'roll_turn_option',None) is not None):
        raise ValueError('invalid V2250 attachment')
    if (not _registered() or spec['checkpoint_sha256']!=EXPECTED or spec['components_sha256']!=COMPONENT_SHA
            or sha(FOLDER/'components.json')!=COMPONENT_SHA):
        raise ValueError('invalid V2250 package at attachment')
    for name,key in [('guard','guard_sha256'),('turn','turn_sha256'),('jump','jump_weights_sha256')]:
        if sha(FOLDER/(name+'.json'))!=spec[key]:
            raise ValueError('changed V2250 option: '+name)
    if (sha(FOLDER/'checkpoint'/CALIBRATION)!=spec['calibration48_sha']
            or sha(CALIBRATION_CODE)!=spec['calibration48_code']):
        raise ValueError('wrong V2250 calibration profile')
    sync_replay(model,metadata,backend)
    jump=read(FOLDER/'jump.json')
    guard,turn=load_options(FOLDER,backend.run_id)
    arm_guard(backend,guard)
    backend.jump_policy_v2231b=Adapter(backend,jump)
    backend.roll_turn_option=turn
