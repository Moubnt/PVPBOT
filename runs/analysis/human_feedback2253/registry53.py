"""Frozen human-only V2253. Resolve the complete lineage before every trial."""
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from runs.analysis.human_feedback2251 import registry51 as prev
from runs.analysis.human_feedback2252 import registry52 as history
from runs.analysis.human_feedback2251.registry51 import (
    DATA_2237, DATA_2238, DATA_2239, DATA_2240, DATA_2241, DATA_2242,
    DATA_2243, DATA_2244, DATA_2245, DATA_2246, DATA_2247,
    CALIBRATION, NATIVE_FILES, RUNTIME,
    read, sha, runtime_files, arm_guard,
)

T = Path(__file__).resolve().parent
ROOT = T.parents[2]
H = T.parent/'human_restart'
FOLDER = H/'v2253'
SEALED = T/'trial01/sealed'
DATA_2248 = prev.DATA_2248
DATA_2249 = prev.DATA_2249
DATA_2250 = prev.PARENT
CALIBRATION_CODE = prev.CALIBRATION_CODE
DATA_2251 = prev.EXPECTED
DATA_2252 = '5b74d7c81c6223810d2578732ce630e2289602160aef3008dc22d3a246397ea4'
DATA_COMPONENTS = 'dfa4cbcfa391dbd89c0cf03ac676ea3dde70392168ef02a0de3657ebe098bb9a'
PARENT = '332e72c4e308757c415a0d587ba8827234ccfffc3390f310a3821904a5dd9f43'
INHERITED = '33a03753d88b21e0de6a562537c6ec5588387ff9dfefdc7c36a32fb40609678d'
EXPECTED = '56d4507e0714e1d3956f629610c096171ab1828a159b8f78e49557a096899a91'
COMPONENT_SHA = '17d5df93cfcd20040879d72ba79f0558c0580a6b30f98c5bb664cf057c649a76'

# V2251 supplies all initial weights and the reset distribution. The latest
# six games come from a distinct V2252 behavior policy, never a training parent.
BLOCKS = {'next_v2252_01': (2252, 'live_20261231T131253_582939Z')}
ARCHIVE_SHA = '671ad69996850e7912f8f4d6e286c6990a98fee2cb09b16a70c877b63e9cd44d'
HEALTH_SHA = '12bff695b855e86e2152602391cfe5bc45e236a59d3021a438c561f75bc9b3b5'
RESULT_SHA = '4ebd9a669bc779e10544b0ceebaa50038b49b5ec3c951ffcd4e85801863d0251'
RELEASE_SHA = 'c48dddfe1fd5614d96423b1afa0f256f72d315c2a722371296847c39013acc8a'
GAMES = 186
ROLES = ('host', 'human')
CORE_PARAMETERS = frozenset(
    f'{head}.{layer}.{key}'
    for head in ('mlp_extractor.animation_policy', 'sprint_only_residual.net', 'tactic_only_residual.net')
    for layer in (0, 2)
    for key in ('weight', 'bias')
)
ELIGIBLE = CORE_PARAMETERS


def batch_folder(group):
    """Resolve each partition without moving or duplicating historical sample files."""
    if group in BLOCKS:
        return T/'newdata/batches'
    return history.batch_folder(group)

def _registered():
    return EXPECTED != 'UNSEALED' and COMPONENT_SHA != 'UNSEALED'


def read_calibration(folder,manifest):
    """Check both the serialized prior and the implementation against the sealed manifest."""
    aux=manifest.get('auxiliary_trial',{})
    if manifest.get('policy_version')!=2253 or aux.get('source_weights_version')!=2251:
        raise ValueError('reset calibration version mismatch')
    path=folder/'checkpoint'/CALIBRATION
    raw=path.read_bytes()
    if (path.resolve()!=path or sha256(raw).hexdigest()!=aux.get('calibration48_sha')
            or sha(SEALED/'checkpoint'/CALIBRATION)!=aux.get('calibration48_sha')
            or sha(T/'trial01'/CALIBRATION)!=aux.get('calibration48_sha')
            or sha(prev.FOLDER/'checkpoint'/CALIBRATION)!=aux.get('calibration48_sha')
            or sha(CALIBRATION_CODE)!=aux.get('calibration48_code')):
        raise ValueError('changed V2253 reset calibration')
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
            raise ValueError('missing V2253 guard mix audit')
        if manager.config['guard_reset_exploration']!=policy.guard_reset_exploration:
            raise ValueError('different V2253 guard mix configuration')
        manager.guard_mix_prior=prior
    return prior


def apply_calibration(model,manifest,backend=None):
    """Bind an installed and pinned V2253 policy after a trusted native load."""
    path=FOLDER/'checkpoint/manifest.json'
    if (not _registered() or getattr(model,'boundary_policy_version',None)!=2253
            or sha(path)!=EXPECTED or read(path)['manifest']!=manifest):
        raise ValueError('unregistered or mismatched V2253 reset calibration')
    manager=None
    if backend is not None:
        manager=getattr(backend,'full_tactic_manager',None)
        if manager is None:
            raise ValueError('missing V2253 tactics manager')
    return _bind_prior(model.policy,read_calibration(FOLDER,manifest),manager)


def sync_replay(model,metadata,backend):
    """Call immediately after make_backend and before reading the first observation."""
    return apply_calibration(model,metadata['manifest'],backend)


def trial_ids():
    return [f'{rid}:D_pvp:{i}' for _, rid in BLOCKS.values() for i in range(1, 7)]


def valid_split(episodes):
    """One complete six-game session with the original policy identity."""
    current = [ep for ep in episodes if ep['group'] in BLOCKS]
    expected = {(tag, i): (version, f'{rid}:D_pvp:{i}')
                for tag, (version, rid) in BLOCKS.items() for i in range(1, 7)}
    return (len(current) == len(expected)
            and all('host' in ep and ('human' in ep) != ('human_audit' in ep) for ep in current)
            and {(ep['group'], ep['local']): (ep['version'], ep['episode'])
                 for ep in current} == expected)


def valid_roster(episodes, sources):
    """Compare the retained 180 host games and prior screened human rows by content."""
    archive = history.T/'batch.json'
    if sha(archive) != ARCHIVE_SHA:
        return False
    prior = read(archive)
    historical = [ep for ep in episodes if ep['group'] not in BLOCKS]
    return (set(sources) == set(prior['sources']) | set(BLOCKS)
            and all(sources[tag] == origin
                    for tag, origin in prior['sources'].items())
            and all(sources[tag]['profile'] == DATA_2252 and v == 2252
                    for tag, (v, _) in BLOCKS.items())
            and len(episodes) == len({e['episode'] for e in episodes})
            and len(episodes) == len({(e['group'], e['local']) for e in episodes})
            and sum('host' in ep for ep in episodes) == GAMES
            and valid_split(episodes)
            and historical == prior['episodes']
            and all(e[k]['side'] == k and e[k]['n'] > 0 and e[k]['partial'] == 0
                    for e in episodes for k in ROLES if k in e)
            and all(e['human']['n'] == e['human']['legacy_verified_rows'] <= e['human']['physical_candidates']
                    for e in episodes if 'human' in e))


def valid_results(episodes, sources):
    """Reconcile each new combat ledger with its local score and signed trial result."""
    # The protocol uses each machine's own sequence numbers. Compare amounts only.
    ledger=T/'newdata/health53.json'
    if not valid_split(episodes):return False
    raw=ledger.read_bytes()
    if sha256(raw).hexdigest()!=HEALTH_SHA:return False
    records=json.loads(raw)['games']
    health={e['episode']:e for e in records}
    if len(records)!=6 or set(health)!=set(trial_ids()):return False
    for tag, (version, run_id) in BLOCKS.items():
        folder = H/'human'/tag
        entry = sources[tag]
        if not (entry['result']==sha(folder/'result.json')==RESULT_SHA
                and entry['release']==sha(folder/'release.json')==RELEASE_SHA
                and entry['profile']==DATA_2252):
            return False
        result = read(folder/'result.json')
        release = read(folder/'release.json')
        score = result['human_trial_from_model_side']
        rows = sorted((e for e in episodes if e['group'] == tag), key=lambda e: e['local'])
        if not (result['updates'] == 0 and result['run_id'] == run_id
                and result['source']['weights_version'] == version
                and result['source']['checkpoint_sha256'] == entry['profile']
                and result['source']['components_sha256'] == DATA_COMPONENTS
                and result['source']['learning'] is False and result['partner']=='human'
                and release['host'] is True
                and release['returncode'] == 0 and release['peer_verified']
                and not release['abort'] and not release['errors']
                and score['n'] == len(rows) == 6
                and result['outcomes'] == [e['result'] for e in rows]
                and score['damage_dealt'] == sum(e['dealt'] for e in rows)
                and score['damage_taken'] == sum(e['taken'] for e in rows)):
            return False
        for row in rows:
            item=health.get(row['episode'])
            if not item or item['game']!=row['local'] or item['outcome']!=row['result']:return False
            if item['human']['damage']!=row['dealt'] or item['host']['damage']!=row['taken']:return False
            if item['host_observed_peer']['damage']!=row['dealt'] or item['human_observed_host']['damage']!=row['taken']:return False
            for side in ROLES:
                # A human ledger with no verified decisions is audit-only.
                if side == 'human' and side not in row:
                    if 'human_audit' not in row:
                        return False
                    detail = row['human_audit']
                else:
                    detail = row[side]
                dealt, taken = row['dealt'], row['taken']
                if side == 'human':
                    dealt, taken = taken, dealt
                if (detail['net_hp'] != dealt - taken
                        or sum(d for _, who, d, _ in detail['damage'] if who == 'own') != taken
                        or sum(d for _, who, d, _ in detail['damage'] if who == 'opponent') != dealt):
                    return False
    return True


def screening_matches(episodes):
    """A missing verified action removes only that player's action data."""
    whitelist = read(T/'newdata/mirror/whitelist.json')
    for row in episodes:
        if row['group'] not in BLOCKS:
            continue
        chosen = whitelist[row['group']][str(row['local'])]
        if len(set(chosen)) != len(chosen):
            return False
        if chosen:
            if 'human_audit' in row or row.get('human', {}).get('n') != len(chosen):
                return False
        else:
            audit = row.get('human_audit', {})
            if ('human' in row or audit.get('accepted') != 0
                    or audit.get('excluded_reason') != 'zero_matching_actions'):
                return False
    return True


def check_selection(fit):
    selection, comparison = T/'selection.json', T/'cross.json'
    if sha(selection) != fit['selection_sha'] or sha(comparison) != fit['cross_sha']:
        return False
    sel, cross = read(selection), read(comparison)
    return (sel['cross_sha'] == fit['cross_sha'] and sel.get('spacing_fit') is False
            and sel['mode'] == cross['mode'] == fit['setting']
            and cross['spacing'] is None and sel['spacing'] is None
            and sel['archive'] == ARCHIVE_SHA and sel['latest'] == fit['latest']
            and sel['steps'] == cross['steps'] == fit['steps'] > 0
            and sel['rate'] == cross['rate'] == fit['rate'] > 0 and isfinite(fit['rate'])
            and sel['dataset'] == cross['dataset'] == fit['dataset'] == sha(T/'batch.json')
            and cross['code'] == sel['driver'] == fit['driver'] == sha(T/'train53.py')
            and cross['choose'] == sha(T/'choose53.py')
            and fit['fit'] == sha(T/'fit53.py'))


def valid_parameters(fit):
    """Only the shared policy update is allowed in this trial."""
    changed = fit['parameters']
    return (fit.get('spacing_fit') is False and fit.get('spacing_games', 0) == 0
            and bool(changed) and len(set(changed)) == len(changed)
            and set(changed) <= CORE_PARAMETERS)


def _verify_fit(payload, aux):
    fit, stats = payload['fit'], aux['training_stats']
    episodes, sources = payload['episodes'], payload['paired_inputs']
    if not (valid_parameters(fit) and fit['parameters'] == aux['weights_changed'] and check_selection(fit)):
        return False
    batch = read(T/'batch.json')
    drift = payload['distribution_check']
    pool = T/'newdata/pool.json'
    return (episodes == batch['episodes'] and sources == batch['sources']
            and screening_matches(episodes)
            and batch['base_version'] == 2251 and batch['archive'] == ARCHIVE_SHA
            and not any(batch[k] for k in ('old_ppo_replays', 'training', 'projection', 'manual_examples'))
            and batch['pool'] == sha(pool)
            and all(sources[tag]['batch_sha'] == batch['pool'] for tag in BLOCKS)
            and [e for e in episodes if e['group'] in BLOCKS] == read(pool)['episodes']
            and valid_roster(episodes, sources) and valid_results(episodes, sources)
            and drift['script'] == sha(T/'check53.py')
            and stats['paired'] and stats['games'] == fit['full_game_count'] == GAMES
            and stats['steps'] == fit['steps']
            and all(0 < fit['effective_train_counts'][k] <= fit['samples'][k] for k in ROLES)
            and fit['samples'] == stats['samples'] ==
                {k: sum(e[k]['n'] for e in episodes if k in e) for k in ROLES}
            and fit['calibration48_sha'] == aux['calibration48_sha']
            and fit['calibration48_code'] == aux['calibration48_code']
            and fit['calibration48']==read(prev.FOLDER/'checkpoint'/CALIBRATION)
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
        # Verifying the V2252 data source already verifies its V2251 parent.
        and history.EXPECTED==DATA_2252 and history.COMPONENT_SHA==DATA_COMPONENTS
        and history.PARENT==PARENT and history.INHERITED==INHERITED
        and history.verify_package(history.FOLDER,DATA_2252,DATA_COMPONENTS)
        and payload['fit']['parent']==payload['source_version']==2251
        and payload['fit']['source']==PARENT
        and payload['fit']['policy']==2253
        and payload['fit']['physical_only'] and payload['fit']['jump_branch_frozen']
        and payload['fit']['extra_labels']==payload['fit']['extra_rules']==payload['fit']['ppo_updates']==0
        and expected==sha(ck/'manifest.json')==rc['sha']
        and all(sha(ck/name)==sha(SEALED/'checkpoint'/name) for name in NATIVE_FILES)
        and all(doc['files'][name]==sha(ck/name) for name in NATIVE_FILES[:-1])
        and Path(rc['path'])==SEALED/'checkpoint' and Path(aux['data'])==SEALED/'data.json'
        and aux['data_sha256']==sha(folder/'data.json')==sha(SEALED/'data.json')
        and m['policy_version']==payload['policy_version']==rc['version']==2253
        and m['policy_id']=='human_restart_v2253' and rc['scope']=='human_only'
        and rc['requires_frozen_validation'] and not rc['automatic_promotion']
        and all(rc[k] for k in ('weights_checked','rng_checked','native_checkpoint','optimizer_checked'))
        and aux['adapter']==rc['adapter']==payload['rule_signature']
        and not aux['automatic_promotion'] and aux['new_ppo_updates']==aux['old_ppo_replays']==0
        and payload['source_version']==aux['source_weights_version']==parent['weights_version']==2251
        and parent['branch']=='V2251' and not parent['learning']
        and PARENT==sha(H/'v2251/checkpoint/manifest.json')==rc['parent']==aux['parent_sha']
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


def refresh_receipt():
    path=T/'refresh.json'
    raw=path.read_bytes()
    info=json.loads(raw)
    files=info.get('files')
    if (info.get('base')!=PARENT or info.get('batch')!=sha(T/'batch.json') or info.get('schema')!=1
            or info.get('groups')!=list(BLOCKS) or set(info.get('inputs',{}))!={'guard','turn','jump','reset','mirror'}
            or not isinstance(files,dict) or 'directions/guard.json' not in files):
        raise ValueError('stale auxiliary assessment')
    for name,digest in files.items():
        file=T/name
        if (not name or Path(name).is_absolute() or not file.resolve().is_relative_to(T)
                or file.resolve()!=file or sha(file)!=digest):
            raise ValueError('stale auxiliary file: '+name)
    return sha256(raw).hexdigest()


def alignment_receipt():
    """Tie the six newest direction traces to the actual V2252 behavior recording."""
    folder=T/'directions'
    payload=(folder/'alignment53.json').read_bytes()
    alignment=json.loads(payload)
    if any(alignment['scripts'].get(k)!=sha(folder/k) for k in ('motion53.py','align53.py')):
        raise ValueError('changed guard alignment code')
    pool=read(T/'newdata/pool.json')
    for tag,(version,run_id) in BLOCKS.items():
        run=f'human_restart_v{version}_{tag}'
        cache_file=folder/'cache'/(run+'.json')
        raw=cache_file.read_bytes()
        cache=json.loads(raw)
        meta=cache['meta']
        source=pool['sources'][tag]
        files=source['files']
        if not (source['profile']==DATA_2252 and source['run']==run
                and cache['code']==alignment['scripts']['motion53.py']
                and sha256(raw).hexdigest()==alignment['cache'][cache_file.name]
                and [x for x in alignment['inputs'] if x['path']==run]==[meta]
                and meta['run_id']==run_id and meta['path']==run and meta['version']==version
                and meta['rounds']==6 and meta['episodes']==files['episodes.jsonl']
                and meta['raw']=={k:files['human_partner/'+k] for k in ('samples.jsonl','human_inputs.jsonl')}
                and [row['game'] for row in cache['games']]==trial_ids()):
            raise ValueError('wrong V2252 guard evidence')
    return sha256(payload).hexdigest()


def verify_package(folder, expected, components_sha):
    if components_sha!=sha(folder/'components.json') or not verify_core(folder,expected):
        return False
    receipt=read(folder/'ready.json')
    c=read(folder/'components.json')
    return (c['version']==2253 and c['checkpoint_sha256']==expected
            and c['source_files']==runtime_files() and c['sealed_receipt_sha']==sha(SEALED/'ready.json')
            and c['guard_sha']==sha(folder/'guard.json')==sha(T/'directions/guard.json')
            and c['turn_sha']==sha(folder/'turn.json')==sha(prev.FOLDER/'turn.json')
            and c['jump_sha']==sha(folder/'jump.json')==sha(prev.FOLDER/'jump.json')
            and c['refresh']==refresh_receipt()
            and c['alignment_sha']==sha(T/'directions/alignment53.json')
            and c['calibration48_sha']==sha(folder/'checkpoint'/CALIBRATION)
            and c['calibration48_code']==sha(CALIBRATION_CODE)
            and c['replay_loader_sha']==sha(T/'source53.py')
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
    path=H/'v2251/checkpoint/manifest.json'
    if sha(path)!=PARENT:
        return False
    original=read(path)['manifest']
    aux=manifest.get('auxiliary_trial') or {}
    fixed=('policy_class','neutral_light_readout','running_heavy_readout','full_tactics_configuration',
           'fixed_normalization','frame_data','policy_training_scope','arguments')
    valid=(model.boundary_policy_version==manifest.get('policy_version')==2253
            and aux.get('source_weights_version')==2251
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
        raise ValueError('invalid V2253 frozen trial or execution components')
    return read(FOLDER/'ready.json'),read(FOLDER/'jump.json')


def trial_receipt():
    from runs.analysis.human_restart import binding
    _,digest,_=binding.actor(2253)
    return _receipt_for_digest(digest)


def _receipt_for_digest(digest):
    if not _registered() or digest!=EXPECTED:
        raise ValueError('changed V2253 checkpoint')
    return dict(tags=[],mode='human_only',machine_training=False,machine_evaluation=False,
                summary='V2251 parent. 180 prior host games plus six V2252 games with screened human observations. Frozen trial pending.',
                manifest_sha256=digest,components_sha=COMPONENT_SHA,automatic_promotion=False)


def identity(base):
    return _identity_from_checked(base,checked()[0])


def _identity_from_checked(base,receipt):
    # Called with an actor-checked receipt in the same operation. Never cached.
    if not _registered() or receipt['sha']!=EXPECTED or receipt['components_sha']!=COMPONENT_SHA:
        raise ValueError('unverified V2253 receipt')
    if (base['weights_version']!=2253 or base['peer']!='human' or base['learning']
            or base['checkpoint_sha256']!=EXPECTED):
        raise ValueError('invalid V2253 base')
    signature=sha256((EXPECTED+COMPONENT_SHA+INHERITED+sha(__file__)+base['signature']).encode('ascii')).hexdigest()
    return dict(base,variant='v2253_paired',branch='V2253',signature=signature,jump_only=False,
                inherited_adapter=INHERITED,jump_weights_sha256=receipt['jump_sha'],
                guard_sha256=receipt['guard_sha'],turn_sha256=receipt['turn_sha'],
                components_sha256=COMPONENT_SHA,
                calibration48_sha=sha(FOLDER/'checkpoint'/CALIBRATION),
                calibration48_code=sha(CALIBRATION_CODE))


def load_options(folder,run_id):
    from pvpbot2.guard_direction_policy import GuardDirectionPolicy
    from pvpbot2.roll_turn_option import RollTurnOption
    def seed(label):
        return int.from_bytes(sha256(f'V2253/{label}/{run_id}'.encode()).digest()[:4],'big')
    return (GuardDirectionPolicy.load(folder/'guard.json',seed=seed('guard')),
            RollTurnOption.load(folder/'turn.json',seed=seed('turn')))


def attach(backend,spec,*,model,metadata):
    from runs.analysis.human_restart.binding import identity as original
    if spec!=original(2253,True):
        raise ValueError('invalid V2253 descriptor')
    _attach_after_identity(backend,spec,model=model,metadata=metadata)


def _attach_after_identity(backend,spec,*,model,metadata):
    from runs.analysis.human_feedback2231.jump_policy import Adapter
    if (getattr(backend,'jump_only_attached',False)
            or getattr(backend,'jump_policy_v2231b',None) is not None
            or getattr(backend,'roll_turn_option',None) is not None):
        raise ValueError('invalid V2253 attachment')
    if (not _registered() or spec['checkpoint_sha256']!=EXPECTED or spec['components_sha256']!=COMPONENT_SHA
            or sha(FOLDER/'components.json')!=COMPONENT_SHA):
        raise ValueError('invalid V2253 package at attachment')
    for name,key in [('guard','guard_sha256'),('turn','turn_sha256'),('jump','jump_weights_sha256')]:
        if sha(FOLDER/(name+'.json'))!=spec[key]:
            raise ValueError('changed V2253 option: '+name)
    if (sha(FOLDER/'checkpoint'/CALIBRATION)!=spec['calibration48_sha']
            or sha(CALIBRATION_CODE)!=spec['calibration48_code']):
        raise ValueError('wrong V2253 calibration profile')
    sync_replay(model,metadata,backend)
    jump=read(FOLDER/'jump.json')
    guard,turn=load_options(FOLDER,backend.run_id)
    arm_guard(backend,guard)
    backend.jump_policy_v2231b=Adapter(backend,jump)
    backend.roll_turn_option=turn
