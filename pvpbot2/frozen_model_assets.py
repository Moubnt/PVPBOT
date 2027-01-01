"""Explicit frozen-opponent bundle preflight/sync. No I/O/network on import.

Only existing paired RPC is used on an explicit sync call. Local communication
credentials and game profiles are never sent or overwritten by this module.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .reactive_assets import (_checked_path, _inspect, _local_assets as _frame_assets,
                             _relative, _remote_manifest, _sha)

CODE_PATHS = (
    'pvpbot2/paired_rollout.py',
    'pvpbot2/frozen_actor_numpy.py', 'pvpbot2/frozen_model_opponent.py',
    'pvpbot2/frozen_worker_model.py', 'pvpbot2/observation_runtime.py',
    'pvpbot2/live_candidates.py', 'pvpbot2/roll_primitive.py',
    'pvpbot2/trajectory.py', 'pvpbot2/frame_wait_cost.py', 'pvpbot2/game_semantics.py',
    'pvpbot2/guard_break_cost.py', 'pvpbot2/tactic_confirmation.py',
)
WORKER_PATHS = (
    'scripts/game_worker.py', 'scripts/hp_micro_worker.py', 'scripts/record_video.py', 'pvpbot2/__init__.py',
    'pvpbot2/input_runtime.py', 'pvpbot2/window_focus.py', 'pvpbot2/lock_recovery.py',
    'pvpbot2/status_mailbox.py',
    'pvpbot2/stop_light_execution.py', 'pvpbot2/guard_reset_execution.py', 'pvpbot2/tactic_actions.py',
    'pvpbot2/melee_hurt_scope.py', 'pvpbot2/guard_break_cost.py',
    'pvpbot2/live_io.py', 'pvpbot2/hp_micro.py', 'pvpbot2/async_line_writer.py', 'pvpbot2/stage_timing.py',
    'pvpbot2/gc_boundary.py', 'pvpbot2/atomic_files.py', 'pvpbot2/async_command_reader.py', 'pvpbot2/maintenance_input.py',
    'pvpbot2/maintenance_resources.py','pvpbot2/opening_flame_spear.py', 'pvpbot2/relock_range_recovery.py', 'pvpbot/input/action_executor.py',
    'pvpbot/control/hard_rules.py', 'pvpbot/control/control_lease.py',
    'pvpbot/memory/elden_ring.py', 'pvpbot/capture/screen.py', 'configs/actions/base_actions.toml',
)
BUNDLE_KEYS = frozenset(('manifest_path', 'manifest_sha256', 'equipment_path',
                         'equipment_sha256', 'configuration_id', 'deterministic'))


class FrozenModelAssetError(RuntimeError):
    def __init__(self, message, evidence=None):
        super().__init__(message)
        self.evidence = evidence


def _public_path(value):
    relative = _relative(value)
    if not relative.startswith(('runs/', 'models/', 'configs/frozen_opponents/')):
        raise ValueError('bundle/evidence must be in explicit public artifact trees')
    return relative


def _full_evidence_path(value):
    relative = _relative(value)
    if relative.startswith(('data/frame_data/', 'tests/fixtures/')) or relative == 'pvpbot/memory/elden_ring.py':
        return relative
    return _public_path(relative)


def _full_evidence(root, manifest, manifest_path):
    from .frozen_profile2228b import evidence
    config = manifest['backend_options']['full_tactics_config']
    refs = [(_full_evidence_path(p),h) for p,h in config['evidence_sha256'].items()]
    contract = config.get('backroll_light')
    if contract:
        from .backroll_light import SPRINT_VERSION, VERSION
        version = contract.get('version') if isinstance(contract,dict) else None
        fields = ('evidence','os_key_evidence') if version == SPRINT_VERSION else ('evidence',)
        if version not in (VERSION,SPRINT_VERSION) or set(contract) != {'version',*fields}:
            raise ValueError('invalid frozen back-roll Light evidence contract')
        for field in fields:
            mapping = contract[field]
            if not isinstance(mapping,dict) or not mapping:
                raise ValueError('missing frozen back-roll Light '+field)
            refs.extend((_public_path(p),_sha(h)) for p,h in mapping.items())
    return [_inspect(root,p,h) for p,h in refs] + evidence(root, root/manifest_path, manifest)


def _json_file(root, relative, expected):
    info = _inspect(root, relative, expected)
    if info['size'] > 8_000_000:
        raise ValueError('bundle JSON unexpectedly large')
    raw = _checked_path(root, relative).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError('bundle JSON changed during preflight')
    return json.loads(raw)


def _equipment(root, bundle, actor_manifest):
    from .live_candidates import (VERSION, LIGHT_EVIDENCE, LIGHT_EVIDENCE_SHA256,
                                  ROLLING_LIGHT_EVIDENCE, ROLLING_LIGHT_EVIDENCE_SHA256)
    from .roll_primitive import ACTUATOR_VERSION
    data = _json_file(root, bundle['equipment_path'], bundle['equipment_sha256'])
    if (not isinstance(data, dict) or data.get('schema') != 'frozen_model_equipment_binding_v1'
            or data.get('configuration_id') != bundle['configuration_id']
            or data.get('node_id') != 'partner' or data.get('fixed_setup_verified') is not True
            or data.get('inventory_ids_verified') is not False
            or data.get('evidence_source') != 'user_declared_and_mechanical_f27'
            or data.get('self_light_animation') != 27032000 or data.get('frame_version') != '1.17'
            or data.get('candidate_version') != VERSION
            or data.get('candidate_evidence_sha256') != LIGHT_EVIDENCE_SHA256
            or data.get('rolling_light_evidence_sha256') != ROLLING_LIGHT_EVIDENCE_SHA256
            or data.get('actuator_version') != ACTUATOR_VERSION or data.get('roll_direction_hold_s') != .1):
        raise ValueError('unsupported or overstated frozen equipment/configuration evidence')
    for name in ('self_name', 'enemy_name'):
        if not isinstance(data.get(name), str) or not data[name]:
            raise ValueError('both expected local game names must be explicit')
    if data['self_name'] == data['enemy_name']:
        raise ValueError('self/enemy game names must differ')
    _sha(data.get('game_profile_sha256'))  # Peer profile only: never compare host paths/profile here.
    frame_manifest = json.loads(_checked_path(root, 'data/frame_data/1.17/manifest.json').read_bytes())
    animation_sources = [r for r in frame_manifest.get('sources', []) if r.get('file') == 'animations.json']
    schema=actor_manifest['normalization']['schema']
    while 'prefix_schema' in schema:schema=schema['prefix_schema']
    if (len(animation_sources) != 1 or data.get('frame_animations_sha256') != animation_sources[0]['sha256']
            or data.get('frame_catalog_sha256') != frame_manifest.get('catalog', {}).get('sha256')
            or data.get('frame_catalog_sha256') != schema['frame_catalog_sha256']):
        raise ValueError('equipment/frame/actor version fingerprints differ')
    required_refs = [(LIGHT_EVIDENCE, LIGHT_EVIDENCE_SHA256),
                     (ROLLING_LIGHT_EVIDENCE, ROLLING_LIGHT_EVIDENCE_SHA256)]
    for path, sha in required_refs:
        _inspect(root, path, sha)
    refs = data.get('evidence_refs', [])
    if not isinstance(refs, list) or len(refs) > 64:
        raise ValueError('invalid bounded explicit equipment evidence list')
    for ref in refs:
        if not isinstance(ref, dict) or set(ref) != {'path', 'sha256'}:
            raise ValueError('each equipment evidence ref requires only path/sha256')
        _inspect(root, _public_path(ref['path']), _sha(ref['sha256']))
    return data


def preflight_bundle(root, bundle):
    """Pure local, before backend/device construction; return canonical six fields.

Checks bytes and stated scope only. Peer loaded DLL/profile, live identities,
equipment continuity, ownership and stop remain actual worker startup checks.
"""
    root = Path(root).resolve(strict=True)
    if not isinstance(bundle, dict) or set(bundle) != BUNDLE_KEYS:
        raise ValueError('frozen bundle requires exactly the six agreed fields')
    checked = dict(bundle)
    for key in ('manifest_path', 'equipment_path'):
        checked[key] = _public_path(checked[key])
    for key in ('manifest_sha256', 'equipment_sha256'):
        checked[key] = _sha(checked[key])
    if type(checked['deterministic']) is not bool or not isinstance(checked['configuration_id'], str) or not checked['configuration_id']:
        raise ValueError('explicit deterministic bool and configuration ID required')
    manifest = _json_file(root, checked['manifest_path'], checked['manifest_sha256'])
    if not isinstance(manifest, dict):
        raise ValueError('actor manifest must be an object')
    if Path(checked['manifest_path']).name != 'manifest.json':
        raise ValueError('actor manifest must retain its canonical filename')
    actor_directory = _checked_path(root, checked['manifest_path']).parent
    if manifest.get('schema')=='pvpbot2_frozen_full_policy_v1':
        _inspect(root,(Path(checked['manifest_path']).parent/'model.zip').as_posix(),manifest['weights_sha256'])
        dims=manifest['normalization'].get('action_dimensions')
        from .fp_resource import VERSION as FP_RESOURCE_VERSION
        resource=manifest['backend_options']['full_tactics_config'].get('fp_resource_version') == FP_RESOURCE_VERSION
        if (dims != [9,3,16 if resource else 15]
                or manifest.get('learning') is not False
                or not 1/30-1e-9 <= manifest.get('decision_period_s',0) <= 1):
            raise ValueError('invalid frozen full policy scope')
        _equipment(root,checked,manifest)
        _full_evidence(root,manifest,checked['manifest_path'])
        return checked
    _checked_path(root, (Path(checked['manifest_path']).parent/'actor.npz').as_posix())
    # Lazy, NumPy-only. No SB3/checkpoint deserialization or game verification.
    from .frozen_actor_numpy import FrozenActor
    FrozenActor.load(actor_directory, expected_manifest_sha256=checked['manifest_sha256'],
                     normalization=manifest.get('normalization'))
    _equipment(root, checked, manifest)
    return checked


def selfplay_pair_versions(root, primary, alternate):
    """Verify two preflighted bundles represent distinct natural policies on the same setup."""
    if (primary['manifest_sha256'] == alternate['manifest_sha256']
            or any(primary[k] != alternate[k] for k in ('equipment_sha256', 'configuration_id', 'deterministic'))):
        raise ValueError('mixed frozen opponents need distinct policies and the same physical conditions')
    actors = [_json_file(root, b['manifest_path'], b['manifest_sha256']) for b in (primary, alternate)]
    paired = actors[1].get('paired_sampling') == 'mirror_paired_ppo_v1'
    if paired and primary['deterministic']:
        raise ValueError('paired sampling must be stochastic')
    for i, actor in enumerate(actors):
        if (actor.get('schema') != 'pvpbot2_frozen_full_policy_v1' or 'rule_opponent' in actor
                or bool(actor.get('paired_sampling')) != (paired and i == 1)
                or actor.get('learning') is not False or actor.get('decision_period_s') != (1/30 if paired and i == 1 else .1)):
            raise ValueError('mixed mirror training requires natural frozen 100 ms policies')
    if not paired and actors[0]['weights_sha256'] == actors[1]['weights_sha256']:
        raise ValueError('both frozen opponents contain the same policy weights')
    return tuple(actor['source']['policy_version'] for actor in actors)


def worker_flags(bundle):
    """Formatting only; call preflight_bundle before using these flags."""
    return ['--frozen-model-manifest', bundle['manifest_path'],
            '--frozen-model-manifest-sha256', bundle['manifest_sha256'],
            '--frozen-model-equipment', bundle['equipment_path'],
            '--frozen-model-equipment-sha256', bundle['equipment_sha256']]


def _assets(root, bundle):
    manifest = _json_file(root, bundle['manifest_path'], bundle['manifest_sha256'])
    equipment = _equipment(root, bundle, manifest)
    from .live_candidates import LIGHT_EVIDENCE, LIGHT_EVIDENCE_SHA256, ROLLING_LIGHT_EVIDENCE, ROLLING_LIGHT_EVIDENCE_SHA256
    from .roll_primitive import DEFAULT_SOURCE_EVIDENCE
    rows = _frame_assets(root)
    rows += [_inspect(root, name) for name in (*WORKER_PATHS, *CODE_PATHS)]
    refs = [(LIGHT_EVIDENCE, LIGHT_EVIDENCE_SHA256), (ROLLING_LIGHT_EVIDENCE, ROLLING_LIGHT_EVIDENCE_SHA256),
            (DEFAULT_SOURCE_EVIDENCE, None), ('runs/p0/roll_short_003/roll_evidence.json', None),
            ('runs/p0/roll_001/summary.json', None)]
    refs += [(r['path'], r['sha256']) for r in equipment.get('evidence_refs', [])]
    rows += [_inspect(root, _public_path(path), sha) for path, sha in refs]
    full = manifest.get('schema')=='pvpbot2_frozen_full_policy_v1'
    if full:
        # Project modules only; never private configs or another project's files.
        rows += [_inspect(root,p.relative_to(root).as_posix()) for p in (root/'pvpbot2').glob('*.py')]
        rows += _full_evidence(root,manifest,bundle['manifest_path'])
    actor_path = (Path(bundle['manifest_path']).parent/('model.zip' if full else 'actor.npz')).as_posix()
    rows.append(_inspect(root, actor_path, manifest['weights_sha256']))
    # The two externally trusted descriptors are last, after all dependency bytes.
    rows.extend([_inspect(root, bundle['manifest_path'], bundle['manifest_sha256']),
                 _inspect(root, bundle['equipment_path'], bundle['equipment_sha256'])])
    deduped = {}
    for row in rows:
        if row['path'].startswith('configs/local/'):
            raise ValueError('local configurations are never frozen-asset destinations')
        key = row['path'].casefold()
        if key in deduped and deduped[key] != row:
            raise ValueError('conflicting duplicate asset path')
        deduped[key] = row
    return list(deduped.values())


def sync_frozen_model_assets(root, host, config, bundle, *, rpc_call=None, push_file=None):
    """Explicit authenticated-pair transfer. Inject fake functions for CPU tests."""
    root = Path(root).resolve(strict=True)
    checked = preflight_bundle(root, bundle)
    assets = _assets(root, checked)
    if rpc_call is None or push_file is None:
        from pvpbot.remote.client import rpc, push_file as default_push
        rpc_call = rpc if rpc_call is None else rpc_call
        push_file = default_push if push_file is None else push_file
    evidence = {'schema': 'frozen_model_asset_sync_v1', 'bundle': checked, 'files': [],
                'uploaded_files': 0, 'matched_files': 0, 'uploaded_bytes': 0, 'complete': False,
                'peer_profile_verified_by_sync': False, 'local_configuration_writes': 0}
    paths = [row['path'] for row in assets]
    try:
        before = _remote_manifest(rpc_call, host, config, paths)
        for local in assets:
            _inspect(root, local['path'], local['local_sha256'], local['size'])
            old = before.get(local['path'])
            matched = old == {'sha256': local['local_sha256'], 'size': local['size']}
            row = {**local, 'remote_before': old, 'action': 'matched' if matched else 'uploaded'}
            if matched:
                evidence['matched_files'] += 1
            else:
                ack = push_file(root, host, config, _checked_path(root, local['path']))
                if (not isinstance(ack, dict) or ack.get('path') != local['path']
                        or ack.get('size') != local['size'] or _sha(ack.get('sha256')) != local['local_sha256']):
                    raise ValueError('frozen asset upload acknowledgement mismatch: '+local['path'])
                evidence['uploaded_files'] += 1
                evidence['uploaded_bytes'] += local['size']
                row['upload_ack_sha256'] = ack['sha256'].lower()
            evidence['files'].append(row)
        # Always fresh readback, including an all-matched transfer.
        after = _remote_manifest(rpc_call, host, config, paths)
        for row in evidence['files']:
            remote = after.get(row['path'])
            row['remote_after'] = remote
            row['verified'] = remote == {'sha256': row['local_sha256'], 'size': row['size']}
            if not row['verified']:
                raise ValueError('frozen asset final remote hash mismatch: '+row['path'])
        evidence['complete'] = True
        return evidence
    except Exception as error:
        raise FrozenModelAssetError(str(error), evidence) from error
