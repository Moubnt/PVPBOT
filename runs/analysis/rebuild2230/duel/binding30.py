"""The native V2223 family remains immutable. Attach V2230 only in a named CPU evaluation."""
from hashlib import sha256
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[4]
PARENT = ROOT/'runs/verified/merge87/v2223_8e9c3e982876/checkpoint'
LEARNED = ROOT/'runs/analysis/rebuild2230/learn/checkpoint'
BUNDLE = ROOT/'runs/analysis/merge86/duel/v2223_8e9c3e982876/bundle.json'
PARENT_SHA = '8e9c3e98287690c7086673ddb994e915dce314820e43c044f12776465e8e350e'
BUNDLE_SHA = '50ad2c1dd68e84bf3a88784bb7fd3cc29308f770111d2010d44cdd9263662fed'
CONFIG_SHA = '7184672f40c5826d919dd24492338cc9cd09a12ec9bcc2df68cb7eb607bf6381'
ROLL_SHA = '9184230e13ea4ab7776bf8e0c705bdd1e37fd53dc2db80859cfc134d0c117845'


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def require(ok, msg):
    if not ok:
        raise ValueError('V2230 duel: '+msg)


def rules_for(signature):
    """Resolve an exact signature without importing a name from user-supplied data."""
    require(isinstance(signature,str) and re.fullmatch('[0-9a-f]{64}',signature),'invalid rule signature')
    from pvpbot2 import profile2230
    if profile2230.signature()==signature:
        return profile2230
    try:
        from pvpbot2 import profile2230b
    except ImportError as exc:
        raise ValueError('V2230 duel: rule revision unavailable') from exc
    if profile2230b.signature()==signature:
        return profile2230b
    from pvpbot2 import profile2230c
    require(profile2230c.signature()==signature,'unbound rule revision')
    return profile2230c


def _candidate(source_sha):
    """Resolve just one published offline receipt. Never take arbitrary CLI paths."""
    require(isinstance(source_sha,str) and re.fullmatch('[0-9a-f]{64}',source_sha)
            and source_sha!=PARENT_SHA,'candidate digest')
    root=LEARNED.parent
    versions=[root]
    candidates=root/'candidates'
    if candidates.is_dir() and candidates.resolve()==candidates:
        versions.extend(folder for folder in candidates.iterdir()
                        if re.fullmatch('[A-Za-z0-9_]{1,24}',folder.name)
                        and folder.is_dir() and folder.resolve()==folder)
    found=[]
    for directory in versions:
        marker=directory/'ready.json'
        if not marker.is_file() or marker.resolve()!=marker or marker.stat().st_size>262144:
            continue
        # A different candidate may still be finishing its independent receipt.
        try:
            ready=json.loads(marker.read_bytes())
        except (UnicodeError, json.JSONDecodeError):
            continue
        if not isinstance(ready,dict) or ready.get('sha')!=source_sha:
            continue
        target=directory/'checkpoint'
        profile=ready.get('adapter')
        require(ready.get('version')==2230 and ready.get('parent')==PARENT_SHA
                and isinstance(profile,str) and re.fullmatch('[0-9a-f]{64}',profile)
                and ready.get('scope')=='offline_candidate'
                and all(ready.get(key) is True for key in
                        ('native_checkpoint','weights_checked','optimizer_checked','rng_checked'))
                and Path(ready['path']).is_absolute() and Path(ready['path'])==target
                and target.resolve(strict=True)==target
                and (target/'manifest.json').resolve(strict=True)==target/'manifest.json',
                'invalid training receipt')
        # ready.json is a lookup aid only. The immutable digest-bound
        # manifest also has to name the very same rules as the receipt.
        raw=(target/'manifest.json').read_bytes()
        require(sha256(raw).hexdigest()==source_sha,'candidate manifest changed')
        meta=json.loads(raw)['manifest']
        require(meta['policy_version']==2230 and meta.get('v2230_parent_sha256')==PARENT_SHA
                and (meta.get('auxiliary_trial') or {}).get('adapter')==profile,
                'training receipt and checkpoint rule signatures differ')
        found.append((target,profile))
    require(len(found)==1,'expected one matching signed training receipt')
    return found[0]


def learned_path(source_sha, profile):
    path,signature=_candidate(source_sha)
    require(profile==signature,'candidate bound to different rules')
    return path


def resolve_actor(learned_sha=None):
    """Original weight comparison uses A. Trained weights select A/B by receipt."""
    if learned_sha is None:
        from pvpbot2 import profile2230
        return PARENT,profile2230.signature()
    path,signature=_candidate(learned_sha)
    rules_for(signature)
    return path,signature


def identity(path, source_sha, profile):
    path = Path(path).resolve(strict=True)
    require(re.fullmatch('[0-9a-f]{64}', profile)
            and (path==PARENT or path==learned_path(source_sha, profile)), 'source or adapter')
    raw=(path/'manifest.json').read_bytes()
    require(sha256(raw).hexdigest()==source_sha,'checkpoint changed')
    data = json.loads(raw)
    require(digest(path/'model.zip') == data['files']['model.zip'], 'archive changed')
    version = 2223 if path == PARENT else 2230
    require(data['manifest']['policy_version'] == version, 'wrong policy version')
    if version == 2223:
        require(source_sha == PARENT_SHA, 'reference changed')
    else:
        require(data['manifest']['v2230_parent_sha256'] == PARENT_SHA, 'wrong lineage')
    return dict(variant='V2230-rules', weights_version=version, signature=profile,
                checkpoint_sha256=source_sha, weights_sha256=data['files']['model.zip'],
                peer_bundle_sha256=BUNDLE_SHA, learning=False)


def validate_scope(args, duel_handoff, bundle, env):
    require(duel_handoff and args.mode=='evaluate' and args.stage=='D_pvp'
            and tuple(args.opponent_styles)==('frozen_model',)
            and args.resume and args.eval_inference_device=='cpu' and args.cpu_stochastic_evaluation
            and not args.deterministic_evaluation and args.root.resolve()==ROOT
            and env.get('PVPBOT2_FROZEN_DROP_PAIR_V2')=='1'
            and env.get('PVPBOT2_FROZEN_CPU_INFERENCE')=='1', 'wrong evaluation scope')
    require(not any(env.get('PVPBOT2_FROZEN_'+key)
                    for key in ['2228','2229',*(f'2227R{i}' for i in range(1,6))]), 'conflicting revision')
    require(not any(v for k,v in vars(args).items() if k.startswith(('migrate_','initialize_')))
            and getattr(args,'sprint_hold_odds_multiplier',None) is None
            and not getattr(args,'freeze_frame_timing_features',False), 'migration forbidden')
    require(digest(BUNDLE)==BUNDLE_SHA and bundle==json.loads(BUNDLE.read_bytes())
            and digest(ROOT/args.full_tactics_config)==CONFIG_SHA
            and digest(ROOT/args.roll_timing_config)==ROLL_SHA, 'reference or configuration mismatch')
    spec = identity(ROOT/args.resume, env.get('PVPBOT2_FROZEN_2230_SOURCE',''), env.get('PVPBOT2_FROZEN_2230',''))
    if spec['weights_version']==2223:
        require(spec['signature']==resolve_actor()[1],'unbound parent adapter')
    else:
        rules_for(spec['signature'])
    return spec


def install(spec, model, backend, metadata):
    from pvpbot2.full_tactic_policy import FullTacticMaskablePolicy
    origin,signature=resolve_actor(None if spec['weights_version']==2223 else spec['checkpoint_sha256'])
    profile=rules_for(signature)
    require(identity(origin,spec['checkpoint_sha256'],signature) == spec
            and metadata['files']['model.zip'] == spec['weights_sha256']
            and model.boundary_policy_version == metadata['manifest']['policy_version'] == spec['weights_version']
            and (spec['weights_version']==2223 or
                 (metadata['manifest'].get('auxiliary_trial') or {}).get('adapter')==signature)
            and type(model.policy) is model.policy_class is FullTacticMaskablePolicy
            and metadata['manifest']['full_tactics_configuration']['sha256']==CONFIG_SHA
            and metadata['normalization']['kind']=='fixed', 'unexpected loaded actor')
    profile.equip(model.policy)
    profile.attach(backend)
