"""Trusted CPU full-policy resources, explicitly loaded before input ownership."""
from copy import deepcopy
import hashlib
from pathlib import Path
import time

import numpy as np

from .frozen_worker_model import FrozenModelResources, FrozenModelScript
from .full_opponent_backend import FullOpponentBackend


class FullOpponentScript(FrozenModelScript):
    def __init__(self, resources, args, now):
        super().__init__(resources, args, now)
        self.style = args['style']
        if self.style == 'passive_retreat4_v1':
            from .passive_retreat_opponent import VERSION
            self.policy_version = VERSION
        elif self.style == 'mirror_breakaway_v1':
            self.policy_version=self.adapter.rule.config['version']

    def execute_intent(self, row, *, runtime, clock, blocked, maintenance_active, death_draining):
        self.observe(row, maintenance_active=maintenance_active, death_draining=death_draining)
        result = self.adapter.prepare(now=clock(), deterministic=self.args['deterministic'], blocked=blocked)
        if not result.get('skipped'):
            self.decisions += 1
        return result

    def private_metadata(self):
        result = super().private_metadata()
        result['style'] = self.style
        if self.adapter.coverage is not None:
            result['animation_coverage'] = self.adapter.coverage.snapshot()
        if self.adapter.rule is not None:
            result['rule_opponent'] = self.adapter.rule.snapshot()
        return result


class FullOpponentResources(FrozenModelResources):
    full_tactics = True
    script_class = FullOpponentScript

    def bind_runtime(self, runtime, emit):
        for adapter in self.adapters.values():
            adapter.bind(runtime, emit)

    def new_round(self, args, **kwargs):
        if self.active is not None and not self.active.retired:
            raise ValueError('previous full opponent still active')
        self.adapter = self.adapters[args['style']]
        return super().new_round(args, **kwargs)


class FrozenSelfplayPair:
    """Two verified frozen actors share one input runtime and alternate only on a new round."""
    full_tactics = True

    def __init__(self, primary, alternate):
        actors = (primary, alternate)
        if not all(isinstance(r, FullOpponentResources) for r in actors):
            raise ValueError('paired selfplay requires two full actors')
        manifests = [r.adapters['frozen_model'].actor.manifest for r in actors]
        paired = manifests[1].get('paired_sampling') == 'mirror_paired_ppo_v1'
        if (primary.equipment_sha256 != alternate.equipment_sha256
                or primary.manifest_sha256 == alternate.manifest_sha256
                or (not paired and manifests[0]['weights_sha256'] == manifests[1]['weights_sha256'])
                or any('rule_opponent' in m or m.get('decision_period_s') != (1/30 if paired and i else .1)
                       or bool(m.get('paired_sampling')) != bool(paired and i)
                       or m.get('learning') is not False for i,m in enumerate(manifests))
                or len({r.adapter.backend.full_tactic_manager.resource_tactics for r in actors}) != 1):
            raise ValueError('incompatible frozen opponents or duplicate weights')
        self.actors = {r.manifest_sha256: r for r in actors}
        self.current = primary
        self.equipment, self.equipment_sha256 = primary.equipment, primary.equipment_sha256
        self.adapter = primary.adapter

    @property
    def manifest_sha256(self):
        return self.current.manifest_sha256

    def bind_runtime(self, runtime, emit):
        for actor in self.actors.values():
            actor.bind_runtime(runtime, emit)

    def public_metadata(self):
        return dict(self.current.public_metadata(),
                    preloaded_selfplay_pair=[r.public_metadata() for r in self.actors.values()])

    def new_round(self, args, **kwargs):
        if (args.get('style') != 'frozen_model' or args.get('model_manifest_sha256') not in self.actors
                or self.current.active is not None and not self.current.active.retired):
            raise ValueError('unregistered frozen opponent or previous round still active')
        selected = self.actors[args['model_manifest_sha256']]
        script = selected.new_round(args, **kwargs)
        self.current = selected
        return script


def load_full_resources(root, path, manifest, equipment, **kwargs):
    from . import frozen_profile2228b
    profile_evidence = frozen_profile2228b.evidence(root, path, manifest)
    if manifest.get('evaluation_only') is True and manifest.get('script_only') is True:
        if manifest.get('rule_opponent', {}).get('version') == 'mirror-retreat-2229-v1':
            from .retreat2229 import load_exam
        else:
            from .mirror_roll_exam import load_exam
        return load_exam(root, path, manifest, equipment, **kwargs)
    if manifest.get('script_only') is True:
        # One rule adapter only. A coach archive contains a rule descriptor,
        # never an SB3 model or a fallback historical actor.
        if manifest['rule_opponent']['version']=='mirror-coach-whiff-v1':
            from .whiff_coach import MirrorCoach, verify_archive
        elif manifest['rule_opponent']['version']=='mirror-coach-whiff-v2':
            from .whiff2_coach import MirrorCoach, verify_archive
        elif manifest['rule_opponent']['version']=='mirror-coach-spaceplay-v1':
            from .spaceplay_coach import MirrorCoach, verify_archive
        elif manifest['rule_opponent']['version'].endswith('-v2'):
            from .practice_coach import MirrorCoach, verify_archive
        else:
            from .mirror_coach import MirrorCoach, verify_archive
        config = verify_archive(manifest, path.parent/'model.zip')
        output = Path(root)/'runs/frozen_adapter_cache'/kwargs['manifest_sha256'][:16]
        coach = FullOpponentBackend(root, output/'coach', manifest, rule=MirrorCoach(config))
        if list(coach.backend.action_space.nvec) != manifest['normalization']['action_dimensions']:
            raise ValueError('coach action layout differs from peer masks')
        kwargs['verification'].update(cpu_only=True, learning=False, shape_verified=True,
            normalization_verified=True, script_only=True, actor_loaded=False,
            load_seconds=time.perf_counter()-kwargs['verification']['load_started_at'])
        result = FullOpponentResources(coach, equipment, **kwargs)
        result.adapters = {config['style']: coach}
        result._public_metadata.update(full_policy_schema=manifest['schema'],
                                      decision_period_s=coach.period_s, coverage_catalog={})
        return result
    import torch
    from sb3_contrib import MaskablePPO
    from .frame_coverage_opponent import FrameCoverageOpponent
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    archive = path.parent/'model.zip'
    if hashlib.sha256(archive.read_bytes()).hexdigest() != manifest['weights_sha256']:
        raise ValueError('full frozen model archive hash mismatch')
    # Only authenticated project-generated bytes are deserialized, after SHA verification.
    model = MaskablePPO.load(archive, env=None, device='cpu', force_reset=True)
    model.policy.set_training_mode(False)
    model.policy.requires_grad_(False)
    output = Path(root)/'runs/frozen_adapter_cache'/kwargs['manifest_sha256'][:16]
    frozen = FullOpponentBackend(root, output/'frozen', manifest, policy=model.policy)
    if profile_evidence:
        kwargs['verification']['frozen_profile'] = frozen_profile2228b.bind(root, model, frozen.backend)
    coverage = FullOpponentBackend(root, output/'coverage', manifest,
        coverage=FrameCoverageOpponent(manifest['coverage_catalog'],manifest.get('coverage_learning')))
    if (model.observation_space != frozen.backend.observation_space
            or not np.array_equal(model.action_space.nvec, frozen.backend.action_space.nvec)):
        raise ValueError('full frozen checkpoint shape differs from actual engine')
    mask = np.zeros(sum(model.action_space.nvec), dtype=bool)
    mask[[0, 9, 12]] = True
    with torch.no_grad():
        model.policy(torch.zeros((1, model.observation_space.shape[0])),
            deterministic=True, action_masks=mask.reshape(1, -1))
    kwargs['verification'].update(cpu_only=True, learning=False, shape_verified=True,
        normalization_verified=True, load_seconds=time.perf_counter()-kwargs['verification']['load_started_at'])
    result = FullOpponentResources(frozen, equipment, **kwargs)
    if profile_evidence:
        result._public_metadata['frozen_profile'] = frozen_profile2228b.binding()
        result._round_metadata['frozen_profile'] = frozen_profile2228b.binding()
    result.adapters = {'frozen_model': frozen, 'frame_coverage_v1': coverage}
    if manifest.get('rule_opponent') is not None:
        from .passive_retreat_opponent import PassiveRetreatOpponent, STYLE
        config=manifest['rule_opponent']
        from .breakaway_opponent import BreakawayOpponent,STYLE as BREAKAWAY
        from .anchor_pressure_opponent import AnchorPressureOpponent, CONFIG as ANCHOR, BASE_SHA
        from .stress_opponent import StressOpponent, RESET_CONFIG, ESCAPE_CONFIG, validate_stress
        if config in (RESET_CONFIG, ESCAPE_CONFIG):
            validate_stress(manifest)
            adapter = FullOpponentBackend(root, output/'stress', manifest, rule=StressOpponent(config))
        elif config == ANCHOR:
            if (manifest['source']['policy_version'] != 1391 or manifest['weights_sha256'] != BASE_SHA
                    or manifest['backend_options'].get('roll_timing_gate') is not True):
                raise ValueError('anchor overlay requires the verified v1391 model and current timing proofs')
            adapter = FullOpponentBackend(root, output/'anchor', manifest, policy=model.policy,
                                          rule=AnchorPressureOpponent(config))
        else:
            factory={STYLE:PassiveRetreatOpponent,BREAKAWAY:BreakawayOpponent}[config['style']]
            adapter = FullOpponentBackend(root, output/'passive', manifest,rule=factory(config))
        result.adapters[config['style']] = adapter
    result._public_metadata['full_policy_schema'] = manifest['schema']
    result._public_metadata['decision_period_s'] = frozen.period_s
    result._public_metadata['coverage_catalog'] = deepcopy(manifest['coverage_catalog'])
    return result
