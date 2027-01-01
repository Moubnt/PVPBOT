"""A training-only choice of the existing paired spacing target at closed episode boundaries."""
from contextlib import contextmanager
import math
import random

from pvpbot2.boundary_ppo import DeferredBoundaryVecEnv


def validate(values):
    if not isinstance(values,(list,tuple)) or not 2<=len(values)<=8:
        raise ValueError('a training distance course needs two to eight different targets')
    if any(type(x) not in (float,int) or not math.isfinite(x) or not .5<=x<=6 for x in values):
        raise ValueError('training distances must be in the paired placement range of 0.5 to 6 metres')
    if len(set(values))!=len(values):raise ValueError('duplicate training start distance')
    return tuple(map(float,values))


def target_for(targets,seed,policy_version,first_step,index):
    block,slot=divmod(index,len(targets))
    generator=random.Random(f'paired-opening-v1/{seed}/{policy_version}/{first_step}/{block}')
    order=list(targets)
    generator.shuffle(order)
    return order[slot]


class OpeningDistanceVecEnv(DeferredBoundaryVecEnv):
    def __init__(self,backend,*,targets,seed,**kwargs):
        super().__init__(backend,**kwargs)
        self.targets=validate(targets)
        self.seed_for_placement=seed
        self.fixed_distance=backend.defense_start_distance
        self.training_origin=None
        self.counts={}

    @contextmanager
    def training_batch(self,first_step):
        if self.training_origin is not None:raise RuntimeError('nested training distance course')
        self.training_origin=int(first_step)
        self.counts.clear()
        try:yield
        finally:
            self.training_origin=None
            if not self.backend.active:self.backend.defense_start_distance=self.fixed_distance

    def begin_next_episode(self,policy_version):
        if not self.waiting_for_begin or self.updating:
            raise RuntimeError('opening distance can change only before a new episode')
        backend=self.backend
        if self.training_origin is None:
            backend.defense_start_distance=self.fixed_distance
            return super().begin_next_episode(policy_version)
        i=self.counts.get(policy_version,0)
        target=target_for(self.targets,self.seed_for_placement,policy_version,self.training_origin,i)
        backend.defense_start_distance=target
        # The next normal episode_started record contains its measured distance_initial.
        # Logging the draw before paired preparation avoids IO in live first-action timing.
        backend.emit('training_opening_distance',mode='training',next_episode=backend.episode+1,
            policy_version=policy_version,seed=self.seed_for_placement,rollout_initial_step=self.training_origin,
            trial_index=i,requested_m=target,targets_m=list(self.targets),fixed_exam_m=self.fixed_distance,
            placement='existing_paired_prepare_spacing',selection='seeded_permutation_per_block_v1')
        backend.training_spacing_recovery = True
        try:
            observation=super().begin_next_episode(policy_version)
        finally:
            backend.training_spacing_recovery = False
        self.counts[policy_version]=i+1
        return observation
