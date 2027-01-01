"""Optional movement preference following an already observed melee hit."""
from .guard_reset_exploration import RunningHeavyHitPrior


class PostHitMovementPrior(RunningHeavyHitPrior):
    def __init__(self, schema, config):
        super().__init__(schema)
        self.config = config

    def _compute(self, obs):
        b=obs[:,:self.rows*self.width].reshape(-1,self.rows,self.width)
        col=lambda n:b[:,:,self.indices[n]]
        good=col('sample_present')==1
        for n in ('self_valid','enemy_valid','enemy_hp_valid','self_frame_phase_known','control_available'):
            good=good&(col(n)==1)
        good=good&(col('maintenance_active')==0)
        good=good&(col('enemy_max_hp_over_5000')==col('enemy_max_hp_over_5000')[:,-1:])
        age=col('age_fraction')*self.seconds
        hp=col('enemy_hp_fraction')
        active=(col('self_frame_attack0_active')==1)|(col('self_frame_attack1_active')==1)|(col('self_frame_attack2_active')==1)
        hit=(good[:,:-1]&good[:,1:]&(hp[:,1:]<hp[:,:-1])
             &(age[:,:-1]>age[:,1:])&(age[:,:-1]-age[:,1:]<=.076)
             &(age[:,1:]<=self.config['seconds'])&(active[:,:-1]|active[:,1:]))
        # Do not bias movement while in a new hurt, drink or guard state.
        # The caller intersects this with observed neutral/attack state.
        return good[:,-1]&(age[:,-1]==0)&hit.any(axis=1)
