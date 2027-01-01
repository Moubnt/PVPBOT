"""Optional finite A evaluation horizon; no game or model imports."""
import math


def validate_eval_trial_seconds(stage, seconds, attack_delay_max):
    if seconds is None:
        return
    if stage != 'A_roll':
        raise ValueError('eval-trial-seconds is only allowed for A_roll')
    if (type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 3
            or type(attack_delay_max) not in (int, float) or not math.isfinite(attack_delay_max)
            or attack_delay_max < 0 or attack_delay_max > seconds - 2):
        raise ValueError('Evaluation needs at least 3 seconds and attack-delay-max <= eval-trial-seconds - 2')


def trial_horizon_metadata(backend, evaluation_seconds=None):
    """D's original-life fault bound is never mislabeled a finite trial."""
    finite = backend.stage in ('P0_attack', 'A_roll')
    training = float(backend.trial_seconds) if finite else None
    defense = bool(getattr(backend, 'defense_mode', False))
    if defense:
        training = backend.defense_seconds
    return dict(training_trial_seconds=training,
                evaluation_trial_seconds=float(evaluation_seconds) if evaluation_seconds is not None else training,
                evaluation_trial_seconds_override=evaluation_seconds,
                finite_task_terminal=finite or defense,
                finite_defense_truncation=False,
                finite_defense_termination=defense,
                D_round_fault_bound_seconds=getattr(backend, 'max_round_seconds', None) if not finite else None)


class EvaluationHorizon:
    """Caller stops an interrupted evaluation before invoking restore().

    A horizon change never edits a running trial's deadline. The existing
    backend reads trial_seconds only when it begins the next finite trial.
    Default None performs no configuration write and preserves prior behavior.
    """
    def __init__(self, backend, env, seconds=None):
        validate_eval_trial_seconds(backend.stage, seconds,
                                    backend.attack_delay_range[1] if seconds is not None else 0.)
        self.backend, self.env, self.requested = backend, env, seconds
        self.original = getattr(backend, 'trial_seconds', None)
        self.actual_seconds = trial_horizon_metadata(backend, seconds)['evaluation_trial_seconds']
        self.changed = False

    def _require_closed(self):
        if (self.backend.active or not self.env.waiting_for_begin or getattr(self.env, 'updating', False)
                or getattr(self.env, '_pending_action', None) is not None):
            raise RuntimeError('Evaluation horizon can change only at a closed, inactive boundary')

    def activate(self):
        if self.requested is None:
            return
        self._require_closed()
        if self.changed:
            raise RuntimeError('Evaluation horizon is already applied')
        if self.actual_seconds != self.original:
            self.backend.trial_seconds = self.actual_seconds
            self.changed = True

    def restore(self):
        if not self.changed:
            return
        self._require_closed()
        self.backend.trial_seconds = self.original
        self.changed = False
