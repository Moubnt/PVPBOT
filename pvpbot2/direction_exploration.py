"""Explicit extra direction-entropy bonus; no sampling, reward or input changes."""
import math


def validate_direction_entropy_multiplier(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 < value <= 8:
        raise ValueError('direction entropy multiplier must be finite in (0, 8]')
    return float(value)


def validate_direction_entropy_override(mode, value):
    if value is None:
        return None
    if mode != 'train':
        raise ValueError('--direction-entropy-multiplier is train-only')
    return validate_direction_entropy_multiplier(value)


def apply_direction_entropy_override(model, value):
    before = getattr(model.policy, 'direction_entropy_multiplier', 1.)
    if value is not None:
        from .full_tactic_policy import FullTacticMaskablePolicy
        if type(model.policy) is not FullTacticMaskablePolicy:
            raise ValueError('direction entropy override requires FullTacticMaskablePolicy')
        model.policy.direction_entropy_multiplier = validate_direction_entropy_override('train', value)
        model.policy_kwargs = {**model.policy_kwargs, 'direction_entropy_multiplier': model.policy.direction_entropy_multiplier}
    after = getattr(model.policy, 'direction_entropy_multiplier', 1.)
    return dict(enabled=value is not None, requested=value, before=before, after=after,
                objective='native joint entropy + (multiplier-1)*masked direction marginal entropy',
                effective_direction_entropy_coef=float(model.ent_coef)*after,
                sampling_logp_values_weights_Adam_RNG_and_rewards_unchanged=True,
                native_train_entropy_loss_is_weighted_exploration_objective=after != 1.)
