"""Narrow observed Guard/Sprint source for an opt-in single Roll request."""
from collections.abc import Mapping

from .tactic_confirmation import _clock, _finite

VERSION = 'observed_guard_sprint_to_walk_roll_v1'
VERSION_V2 = 'observed_guard_sprint_to_walk_roll_v2'
WALK_IDS = frozenset((10020110, 10020111, 10020112, 10020113))
BODY_IDS = WALK_IDS | {10020210}
GUARD_IDS = frozenset((10019000, 10019001, 10019002))


def guarded_roll_source(row, now, version):
    """Return current observed facts, never predict or reconstruct a Guard layer."""
    if version is None:
        return None
    if version not in (VERSION, VERSION_V2):
        raise ValueError('unknown guarded Roll transition version')
    if (not isinstance(row, Mapping) or not _finite(now)
            or row.get('external_gap') or type(row.get('sequence')) is not int
            or not _finite(row.get('read_ended')) or not 0 <= now-row['read_ended'] <= .075):
        return None
    slots = row.get('slots', ())
    state = row.get('input', {})
    if (not isinstance(slots, (list, tuple)) or len(slots) != 2
            or not isinstance(state, Mapping) or state.get('enabled') is not True):
        return None
    held = state.get('held')
    if (not isinstance(held, (list, tuple)) or not all(isinstance(k, str) for k in held)
            or not set(held).intersection(('w', 'a', 's', 'd'))
            or 'space' in state.get('pending', {})):
        return None
    space_up = 'space' not in held
    if space_up and version != VERSION_V2:
        return None
    for actor in slots:
        if not isinstance(actor, Mapping):
            return None
        stamp = actor.get('sample_ended')
        if (actor.get('valid') is not True or actor.get('local_id') in (None, '', 0)
                or not _finite(actor.get('hp')) or actor['hp'] <= 0
                or actor.get('death_animation') is True or actor.get('self_death_animation') is True
                or not _finite(stamp) or not 0 <= now-stamp <= .075):
            return None
    own = slots[0]
    clock = _clock(own, now)
    errors = own.get('read_errors') or {}
    if (clock is None or clock['animation_id'] not in BODY_IDS or own.get('animation_speed') != 1.
            or not isinstance(errors, Mapping)
            or any(k in errors for k in ('animation_clock', 'animation_clock_companion',
                'animation_internal_id', 'animation_elapsed_seconds', 'animation_duration_seconds', 'animation_speed'))):
        return None
    companion = own.get('animation_clock_companion')
    if not isinstance(companion, Mapping) or companion.get('animation_id') not in GUARD_IDS:
        return None
    # 089: a prior independent release may already have lifted Space while
    # the actual RUN/Guard-release layer is still present. No other Space-up
    # locomotion or Guard state is covered by this new finite branch.
    if space_up and companion['animation_id'] != 10019002:
        return None
    phase, duration = companion.get('elapsed_seconds'), companion.get('duration_seconds')
    if not _finite(phase) or not _finite(duration) or not 0 <= phase < duration:
        return None
    return dict(version=version, actor_id=own['local_id'], sequence=row['sequence'],
        sampled_at=row['read_ended'], body_animation_id=clock['animation_id'],
        guard_animation_id=companion['animation_id'])
