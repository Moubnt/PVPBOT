"""Fixed, visible-state spacing teaching reference. Evaluation only, never PPO."""
from __future__ import annotations

import numpy as np

from .retreat_hold_reference import current_distance
from .roll_light_probe import RollLightProbe
from .sprint_attack_gate import REVIEWED_SPRINT_LOCOMOTION_IDS


def metadata():
    return dict(fixed_reference='current_light_spacing_reference_v2',
        reference_is_training_policy=False, reference_action_rng_draws=0,
        reference_definition='retreat below3.45m; approach above4.6m; '
            'Light from nonattack body in3.25..3.7m after observed enemy active window start; '
            'legal Roll below2.7m preferring backward then lateral; no script-future input',
        existing_action_masks_unchanged=True, guaranteed_safe_distance=False,
        learned_ability_claimed=False)


def action(masks, *, distance_m, own_free, enemy_recovery, light_combination_allowed):
    masks = np.asarray(masks, dtype=bool)
    if masks.shape != (27,) or not np.isfinite(distance_m) or distance_m < 0:
        raise ValueError('spacing_reference_invalid_source_or_mask')
    legal = np.flatnonzero(masks[:9])
    if not len(legal) or not masks[12]:
        raise ValueError('spacing_reference_missing_legal_direction_or_None')
    if len(legal) == 1:
        direction = int(legal[0])
    elif distance_m < 3.45:
        direction = next((d for d in (3,6,7,0) if masks[d]), int(legal[0]))
    elif distance_m > 4.6:
        direction = next((d for d in (1,5,8,0) if masks[d]), int(legal[0]))
    else:
        direction = 0 if masks[0] else int(legal[0])
    sprint = 1 if direction and masks[10] else 0
    if not masks[9+sprint]:
        raise ValueError('spacing_reference_missing_legal_SprintKeep_or_Hold')
    tactic, reason = 0, 'move_or_wait'
    if distance_m < 2.7 and masks[13]:
        direction = next(d for d in (3,6,7,2,4,5,8,1,0) if masks[d])
        sprint = 0 if masks[9] else sprint
        tactic, reason = 1, 'legal_escape_roll'
    elif (own_free and enemy_recovery and 3.25 <= distance_m <= 3.7
          and masks[14] and masks[0] and masks[9]
          and light_combination_allowed(0,0)):
        direction, sprint, tactic, reason = 0,0,2,'observed_attack_at_range_edge_light'
    result = np.asarray((direction,sprint,tactic),dtype=np.int64)
    assert masks[direction] and masks[9+sprint] and masks[12+tactic]
    return result, dict(reason=reason,distance_m=distance_m,own_free=own_free,
                        enemy_recovery=enemy_recovery)


def source(row, *, frame, frames):
    distance = current_distance(row,sample_id=frame.sample_id,
        sampled_at=frame.sampled_at,episode_id=frame.episode_id)
    own,enemy = (RollLightProbe._clock(s,row['read_ended']) for s in row['slots'])
    own_free = own is not None and (own[0] in REVIEWED_SPRINT_LOCOMOTION_IDS
                                    or own[0] in (27110,27111,27112,27113))
    recovery = False
    if enemy is not None:
        desc = frames.describe(enemy[0])
        windows = desc['attack_windows'] + desc['bullet_spawn_windows']
        # The attack has visibly begun. This is a teaching hypothesis at the
        # range edge, NOT a label proving a whiff or forecasting a safe hit.
        recovery = bool(desc['attacks_known'] and windows and
                        any(w['start_seconds'] <= enemy[1] for w in windows))
    return dict(distance_m=distance,own_free=own_free,enemy_recovery=recovery)
