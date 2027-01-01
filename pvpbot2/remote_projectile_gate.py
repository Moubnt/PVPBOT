"""Observed/predicted spawn windows and possible remote arrival, never hit labels."""
from .roll_timing_gate import (
    REMOTE_IFRAME_OVERLAP_VERSION, _absolute_window, _clock, _describe,
    _finite, _static_windows, evaluate_roll_timing,
)


def observe_remote_overlap(gate, frames, row, now, *, timing_proof=None):
    result = dict(version=REMOTE_IFRAME_OVERLAP_VERSION, allowed=False,
        reason='uninitialized', source_at=now, target_windows=[],
        new_observed_spawn_events=[], requires_outer_mechanical_mask=True,
        guaranteed_safety=False, arrival_window_is_user_configured_proxy=True)

    def closed(reason):
        result['reason'] = reason
        return result

    if not _finite(now) or not isinstance(row, dict) or row.get('external_gap') is not False:
        return closed('source_gap_or_invalid')
    slots = row.get('slots')
    if not isinstance(slots, (tuple, list)) or len(slots) != 2:
        return closed('source_requires_exact_self_enemy_slots')
    clock, error = _clock(slots[1], now, gate._cfg.source_max_age_s)
    if error:
        return closed('enemy_'+error)
    previous = getattr(gate, '_remote_overlap_previous', None)
    gate._advance_instance(clock)
    receipts = [x for x in getattr(gate, '_remote_overlap_receipts', []) if x['end_at'] > now]
    candidates = list(receipts)
    configured = {x.animation_id: x.post_spawn_coverage_s for x in gate._cfg.remote_bullet_coverages}
    duration = configured.get(clock['animation_id'])
    if duration is not None:
        desc, error = _describe(frames, clock['animation_id'])
        if not error:
            windows, error = _static_windows(desc, 'bullet_spawn_windows', kind='Bullet')
            if not error:
                for window in windows:
                    absolute = _absolute_window(clock, window['start_seconds'], window['end_seconds'])
                    spawn = absolute['start_at']
                    item = dict(animation_id=clock['animation_id'], start_at=spawn,
                        end_at=spawn+duration, post_spawn_coverage_s=duration,
                        source_phase_s=clock['phase_s'], source_at=clock['sample_ended'],
                        bullet_start_seconds=window['start_seconds'],
                        bullet_end_seconds=window['end_seconds'])
                    key = (clock['animation_id'], window['start_seconds'], window['end_seconds'])
                    active = window['start_seconds'] <= clock['phase_s'] < window['end_seconds']
                    crossed = bool(previous and previous['animation_id'] == clock['animation_id']
                        and 0 < clock['sample_ended']-previous['sample_ended'] <= gate._cfg.source_max_age_s
                        and previous['phase_s'] < window['start_seconds'] <= clock['phase_s'])
                    if (active or crossed) and key not in gate._seen_spawn_windows:
                        gate._seen_spawn_windows.add(key)
                        item['origin'] = 'observed_spawn_interval' if active else 'observed_phase_crossing'
                        receipts.append(item)
                        candidates.append(item)
                        result['new_observed_spawn_events'].append(item)
                    elif spawn > now or (clock['phase_s'] < window['start_seconds']
                                         and key not in gate._seen_spawn_windows):
                        # The source phase may still precede spawn when the
                        # row completes just after its estimated wall time.
                        # An anticipated attack may still be interrupted. This
                        # transient permission is never retained as a projectile.
                        candidates.append(dict(item, origin='current_animation_future_spawn'))
        if error:
            result['current_spawn_track_error'] = error
    gate._remote_overlap_receipts = receipts
    gate._remote_overlap_previous = clock
    proof = timing_proof if timing_proof is not None else evaluate_roll_timing(frames, row, now, gate._cfg)
    if proof.get('source_at') != now:
        return closed('roll_prediction_source_mismatch')
    predicted = proof.get('predicted_mandatory_iframe_guarantee_bounds') or []
    if not predicted:
        return closed('roll_onset_or_iframes_unavailable')
    for target in candidates:
        if target['end_at'] <= now:
            continue
        overlaps = [dict(start_at=max(w['guaranteed_start_at'], target['start_at'], now),
                         end_at=min(w['guaranteed_end_at'], target['end_at'])) for w in predicted]
        overlaps = [x for x in overlaps if x['start_at'] < x['end_at']]
        result['target_windows'].append(dict(target, overlap_intervals=overlaps,
            eligible_target=bool(overlaps)))
    result['allowed'] = any(w['eligible_target'] for w in result['target_windows'])
    result['reason'] = ('predicted_iframe_overlaps_remote_arrival_proxy' if result['allowed']
                        else 'no_predicted_iframe_overlap_with_remote_arrival_proxy')
    return result
