"""Observed A/B/internal static-threat membership gate for Roll requests.

The gate is an externally imposed tactical mask.  It uses only the enemy
fields captured in the policy source row: fresh readable A/B or a verified
internal clock may establish that its *current whole animation* has a known
direct ``Attack`` window. Startup and recovery qualify immediately. Public
channels do not require a clock; a reliable internal clock needs no A/B match.

This does not reason about distance, hit timing, future input, projectile
lifetime, or threat persistence. A Bullet-only track qualifies only as the
same close-range creation-window proxy used by the timing gate.
"""
import math

VERSION = "observed-animation-A-B-or-internal-static-threat-gate-v5"
_MAX_AGE_S = .075


def _finite_number(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def _channel_proof(frames, enemy, channel, *, fresh):
    """Return independent evidence for one field in this source snapshot."""
    identity = enemy.get(channel)
    errors = enemy.get("read_errors") or {}
    observed = enemy.get(channel + "_observed") is not False
    trusted = (fresh and observed and channel not in errors
               and type(identity) is int and 0 <= identity < 10**9)
    if channel == "animation_internal_id":
        elapsed, duration = enemy.get("animation_elapsed_seconds"), enemy.get("animation_duration_seconds")
        observed = enemy.get("animation_clock_observed") is True
        trusted = (trusted and observed and "animation_clock" not in errors
                   and _finite_number(elapsed) and _finite_number(duration)
                   and duration > 0 and 0 <= elapsed <= duration + .05)
    proof = dict(animation_id=identity, observed=observed,
                 read_error=errors.get(channel), trusted=trusted,
                 animation_known=False, attacks_known=False,
                 direct_attack_membership=False, nearby_bullet_proxy_membership=False,
                 roll_threat_membership=False, table_id=None,
                 attack_windows=[], bullet_windows=[])
    if not trusted:
        return proof
    # ``None`` requests all direct-Attack windows in the already observed
    # animation, including startup and recovery.  No phase or next-frame data
    # is used to decide this tactic mask.
    description = frames.describe(identity, None)
    proof.update(animation_known=bool(description.get("animation_known")),
                 attacks_known=bool(description.get("attacks_known")),
                 table_id=description.get("table_id"),
                 attack_windows=description.get("attack_windows", []),
                 bullet_windows=description.get("bullet_spawn_windows", []))
    proof["direct_attack_membership"] = bool(
        proof["animation_known"] and proof["attacks_known"] and proof["attack_windows"])
    proof["nearby_bullet_proxy_membership"] = bool(
        proof["animation_known"] and proof["attacks_known"] and proof["bullet_windows"])
    proof["roll_threat_membership"] = (
        proof["direct_attack_membership"] or proof["nearby_bullet_proxy_membership"])
    return proof


def observed_attack_animation(frames, enemy, *, now):
    """Prove whether this source observation permits a Roll decision.

    ``enemy`` must be the enemy slot embedded in the same ``s_t`` row that is
    later masked. The returned proof is JSON-safe and records all channels so
    a later row cannot silently substitute a newer animation identity.
    """
    stamp = enemy.get("sample_ended")
    fresh = (enemy.get("valid") is True and _finite_number(now) and _finite_number(stamp)
             and 0 <= now - stamp <= _MAX_AGE_S)
    channels = {name: _channel_proof(frames, enemy, name, fresh=fresh)
                for name in ("animation_a", "animation_b", "animation_internal_id")}
    matched = [name for name, evidence in channels.items()
               if evidence["roll_threat_membership"]]
    attack_windows = [dict(source=source, **window) for source in matched
                      for window in channels[source]["attack_windows"]]
    bullet_windows = [dict(source=source, **window) for source, evidence in channels.items()
                      for window in evidence["bullet_windows"]]
    if matched:
        direct = [name for name in matched if channels[name]["direct_attack_membership"]]
        reason = ("known_direct_attack_animation_" + "_or_".join(direct)
                  if direct else "known_nearby_bullet_proxy_animation_" + "_or_".join(matched))
    elif not fresh:
        reason = "invalid_or_stale_source_observation"
    elif not any(evidence["trusted"] for evidence in channels.values()):
        reason = "no_trustworthy_animation_A_B_or_internal"
    elif any(evidence["animation_known"] and not evidence["attacks_known"]
             for evidence in channels.values() if evidence["trusted"]):
        reason = "direct_Attack_track_unknown"
    else:
        reason = "no_direct_Attack_or_Bullet_window_in_current_animation_A_B_or_internal"
    return dict(version=VERSION, allowed=bool(matched),
                source_animation_a=enemy.get("animation_a"),
                source_animation_b=enemy.get("animation_b"),
                source_internal_id=enemy.get("animation_internal_id"),
                source_observation_at=now, source_slot_at=stamp,
                source_fresh=fresh,
                rule="observed_A_B_or_verified_internal_contains_known_Attack_or_nearby_Bullet_proxy_without_phase_wait",
                matched_channels=matched, channels=channels,
                attack_windows=attack_windows, bullet_windows=bullet_windows,
                reason=reason)
