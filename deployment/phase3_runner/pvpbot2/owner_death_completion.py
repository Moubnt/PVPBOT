"""Read-only death-animation completion from the dying actor's own node.

This never supplies HP, reward, or a missing local phase. The ordinary paired
drain, original-life HP and current quiet-observation checks still close a round.
"""
from copy import deepcopy
from math import isfinite

VERSION = 'observed_peer_owner_death_exit_v2'
# Actual released stop animations seen after60502. They prove death exit only;
# the caller's terminal proof still requires both actors fully quiet afterward.
RELEASED_STOP_IDS = frozenset((10026020, 10026030))


def _number(value):
    return type(value) in (int, float) and isfinite(value)


def prove_owner_exit(history, *, run_id, round_id, local_now, duration,
                     expected_dead_slots, quiet_ids):
    """Remote slot0 is the peer's own actor, local slot1. Clocks stay separate."""
    if not _number(duration) or duration <= 0 or 0 not in expected_dead_slots:
        return None
    samples = []
    previous_sequence = None
    for received, status in history:
        if (not _number(received) or not 0 <= local_now - received <= .75
                or status.get('run_id') != run_id or status.get('round_id') != round_id
                or status.get('node_id') != 'partner' or status.get('phase') != 'death_draining'
                or status.get('require_terminal_receipt') is not True):
            continue
        terminal = status.get('terminal') or {}
        row = status.get('latest_observation') or {}
        sequence, stamp = row.get('sequence'), row.get('read_ended')
        publish = status.get('updated_monotonic')
        slots = row.get('slots')
        if (terminal.get('kind') != 'death'
                or set(terminal.get('dead_slots') or ()) != set(expected_dead_slots)
                or type(sequence) is not int or status.get('latest_observation_sequence') != sequence
                or type(terminal.get('observation_sequence')) is not int
                or terminal['observation_sequence'] > sequence
                or not _number(terminal.get('observed_at'))
                or not _number(stamp) or not _number(publish) or not 0 <= publish - stamp <= .1
                or terminal['observed_at'] > stamp
                or not isinstance(slots, list) or len(slots) != 2):
            continue
        slot = slots[0]
        phase, length, read_at = (slot.get(k) for k in
                                ('animation_elapsed_seconds', 'animation_duration_seconds', 'sample_ended'))
        if (slot.get('valid') is not True or slot.get('animation_clock_observed') is not True
                or type(slot.get('local_id')) is not int or not _number(read_at)
                or not 0 <= stamp - read_at <= .1 or not _number(phase) or not _number(length)
                or not 0 <= phase < length or type(slot.get('animation_internal_id')) is not int):
            continue
        if previous_sequence is not None and sequence <= previous_sequence:
            continue
        previous_sequence = sequence
        samples.append(dict(received=received, sequence=sequence, stamp=stamp,
                            slot=slot, terminal=terminal, status=status))
    if len(samples) < 3:
        return None
    end = samples[-1]
    slot, status = end['slot'], end['status']
    exit_ids = set(quiet_ids) | RELEASED_STOP_IDS
    if (any(slot.get(k) not in exit_ids for k in
            ('animation_internal_id', 'animation_a', 'animation_b'))
            or status.get('death_complete') is not True or status.get('inputs_disabled') is not True
            or status.get('maintenance_disabled') is not True or status.get('os_keys') != []):
        return None
    runtime = status.get('runtime') or {}
    if runtime.get('enabled') is not False or runtime.get('held') != [] or runtime.get('pending') != {}:
        return None
    # Use one observed instance only. Reject identity/terminal changes and large
    # telemetry holes; neither a death label nor a bare completion flag suffices.
    terminal_key = (end['terminal']['observation_sequence'], end['terminal'].get('observed_at'))
    if any(s['slot']['local_id'] != slot['local_id'] or
           (s['terminal']['observation_sequence'], s['terminal'].get('observed_at')) != terminal_key
           for s in samples):
        return None
    if any(not 0 < b['stamp'] - a['stamp'] <= .2 for a, b in zip(samples, samples[1:])):
        return None
    deaths = [s for s in samples if s['slot']['animation_internal_id'] == 60502]
    if len(deaths) < 2 or any(abs(s['slot']['animation_duration_seconds'] - duration) > .1 for s in deaths):
        return None
    if len({s['slot']['animation_elapsed_seconds'] for s in deaths}) < 2:
        return None
    if any(b['slot']['animation_elapsed_seconds'] < a['slot']['animation_elapsed_seconds']
           for a, b in zip(deaths, deaths[1:])):
        return None
    last = deaths[-1]
    if (last['sequence'] >= end['sequence']
            or duration - last['slot']['animation_elapsed_seconds'] > .075 + 1 / 30
            or any(s['slot']['animation_internal_id'] not in exit_ids
                   for s in samples if last['sequence'] < s['sequence'])):
        return None
    for s in samples:
        if s['sequence'] <= last['sequence']:
            continue
        state = s['status']; inputs = state.get('runtime') or {}
        if (state.get('inputs_disabled') is not True or state.get('maintenance_disabled') is not True
                or state.get('os_keys') != [] or inputs.get('enabled') is not False
                or inputs.get('held') != [] or inputs.get('pending') != {}):
            return None
    return dict(version=VERSION, proof_id=f'{run_id}:{round_id}:peer_owner_death_exit:{end["sequence"]}',
                local_phase_reconstructed=False, HP_inferred=False,
                current_pair_quiet_still_required=True,
                samples=[dict(received_at=s['received'], observation_sequence=s['sequence'],
                              remote_read_ended=s['stamp'], slot=deepcopy(s['slot']),
                              terminal=deepcopy(s['terminal'])) for s in deaths[-2:] + [end]])
