"""Explicit human-clone-only action contract for the existing live trainer."""
from copy import deepcopy
import math


def apply_clone_contract(arguments, source_metadata, configuration):
    saved = source_metadata['manifest']
    original = saved['full_tactics_configuration']['config']
    if (not str(configuration.get('revision', '')).startswith('336_human_clone_')
            or configuration != original
            or saved['arguments'].get('movement_decision_seconds') != 1 / 30
            or any(saved['arguments'].get(k) is not False for k in
                   ('roll_timing_gate', 'roll_attack_animation_gate', 'direction_on_roll_window'))):
        raise ValueError('clone-only source/action contract mismatch')
    result = deepcopy(arguments)
    for flag in ('--roll-timing-gate', '--roll-attack-animation-gate', '--direction-on-roll-window'):
        while flag in result:
            result.remove(flag)
    if '--no-roll-attack-animation-gate' not in result:
        result.append('--no-roll-attack-animation-gate')
    flag = '--movement-decision-seconds'
    if flag in result:
        result[result.index(flag) + 1] = str(1 / 30)
    else:
        result += [flag, str(1 / 30)]
    if '--human-clone-contract' not in result:
        result.append('--human-clone-contract')
    # This does not alter actual Dodge/Block cancellation, resources, unknown
    # observation, request arbitration, HP/timing integrity, lease or stop rules.
    return result


def validate_runtime_contract(args, source_metadata, configuration):
    apply_clone_contract([], source_metadata, configuration)
    if (args.stage != 'D_pvp' or args.movement_decision_seconds != 1/30
            or not math.isclose(args.control_period_seconds,1/30,rel_tol=0.,abs_tol=1e-12) or args.roll_timing_config is None
            or args.roll_timing_gate or args.roll_attack_animation_gate
            or args.direction_on_roll_window):
        raise ValueError('human clone runtime differs from bound action contract')
