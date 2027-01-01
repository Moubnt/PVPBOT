"""Stable tactical slots and physical intent, with no input or import effects.

The first four slots are the deployed simple-combat schema. New slots are
opt-in: expanding a policy/observation is a separate, explicit migration.
Logical key names resolve through the existing ActionExecutor.LOGICAL_KEYS:
heavy=Left, skill=Right, guard=right mouse, jump=F, crouch=Shift.
"""

from enum import IntEnum


class Tactic(IntEnum):
    NONE = 0
    ROLL = 1
    LIGHT = 2
    HEAVY_TAP = 3
    HEAVY_HOLD = 4
    HEAVY_RELEASE = 5
    SKILL_TAP = 6
    SKILL_HOLD = 7
    SKILL_RELEASE = 8
    GUARD_TAP = 9
    GUARD_HOLD = 10
    GUARD_RELEASE = 11
    JUMP = 12
    CROUCH = 13
    CHARGE_EVADE = 14
    BLUE_FLASK = 15


TACTICS = (
    "none", "roll", "light", "heavy", "heavy_hold", "heavy_release",
    "skill_tap", "skill_hold", "skill_release", "guard_tap", "guard_hold",
    "guard_release", "jump", "crouch", "charge_evade",
)
LEGACY_TACTICS = TACTICS[:4]
LEGACY_TACTIC_SCHEMA = "direction9_sprint3_tactic4_v1"
FULL_TACTIC_SCHEMA = "direction9_sprint3_tactic15_v2"
RESOURCE_TACTICS = TACTICS + ("blue_flask",)
RESOURCE_TACTIC_SCHEMA = "direction9_sprint3_tactic16_resource_v1"

HOLD_TACTICS = frozenset((Tactic.HEAVY_HOLD, Tactic.SKILL_HOLD, Tactic.GUARD_HOLD))
RELEASE_TACTICS = frozenset((Tactic.HEAVY_RELEASE, Tactic.SKILL_RELEASE, Tactic.GUARD_RELEASE))
ATTACK_TACTICS = frozenset((
    Tactic.LIGHT, Tactic.HEAVY_TAP, Tactic.HEAVY_HOLD, Tactic.HEAVY_RELEASE,
    Tactic.SKILL_TAP, Tactic.SKILL_HOLD, Tactic.SKILL_RELEASE, Tactic.CHARGE_EVADE,
))
GUARD_TACTICS = frozenset((Tactic.GUARD_TAP, Tactic.GUARD_HOLD, Tactic.GUARD_RELEASE))
SPACE_PULSE_TACTICS = frozenset((Tactic.ROLL, Tactic.CHARGE_EVADE))
TACTIC_KEYS = {
    Tactic.ROLL: "space", Tactic.LIGHT: "light", Tactic.HEAVY_TAP: "heavy",
    Tactic.HEAVY_HOLD: "heavy", Tactic.HEAVY_RELEASE: "heavy",
    Tactic.SKILL_TAP: "skill", Tactic.SKILL_HOLD: "skill", Tactic.SKILL_RELEASE: "skill",
    Tactic.GUARD_TAP: "guard", Tactic.GUARD_HOLD: "guard", Tactic.GUARD_RELEASE: "guard",
    Tactic.JUMP: "jump", Tactic.CROUCH: "crouch", Tactic.CHARGE_EVADE: "space",
}
