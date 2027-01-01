from __future__ import annotations

from dataclasses import asdict, dataclass, field
import locale
import math
import re
import struct
import time
from typing import Literal

import pymem
import pymem.process


ValueType = Literal["int", "float", "utf16"]


@dataclass(frozen=True)
class MemoryField:
    """One direct-memory pointer-chain field.

    The offset list is written in the same leaf-to-root order used by the
    original reference table, because it is easier to compare while debugging.
    Runtime reading is done by this Python module; CT does not need to be open.
    For example:

    ``[0x138, 0x0, 0x190, slot * 0x10, LocalPlayerOffset]``

    means:

    1. read pointer at ``WorldChrMan + LocalPlayerOffset``
    2. read pointer at that result plus ``slot * 0x10``
    3. read pointer at that result plus ``0x190``
    4. read pointer at that result plus ``0x0``
    5. read the final value at that result plus ``0x138``
    """

    name: str
    offsets: tuple[int, ...]
    value_type: ValueType = "int"
    description: str = ""


@dataclass(frozen=True)
class AnimationClockSample:
    """One consistent TimeAct ring-buffer entry; play_time2 is diagnostic only."""

    animation_id: int
    elapsed_seconds: float
    duration_seconds: float
    read_index: int
    write_index: int
    play_time2: float
    source: str
    queue_entry_count: int = 1
    selection_version: str | None = None
    companion: dict[str, int | float] | None = None


@dataclass(frozen=True)
class CharacterMemorySnapshot:
    """One read-only slot sample, including field-level availability.

    ``valid`` retains its historical meaning: HP and max HP were readable.
    It does not certify other fields, current offsets, or an atomic sample.
    """

    slot: int
    local_id: int | None
    name: str | None
    hp: int | None
    max_hp: int | None
    max_hp_alt: int | None
    base_max_hp: int | None
    fp: int | None
    max_fp: int | None
    stamina: int | None
    max_stamina: int | None
    animation_a: int | None
    animation_b: int | None
    animation_speed: float | None
    position_x: float | None
    position_y: float | None
    position_z: float | None
    lock_target_handle: int | None
    locked: bool
    valid: bool
    current_poise: float | None = None
    facing_x: float | None = None
    facing_z: float | None = None
    fire_spear_buff_remaining: float | None = None
    fire_spear_buff_duration: float | None = None
    fire_spear_buff_observed: bool = False
    roll_iframe_effect_remaining: float | None = None
    roll_iframe_effect_duration: float | None = None
    roll_iframe_effect_observed: bool = False
    roll_iframe_effect_present: bool = False
    endure_effect_remaining: float | None = None
    endure_effect_duration: float | None = None
    endure_effect_observed: bool = False
    endure_effect_present: bool = False
    action_modifier_flags: int | None = None
    action_modifier_flags_observed: bool = False
    dodging_action_flag: bool = False
    jump_lower_body_iframe_action_flag: bool = False
    stamina_raw: int | None = None
    lock_target_observed: bool = False
    read_errors: dict[str, str] = field(default_factory=dict)
    animation_internal_id: int | None = None
    animation_elapsed_seconds: float | None = None
    animation_duration_seconds: float | None = None
    animation_clock_observed: bool = False
    animation_clock_status: str | None = None
    animation_clock_source: str | None = None
    animation_clock_read_index: int | None = None
    animation_clock_write_index: int | None = None
    animation_play_time2_seconds: float | None = None
    animation_clock_entry_count: int | None = None
    animation_clock_selection_version: str | None = None
    animation_clock_head: dict[str, int | float] | None = None
    animation_clock_companion: dict[str, int | float] | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


LOCAL_PLAYER_OFFSET = 0x10EF8
UNLOCKED_TARGET_HANDLE = 0xFFFFFFFFFFFFFFFF
POSITION_COMPONENT_OFFSET = 0x58
POSITION_VECTOR_OFFSET = 0x1E0
FACING_X_OFFSET = 0x1B8
FACING_Z_NEGATED_OFFSET = 0x1B0
CHR_MODULE_CONTAINER_OFFSET = 0x190
# Layout reference, pinned to the version inspected during this restoration:
# https://raw.githubusercontent.com/vswarte/fromsoftware-rs/16d266146bcc7e896ac0d9a2c020e0d4c07baf52/crates/eldenring/src/cs/chr_ins/module/time_act.rs
# Owner and ring indices were additionally checked with read-only local samples.
TIME_ACT_MODULE_OFFSET = 0x18
TIME_ACT_OWNER_OFFSET = 0x08
TIME_ACT_BUFFER_OFFSET = 0x20
TIME_ACT_ENTRY_SIZE = 0x10
TIME_ACT_ENTRY_COUNT = 10
TIME_ACT_BUFFER_AND_INDICES_SIZE = 0xA8
TIME_ACT_WRITE_INDEX_OFFSET = 0xC0
TIME_ACT_READ_INDEX_OFFSET = 0xC4
ANIMATION_CLOCK_READ_ATTEMPTS = 3
ANIMATION_CLOCK_END_TOLERANCE_S = 0.05
ANIMATION_CLOCK_SOURCE = "CSChrTimeActModule.anim_queue[read_idx].play_time"
ANIMATION_CLOCK_SELECTION_VERSION = "read-index-verified-layers-side-jump-v16"
# 36 stable raw double reads from three jumps, including ring wraparound:
# runs/analysis/close_mixed_attacks_001/ring_probe_003_layer_analysis.json
# Only these observed roles are accepted; an empty/other multi-entry ring is
# still unknown. Public A/B Roll gating is independent of this clock source.
ANIMATION_CLOCK_JUMP_ATTACK_IDS = frozenset((27033030, 27033230))
ANIMATION_CLOCK_JUMP_COMPANION_IDS = frozenset((10202000, 10202010))
# Probe023/raw_running_jump_010: ten stable double reads, including wrap,
# of Heavy after Short Jump 1 (Forward). Accept this ordered pair only;
# adding IDs to both sets above would admit unobserved cross-combinations.
# Probe025/raw_running_jump_light_011 adds ten stable Light/ShortJump reads.
ANIMATION_CLOCK_ADDITIONAL_JUMP_PAIRS = frozenset(((27033250, 10202030), (27033050, 10202030)))
# Probes031/032: 11/12 stable raw double reads of these backward-jump
# Heavy pairs. Keep them ordered, without admitting cross-combinations.
ANIMATION_CLOCK_BACKWARD_JUMP_PAIRS = frozenset(((27033230, 10202011), (27033240, 10202021)))
# Probe299: stable independent double reads of long-jump Light/Heavy layers.
# Only these ordered pairs are admitted; actual ring clocks are preserved.
# Raw provenance and byte-for-byte replays: tests/fixtures/animation_clock_long_jump299.json.
ANIMATION_CLOCK_LONG_JUMP_PAIRS = frozenset(((27033040, 10202020), (27033040, 10202023),
                                           (27033240, 10202020), (27033240, 10202023)))
# 48 independent stable double reads from side_jump301_03/04. Exact pairs,
# including neutral jump followed by side input; never infer a phase from A/B.
ANIMATION_CLOCK_SIDE_JUMP_PAIRS = frozenset(((27033230,10202012),(27033230,10202013),
                                           (27033240,10202022)))
# Probe028/raw_skill_recovery_013: eight stable body20111/recovery29108
# double reads, then one body20210/recovery29108 wrap followed by the same
# running clock as a single entry. These are exact ordered pairs only.
# The companion remains raw diagnostic data, not Guard or an attack clock.
ANIMATION_CLOCK_SKILL_RECOVERY_PAIRS = frozenset(((10020111, 10029108), (10020210, 10029108)))
# Guard roles, rather than individually enumerated direction/Guard pairs.
# Raw probes 001/003/006/007/008 contain 244 stable ordered Guard layers:
# locomotion at read_idx, Guard at read_idx+1, covering all ten ring indices.
# The finite 36 body + 7 upper IDs reuse the current-mod nonattacking review:
# runs/analysis/full_tactics_001/guard_clock_hiatus_audit_001.json
# SHA256 b9c2f3d9519f31dd6aaef63d75b511241832116b9037c4ac98cf24be89bbc4e8
# The role generalization and raw replay are recorded separately in:
# runs/analysis/full_tactics_001/guard_clock_gap_002/reader_role_audit_001.json
# This is not evidence of every Cartesian pair being directly observed, nor
# permission to admit other f10 IDs by numeric prefix. Both clocks still come
# from the stable live ring; no A/B phase or missing sample is reconstructed.
ANIMATION_CLOCK_GUARD_BODY_IDS = frozenset((
    10000000,
    10020000, 10020001, 10020002, 10020003,
    10020010, 10020011, 10020012, 10020013,
    10020020, 10020021, 10020022, 10020023,
    10020100, 10020101, 10020102, 10020103,
    10020110, 10020111, 10020112, 10020113,
    10020120, 10020121, 10020122, 10020123,
    10020200, 10020210, 10020220,
    10022100, 10022101, 10022102, 10022103,
    10022200, 10026020, 10026030, 10026250,
))
ANIMATION_CLOCK_GUARD_UPPER_IDS = frozenset((
    10000100, 10019000, 10019001, 10019002,
    10019100, 10023100, 10023200,
))
# Moving flask probe300: 57 stable independent double reads with locomotion
# at the head and flask startup/loop/end in the upper layer. Reuse only the
# finite already-reviewed locomotion roles (not a numeric-ID prefix).
# Preserve both raw entries; the policy-facing clock is the item action.
# tests/fixtures/animation_clock_moving_flask300.json contains raw provenance.
ANIMATION_CLOCK_FLASK_UPPER_IDS = frozenset((50110, 50111, 50112))


def _policy_animation_clock_fields(clock):
    if clock is None:
        return dict(animation_id=None,elapsed_seconds=None,duration_seconds=None,play_time2=None,
                    source=ANIMATION_CLOCK_SOURCE)
    companion=clock.companion
    if (clock.animation_id in ANIMATION_CLOCK_GUARD_BODY_IDS and isinstance(companion,dict)
            and companion.get('animation_id') in ANIMATION_CLOCK_FLASK_UPPER_IDS):
        return dict(animation_id=companion['animation_id'],elapsed_seconds=companion['elapsed_seconds'],
                    duration_seconds=companion['duration_seconds'],play_time2=companion['play_time2_seconds'],
                    source='CSChrTimeActModule.verified_moving_flask_upper.play_time')
    return dict(animation_id=clock.animation_id,elapsed_seconds=clock.elapsed_seconds,
                duration_seconds=clock.duration_seconds,play_time2=clock.play_time2,source=ANIMATION_CLOCK_SOURCE)

ACTION_FLAG_MODULE_OFFSET = 0x08
ACTION_MODIFIER_FLAGS_OFFSET = 0x40
ACTION_MODIFIER_PERFECT_INVINCIBILITY_BIT = 0
ACTION_MODIFIER_DODGING_BIT = 1
ACTION_MODIFIER_THROW_ATTACKER_INVINCIBILITY_BIT = 2
ACTION_MODIFIER_DEFENDER_INVINCIBILITY_BIT = 3
ACTION_MODIFIER_JUMP_LOWER_BODY_IFRAME_BIT = 4
TOUGHNESS_MODULE_OFFSET = 0x48
CURRENT_TOUGHNESS_OFFSET = 0x10
DISPLAY_POISE_SCALE = 10.0
SPECIAL_EFFECT_COMPONENT_OFFSET = 0x178
SPECIAL_EFFECT_LIST_HEAD_OFFSET = 0x8
SPECIAL_EFFECT_ID_OFFSET = 0x8
SPECIAL_EFFECT_NEXT_OFFSET = 0x30
SPECIAL_EFFECT_REMAINING_OFFSET = 0x40
SPECIAL_EFFECT_DURATION_OFFSET = 0x48
FIRE_SPEAR_BUFF_EFFECT_ID = 20_000_961
ROLL_IFRAME_EFFECT_ID = 430
# Paramdex names this persistent player buff ``[Weapon] Endure - Poise Buff``.
# Unlike frame-local HyperArmour/SuperArmour, it remains active across later
# animations and therefore must be observed from the live SpEffect list.
ENDURE_POISE_BUFF_EFFECT_ID = 1650
SPECIAL_EFFECT_SCAN_INTERVAL_S = 0.10
SPECIAL_EFFECT_MAX_ENTRIES = 128
STAMINA_FULL_JUMP_MARGIN = 8
# PROCESS_QUERY_INFORMATION | PROCESS_VM_READ; no write or control rights.
READ_ONLY_PROCESS_ACCESS = 0x0410

# This AOB locates the WorldChrMan pointer inside eldenring.exe.  Dots are
# regex wildcards for the four-byte RIP-relative offset.
WORLD_CHR_MAN_AOB = b"\x48\x8b\x05....\x48\x85\xc0\x74\x0f\x48\x39\x88"

PLAYER_FIELDS: dict[str, MemoryField] = {
    "name": MemoryField(
        "name",
        (0x9C, 0x580, 0x0, LOCAL_PLAYER_OFFSET),
        value_type="utf16",
        description="玩家名，UTF-16-LE。当前实测 slot 0=ExampleGuest，slot 1=ExampleHost。",
    ),
    "hp": MemoryField(
        "hp", (0x138, 0x0, 0x190, 0x0, LOCAL_PLAYER_OFFSET), description="当前血量"
    ),
    "max_hp": MemoryField(
        "max_hp",
        (0x13C, 0x0, 0x190, 0x0, LOCAL_PLAYER_OFFSET),
        description="当前最大血量",
    ),
    "max_hp_alt": MemoryField(
        "max_hp_alt",
        (0x140, 0x0, 0x190, 0x0, LOCAL_PLAYER_OFFSET),
        description="第二个最大血量候选字段，先记录用于诊断。",
    ),
    "base_max_hp": MemoryField(
        "base_max_hp",
        (0x144, 0x0, 0x190, 0x0, LOCAL_PLAYER_OFFSET),
        description="基础最大血量。不是奖励主字段，只用于诊断。",
    ),
    "fp": MemoryField(
        "fp",
        (0x148, 0x0, 0x190, 0x0, LOCAL_PLAYER_OFFSET),
        description="当前专注值/蓝条",
    ),
    "max_fp": MemoryField(
        "max_fp",
        (0x14C, 0x0, 0x190, 0x0, LOCAL_PLAYER_OFFSET),
        description="当前最大专注值",
    ),
    "stamina": MemoryField(
        "stamina",
        (0x154, 0x0, 0x190, 0x0, LOCAL_PLAYER_OFFSET),
        description="当前精力/绿条",
    ),
    "max_stamina": MemoryField(
        "max_stamina",
        (0x158, 0x0, 0x190, 0x0, LOCAL_PLAYER_OFFSET),
        description="当前最大精力",
    ),
    # animation_a is the current realized animation. animation_b is an
    # early/queued transition channel that often becomes a later animation_a,
    # but can be overwritten; use animation_a for hard rules/reward settlement.
    "animation_a": MemoryField(
        "animation_a",
        (0x90, 0x80, 0x190, 0x0, LOCAL_PLAYER_OFFSET),
        description="当前动画。截图里的第一个 Current Animation。",
    ),
    "animation_b": MemoryField(
        "animation_b",
        (0x40, 0x18, 0x190, 0x10, 0x58, 0x0, LOCAL_PLAYER_OFFSET),
        description="当前动画。另一条 Current animation 指针链。",
    ),
    "animation_speed": MemoryField(
        "animation_speed",
        (0x17C8, 0x28, 0x190, 0x0, LOCAL_PLAYER_OFFSET),
        value_type="float",
        description="玩家动作速度，静止准备状态通常为 1.0。",
    ),
}


class EldenRingMemoryReader:
    """Read Elden Ring player-slot values directly from Python.

    This class is read-only.  It never writes to game memory.  The ``slot``
    argument maps to the in-memory player display index: slot 0, slot 1, ... up to 5.
    In the current validation run slot 0 is ExampleGuest and slot 1 is
    ExampleHost, but this must remain configurable because matches can contain
    up to six players.
    """

    def __init__(
        self,
        process_name: str = "eldenring.exe",
        *,
        trusted_initial_full_slots: tuple[int, ...] = (0,),
    ) -> None:
        self.process_name = process_name
        self.trusted_initial_full_slots = set(trusted_initial_full_slots)
        # Pymem(process_name) requests full access and debug privilege by
        # default. Enumerate exact names and explicitly acquire only a read
        # handle. Exhaust the iterator so its process-list handle is closed.
        matches: set[int] = set()
        for process in pymem.process.list_processes():
            name = process.szExeFile.decode(
                locale.getpreferredencoding(False), errors="replace"
            )
            # Windows can retain the process entry after its last thread has exited.
            if name.casefold() == process_name.casefold() and process.cntThreads > 0:
                matches.add(int(process.th32ProcessID))
        if not matches:
            raise RuntimeError(f"process {process_name!r} was not found")
        if len(matches) != 1:
            raise RuntimeError(f"multiple processes exactly match {process_name!r}")
        self.pm = pymem.Pymem()
        try:
            process_id = next(iter(matches))
            self.pm.process_handle = pymem.process.open(
                process_id, debug=False, process_access=READ_ONLY_PROCESS_ACCESS
            )
            if not self.pm.process_handle:
                raise RuntimeError(f"cannot open {process_name!r} for read-only access")
            self.pm.process_id = process_id
            self.module = pymem.process.module_from_name(
                self.pm.process_handle, process_name
            )
            if self.module is None:
                raise RuntimeError(f"module {process_name!r} was not found")
            self.world_chr_man = self._find_world_chr_man()
        except Exception:
            self.close()
            raise
        self._stamina_debt_active: dict[int, bool] = {}
        self._stamina_last_value: dict[int, int] = {}
        self._slot_identities: dict[int, tuple[int, int]] = {}
        self._policy_signal_slots: set[int] = set()
        self._roll_iframe_signal_slots: set[int] = set()
        self._endure_signal_slots: set[int] = set()
        self._action_modifier_signal_slots: set[int] = set()
        self._special_effect_entry_cache: dict[tuple[int, int], int] = {}
        self._special_effect_absent_checked_at: dict[
            tuple[int, int],
            float,
        ] = {}

    def close(self) -> None:
        """Release the read-only process handle; repeated calls are harmless."""

        handle = self.pm.process_handle
        if handle:
            try:
                pymem.process.close_handle(handle)
            finally:
                self.pm.process_handle = None
                self.pm.process_id = None

    def _update_slot_identity(
        self, slot: int, character: int | None, local_id: int | None
    ) -> None:
        """Keep heuristic and pointer caches inside one observed character life."""

        identity = (
            (character, local_id)
            if character is not None and local_id is not None
            else None
        )
        if identity is None or self._slot_identities.get(slot) != identity:
            self._stamina_debt_active.pop(slot, None)
            self._stamina_last_value.pop(slot, None)
            for cache in (
                self._special_effect_entry_cache,
                self._special_effect_absent_checked_at,
            ):
                for key in tuple(cache):
                    if key[0] == slot:
                        cache.pop(key, None)
        if identity is None:
            self._slot_identities.pop(slot, None)
        else:
            self._slot_identities[slot] = identity

    def configure_policy_signal_slots(self, *slots: int) -> None:
        """Enable the bounded V4-only SpecialEffect read for selected slots.

        Poise and facing are fixed-offset reads and are cheap enough to retain
        on every snapshot. SpecialEffect list traversal is enabled only for
        explicitly selected policy slots so older agents and six-slot
        dashboards do not pay for a 20 Hz linked-list scan.
        """

        resolved = {int(slot) for slot in slots}
        if any(not 0 <= slot <= 5 for slot in resolved):
            raise ValueError("policy signal slots must stay in [0, 5]")
        self._policy_signal_slots = resolved

    def configure_roll_iframe_signal_slots(self, *slots: int) -> None:
        """Enable the bounded roll-i-frame SpecialEffect read for selected slots."""

        resolved = {int(slot) for slot in slots}
        if any(not 0 <= slot <= 5 for slot in resolved):
            raise ValueError("roll i-frame signal slots must stay in [0, 5]")
        self._roll_iframe_signal_slots = resolved

    def configure_endure_signal_slots(self, *slots: int) -> None:
        """Enable the persistent Endure-poise SpEffect read for selected slots."""

        resolved = {int(slot) for slot in slots}
        if any(not 0 <= slot <= 5 for slot in resolved):
            raise ValueError("Endure signal slots must stay in [0, 5]")
        self._endure_signal_slots = resolved

    def configure_action_modifier_signal_slots(self, *slots: int) -> None:
        """Enable exact TAE action-modifier flags for selected policy slots."""

        resolved = {int(slot) for slot in slots}
        if any(not 0 <= slot <= 5 for slot in resolved):
            raise ValueError("action-modifier signal slots must stay in [0, 5]")
        self._action_modifier_signal_slots = resolved

    def read_slot_action_modifier_flags(self, slot: int) -> int:
        """Read the current 64-bit ``CSChrActionFlagModule`` modifier mask."""

        character = self.read_slot_character_pointer(slot)
        modules = self.pm.read_ulonglong(
            character + CHR_MODULE_CONTAINER_OFFSET
        )
        if not modules:
            raise RuntimeError("character module container pointer is null")
        action_flag_module = self.pm.read_ulonglong(
            modules + ACTION_FLAG_MODULE_OFFSET
        )
        if not action_flag_module:
            raise RuntimeError("action flag module pointer is null")
        return int(
            self.pm.read_ulonglong(
                action_flag_module + ACTION_MODIFIER_FLAGS_OFFSET
            )
        )

    def _find_world_chr_man(self) -> int:
        """Find and dereference the WorldChrMan RIP-relative pointer."""

        module_bytes = self.pm.read_bytes(
            self.module.lpBaseOfDll, self.module.SizeOfImage
        )
        match = re.search(WORLD_CHR_MAN_AOB, module_bytes, re.DOTALL)
        if not match:
            raise RuntimeError("WorldChrMan AOB was not found in eldenring.exe")
        pattern_address = self.module.lpBaseOfDll + match.start()
        relative = self.pm.read_int(pattern_address + 3)
        pointer_location = pattern_address + relative + 7
        world_chr_man = self.pm.read_ulonglong(pointer_location)
        if not world_chr_man:
            raise RuntimeError("WorldChrMan pointer resolved to 0")
        return world_chr_man

    def _resolve_pointer_chain(self, offsets: tuple[int, ...], *, slot: int) -> int:
        """Resolve a direct-memory pointer chain for a player slot."""

        if not 0 <= slot <= 5:
            raise ValueError(f"slot must be in [0, 5], got {slot}")

        chain = list(offsets)
        # The second-to-last offset in these local-player chains is the player
        # slot displacement.  Keep this explicit so changing slots is obvious.
        chain[-2] = slot * 0x10

        address = self.world_chr_man
        for offset in reversed(chain[1:]):
            pointer_address = address + offset
            address = self.pm.read_ulonglong(pointer_address)
            if not address:
                raise RuntimeError(
                    f"null pointer while resolving slot {slot} at +{offset:#x}"
                )
        return address + chain[0]

    def read_slot_character_pointer(self, slot: int) -> int:
        """Return the character-instance pointer for a player slot.

        This is the pointer selected by ``LocalPlayerOffset -> slot * 0x10``.
        It is useful when comparing camera/lock-on state against the current
        opponent slot.
        """

        if not 0 <= slot <= 5:
            raise ValueError(f"slot must be in [0, 5], got {slot}")
        player_list = self.pm.read_ulonglong(self.world_chr_man + LOCAL_PLAYER_OFFSET)
        if not player_list:
            raise RuntimeError("local player list pointer resolved to 0")
        character = self.pm.read_ulonglong(player_list + slot * 0x10)
        if not character:
            raise RuntimeError(f"slot {slot} character pointer resolved to 0")
        return character

    def read_slot_local_id(self, slot: int) -> int:
        """Return the in-match local handle stored on a character instance."""

        return self.pm.read_ulonglong(self.read_slot_character_pointer(slot) + 0x8)

    def _read_time_act_identity(self, slot: int) -> tuple[int, int, int]:
        character = self.read_slot_character_pointer(slot)
        modules = self.pm.read_ulonglong(character + CHR_MODULE_CONTAINER_OFFSET)
        if not modules:
            raise RuntimeError("animation clock module container is null")
        time_act = self.pm.read_ulonglong(modules + TIME_ACT_MODULE_OFFSET)
        if not time_act:
            raise RuntimeError("animation clock TimeAct module is null")
        owner = self.pm.read_ulonglong(time_act + TIME_ACT_OWNER_OFFSET)
        if owner != character:
            raise RuntimeError("animation clock owner does not match the slot character")
        return character, modules, time_act

    def read_slot_animation_clock(self, slot: int) -> AnimationClockSample:
        """Read the latest internally played animation and its play time.

        The ten rows form a ring, so row zero is not necessarily current.
        Two matching reads include all rows plus both indices; pointer/owner
        identity is checked again afterwards. Three attempts bound the work
        when the game is updating or replacing the character concurrently.
        A stable single entry, an observed jump-layer pair or the finite
        reviewed body/Guard roles or exact observed skill-recovery pairs are
        accepted. Both entries are validated;
        the selected clock and
        public ``animation_internal_id`` remain the read_idx head. The next
        ring entry is preserved separately as a companion and is never
        substituted from raw indices or public A/B.
        This guards consistency within this clock read, not the full slot
        snapshot or the other character. No wall-clock estimate is substituted.
        """

        last_error: Exception | None = None
        for _attempt in range(ANIMATION_CLOCK_READ_ATTEMPTS):
            try:
                identity = self._read_time_act_identity(slot)
                buffer_address = identity[2] + TIME_ACT_BUFFER_OFFSET
                first = self.pm.read_bytes(buffer_address, TIME_ACT_BUFFER_AND_INDICES_SIZE)
                second = self.pm.read_bytes(buffer_address, TIME_ACT_BUFFER_AND_INDICES_SIZE)
                if len(first) != TIME_ACT_BUFFER_AND_INDICES_SIZE or len(second) != TIME_ACT_BUFFER_AND_INDICES_SIZE:
                    raise RuntimeError("animation clock buffer read was incomplete")
                if first != second:
                    raise RuntimeError("animation clock buffer or indices changed during reading")
                if self._read_time_act_identity(slot) != identity:
                    raise RuntimeError("animation clock character or module changed during reading")

                write_index, read_index = struct.unpack_from(
                    "<II", second, TIME_ACT_WRITE_INDEX_OFFSET - TIME_ACT_BUFFER_OFFSET
                )
                if not (0 <= read_index < TIME_ACT_ENTRY_COUNT and 0 <= write_index < TIME_ACT_ENTRY_COUNT):
                    raise RuntimeError(f"animation clock ring indices are invalid: read={read_index}, write={write_index}")
                entry_count = (write_index - read_index) % TIME_ACT_ENTRY_COUNT
                if entry_count not in (1, 2):
                    raise RuntimeError(f"animation clock ring indices are inconsistent: read={read_index}, write={write_index}")
                animation_id, elapsed, play_time2, duration = _decode_animation_clock_entry(
                    second, read_index
                )
                companion = None
                if entry_count == 2:
                    companion_index = (read_index + 1) % TIME_ACT_ENTRY_COUNT
                    other_id, other_elapsed, other_play_time2, other_duration = _decode_animation_clock_entry(
                        second, companion_index, companion=True
                    )
                    jump_pair = ((animation_id in ANIMATION_CLOCK_JUMP_ATTACK_IDS
                                  and other_id in ANIMATION_CLOCK_JUMP_COMPANION_IDS)
                                 or (animation_id, other_id) in ANIMATION_CLOCK_ADDITIONAL_JUMP_PAIRS
                                 or (animation_id, other_id) in ANIMATION_CLOCK_BACKWARD_JUMP_PAIRS
                                 or (animation_id, other_id) in ANIMATION_CLOCK_LONG_JUMP_PAIRS
                                 or (animation_id, other_id) in ANIMATION_CLOCK_SIDE_JUMP_PAIRS)
                    guard_pair = (animation_id in ANIMATION_CLOCK_GUARD_BODY_IDS
                                  and other_id in ANIMATION_CLOCK_GUARD_UPPER_IDS)
                    # Probe300: 81 stable independent double reads, including
                    # reversed order on the remote actor. Both entries are
                    # nonattacking: the already-reviewed finite locomotion
                    # roles and exactly 10029108. Keep the real read-index
                    # head/phase; neither A/B nor wall time supplies phase.
                    recovery_pair = ((animation_id == 10029108 and other_id in ANIMATION_CLOCK_GUARD_BODY_IDS)
                                     or (other_id == 10029108 and animation_id in ANIMATION_CLOCK_GUARD_BODY_IDS))
                    flask_pair = (animation_id in ANIMATION_CLOCK_GUARD_BODY_IDS
                                  and other_id in ANIMATION_CLOCK_FLASK_UPPER_IDS)
                    if not (jump_pair or guard_pair or recovery_pair or flask_pair):
                        raise RuntimeError(
                            f"animation clock two-entry pair is unverified: head={animation_id}, companion={other_id}"
                        )
                    companion = dict(index=companion_index, animation_id=other_id,
                                     elapsed_seconds=other_elapsed, play_time2_seconds=other_play_time2,
                                     duration_seconds=other_duration)
                return AnimationClockSample(
                    animation_id=animation_id,
                    elapsed_seconds=elapsed,
                    duration_seconds=duration,
                    read_index=read_index,
                    write_index=write_index,
                    play_time2=play_time2,
                    source=ANIMATION_CLOCK_SOURCE,
                    queue_entry_count=entry_count,
                    selection_version=ANIMATION_CLOCK_SELECTION_VERSION,
                    companion=companion,
                )
            except Exception as exc:
                last_error = exc
        raise RuntimeError(
            f"slot {slot} animation clock unavailable after {ANIMATION_CLOCK_READ_ATTEMPTS} attempts: {last_error}"
        ) from last_error

    def read_slot_lock_target_handle(self, slot: int) -> int | None:
        """Return the current lock-on target handle for a player slot.

        Empirical validation on 2026-07-04:
        - locked on slot 1: slot 0 + 0x6B0 == slot 1 local_id
        - unlocked:        slot 0 + 0x6B0 == 0xFFFFFFFFFFFFFFFF

        This field is authoritative for the locally controlled player on the
        current machine. For remote player slots, multiplayer replication may
        not expose the opponent machine's real lock target; in two-machine
        training that value must be reported by the opponent agent itself.
        """

        raw = self.pm.read_ulonglong(self.read_slot_character_pointer(slot) + 0x6B0)
        if raw in (0, UNLOCKED_TARGET_HANDLE):
            return None
        return raw

    def read_slot_position(self, slot: int) -> tuple[float, float, float]:
        """Return ``(x, y, z)`` for a player slot.

        Empirical validation on 2026-07-05:
        - character + 0x58 -> position component
        - position component + 0x1E0/0x1E4/0x1E8 -> x/y/z

        ``y`` is height. Pressing F changes y while leaving x/z stable; WASD
        changes x/z. First-version PVP distance uses planar x/z distance and
        keeps each player's y height as a separate hard input.
        """

        character = self.read_slot_character_pointer(slot)
        component = self.pm.read_ulonglong(character + POSITION_COMPONENT_OFFSET)
        if not component:
            raise RuntimeError(f"slot {slot} position component resolved to 0")
        position = (
            self.pm.read_float(component + POSITION_VECTOR_OFFSET),
            self.pm.read_float(component + POSITION_VECTOR_OFFSET + 0x4),
            self.pm.read_float(component + POSITION_VECTOR_OFFSET + 0x8),
        )
        if not all(math.isfinite(value) for value in position):
            raise RuntimeError(f"slot {slot} position contains a non-finite value")
        return position

    def read_slot_facing(self, slot: int) -> tuple[float, float]:
        """Return the normalized world X/Z direction the character faces.

        Live validation on 2026-07-29 compared both duel participants against
        their opponent ray while locked and while moving. The resulting dot
        products were 0.9992--0.9997. The Z component is stored with the
        opposite sign in the physics transform.
        """

        character = self.read_slot_character_pointer(slot)
        component = self.pm.read_ulonglong(character + POSITION_COMPONENT_OFFSET)
        if not component:
            raise RuntimeError(f"slot {slot} position component resolved to 0")
        facing_x = self.pm.read_float(component + FACING_X_OFFSET)
        facing_z = -self.pm.read_float(component + FACING_Z_NEGATED_OFFSET)
        magnitude = math.hypot(facing_x, facing_z)
        if not math.isfinite(magnitude) or magnitude <= 1.0e-6:
            raise RuntimeError(f"slot {slot} facing vector is invalid")
        return facing_x / magnitude, facing_z / magnitude

    def read_slot_current_poise(self, slot: int) -> float:
        """Return current poise in the same units shown by the status panel.

        ``CSChrToughnessModule::toughness`` is stored at one tenth of the
        displayed value. Live validation read 83/89 at rest for the local and
        remote duelists and 111 during both Flame Spear TAP and HOLD->RELEASE.
        The 111 is only the observed module field; it is *not* the complete
        effective HyperArmour total. V5 marks this read untrusted whenever a
        frame-table action-poise window or persistent Endure buff is active.
        """

        character = self.read_slot_character_pointer(slot)
        modules = self.pm.read_ulonglong(character + CHR_MODULE_CONTAINER_OFFSET)
        if not modules:
            raise RuntimeError(f"slot {slot} module container resolved to 0")
        toughness = self.pm.read_ulonglong(modules + TOUGHNESS_MODULE_OFFSET)
        if not toughness:
            raise RuntimeError(f"slot {slot} toughness module resolved to 0")
        value = (
            self.pm.read_float(toughness + CURRENT_TOUGHNESS_OFFSET)
            * DISPLAY_POISE_SCALE
        )
        if not math.isfinite(value) or not 0.0 <= value <= 10_000.0:
            raise RuntimeError(f"slot {slot} current poise is invalid: {value!r}")
        return float(value)

    def read_slot_special_effect(
        self,
        slot: int,
        effect_id: int,
    ) -> tuple[bool, float, float]:
        """Return ``(observed, remaining, duration)`` for one SpEffect.

        Every call establishes membership in the current linked list. A
        detached entry can retain its ID and timers, so an old pointer alone
        cannot establish that an effect is still active.
        """

        observed, _present, remaining, duration = self.read_slot_special_effects(
            slot,
            (effect_id,),
        )[int(effect_id)]
        return observed, remaining, duration

    def read_slot_special_effects(
        self,
        slot: int,
        effect_ids: tuple[int, ...],
        *,
        read_errors: dict[str, str] | None = None,
    ) -> dict[int, tuple[bool, bool, float, float]]:
        """Read several selected SpEffects with at most one linked-list scan.

        Every call shares one current, bounded list traversal among all
        requested IDs; neither old presence nor old absence answers a read.
        The cache maps retain only the latest scan's diagnostic results.
        Each result is
        ``(observed, present, remaining, duration)``. Presence is independent
        of the timer because real roll effect 430 is a zero-timer list node.
        Absence is established only at a null list end. A read failure, cycle,
        or scan limit leaves unresolved effects unavailable, with optional
        diagnostics in ``read_errors``.
        """

        requested = tuple(dict.fromkeys(int(value) for value in effect_ids))
        if not requested:
            return {}
        try:
            character = self.read_slot_character_pointer(slot)
            local_id = self.pm.read_ulonglong(character + 0x8)
            self._update_slot_identity(slot, character, local_id)
        except Exception as exc:
            self._update_slot_identity(slot, None, None)
            if read_errors is not None:
                for effect_id in requested:
                    read_errors[f"special_effect_{effect_id}"] = _read_error(exc)
            return {effect_id: (False, False, 0.0, 0.0) for effect_id in requested}
        now = time.perf_counter()
        results: dict[int, tuple[bool, bool, float, float]] = {}
        unresolved: set[int] = set(requested)
        for effect_id in requested:
            key = (int(slot), effect_id)
            # A removed node may remain readable with unchanged ID/timers.
            # Clear old answers before scanning, including on a failed scan.
            self._special_effect_entry_cache.pop(key, None)
            self._special_effect_absent_checked_at.pop(key, None)

        try:
            component = self.pm.read_ulonglong(
                character + SPECIAL_EFFECT_COMPONENT_OFFSET
            )
            if not component:
                raise RuntimeError(f"slot {slot} SpecialEffect component resolved to 0")
            current = self.pm.read_ulonglong(
                component + SPECIAL_EFFECT_LIST_HEAD_OFFSET
            )
            seen: set[int] = set()
            while (
                current
                and current not in seen
                and len(seen) < SPECIAL_EFFECT_MAX_ENTRIES
                and unresolved
            ):
                seen.add(current)
                current_id = self.pm.read_int(current + SPECIAL_EFFECT_ID_OFFSET)
                if current_id in unresolved:
                    remaining = self.pm.read_float(
                        current + SPECIAL_EFFECT_REMAINING_OFFSET
                    )
                    duration = self.pm.read_float(
                        current + SPECIAL_EFFECT_DURATION_OFFSET
                    )
                    if not (math.isfinite(remaining) and math.isfinite(duration)):
                        raise RuntimeError("SpecialEffect timers are invalid")
                    key = (int(slot), current_id)
                    self._special_effect_entry_cache[key] = current
                    self._special_effect_absent_checked_at.pop(key, None)
                    results[current_id] = (
                        True,
                        True,
                        max(0.0, float(remaining)),
                        max(0.0, float(duration)),
                    )
                    unresolved.remove(current_id)
                current = self.pm.read_ulonglong(current + SPECIAL_EFFECT_NEXT_OFFSET)
            if unresolved and current:
                reason = "cycle" if current in seen else "entry limit"
                raise RuntimeError(f"SpecialEffect scan reached {reason} before list end")
        except Exception as exc:
            for effect_id in unresolved:
                results[effect_id] = (False, False, 0.0, 0.0)
                if read_errors is not None:
                    read_errors[f"special_effect_{effect_id}"] = _read_error(exc)
            return results

        for effect_id in unresolved:
            self._special_effect_absent_checked_at[(int(slot), effect_id)] = now
            results[effect_id] = (True, False, 0.0, 0.0)
        return results

    def read_field(self, field: MemoryField, *, slot: int) -> int | float | str:
        address = self._resolve_pointer_chain(field.offsets, slot=slot)
        if field.value_type == "float":
            value = self.pm.read_float(address)
            if not math.isfinite(value):
                raise RuntimeError(f"{field.name} is not finite")
            return value
        if field.value_type == "utf16":
            return self.read_utf16_string(address)
        return self.pm.read_int(address)

    def read_utf16_string(self, address: int, *, max_bytes: int = 128) -> str:
        """Read a null-terminated UTF-16-LE string from process memory."""

        data = self.pm.read_bytes(address, max_bytes)
        end = 0
        while end + 1 < len(data):
            if data[end] == 0 and data[end + 1] == 0:
                break
            end += 2
        return data[:end].decode("utf-16-le", errors="ignore")

    def read_slot(self, slot: int) -> CharacterMemorySnapshot:
        read_errors: dict[str, str] = {}
        character = None
        local_id = None
        try:
            character = self.read_slot_character_pointer(slot)
        except Exception as exc:
            read_errors["character_pointer"] = _read_error(exc)
        try:
            if character is None:
                raise RuntimeError("character pointer unavailable")
            local_id = self.pm.read_ulonglong(character + 0x8)
        except Exception as exc:
            read_errors["local_id"] = _read_error(exc)
        self._update_slot_identity(slot, character, local_id)

        values: dict[str, int | float | str | None] = {}
        for name, field in PLAYER_FIELDS.items():
            try:
                values[name] = self.read_field(field, slot=slot)
            except Exception as exc:
                values[name] = None
                read_errors[name] = _read_error(exc)

        animation_clock = None
        try:
            animation_clock = self.read_slot_animation_clock(slot)
        except Exception as exc:
            read_errors["animation_clock"] = _read_error(exc)

        policy_animation_clock = _policy_animation_clock_fields(animation_clock)

        lock_target_observed = False
        try:
            lock_target_handle = self.read_slot_lock_target_handle(slot)
            lock_target_observed = True
        except Exception as exc:
            lock_target_handle = None
            read_errors["lock_target_handle"] = _read_error(exc)

        try:
            position_x, position_y, position_z = self.read_slot_position(slot)
        except Exception as exc:
            position_x = position_y = position_z = None
            for name in ("position_x", "position_y", "position_z"):
                read_errors[name] = _read_error(exc)

        try:
            facing_x, facing_z = self.read_slot_facing(slot)
        except Exception as exc:
            facing_x = facing_z = None
            read_errors["facing_x"] = read_errors["facing_z"] = _read_error(exc)

        try:
            current_poise = self.read_slot_current_poise(slot)
        except Exception as exc:
            current_poise = None
            read_errors["current_poise"] = _read_error(exc)

        fire_spear_buff_observed = False
        fire_spear_buff_remaining = None
        fire_spear_buff_duration = None
        roll_iframe_effect_observed = False
        roll_iframe_effect_present = False
        roll_iframe_effect_remaining = None
        roll_iframe_effect_duration = None
        endure_effect_observed = False
        endure_effect_present = False
        endure_effect_remaining = None
        endure_effect_duration = None
        action_modifier_flags = None
        action_modifier_flags_observed = False
        dodging_action_flag = False
        jump_lower_body_iframe_action_flag = False
        if slot in self._action_modifier_signal_slots:
            try:
                action_modifier_flags = self.read_slot_action_modifier_flags(
                    slot
                )
                action_modifier_flags_observed = True
                dodging_action_flag = bool(
                    action_modifier_flags
                    & (1 << ACTION_MODIFIER_DODGING_BIT)
                )
                jump_lower_body_iframe_action_flag = bool(
                    action_modifier_flags
                    & (
                        1
                        << ACTION_MODIFIER_JUMP_LOWER_BODY_IFRAME_BIT
                    )
                )
            except Exception as exc:
                action_modifier_flags = None
                read_errors["action_modifier_flags"] = _read_error(exc)
        selected_effect_ids: list[int] = []
        if slot in self._policy_signal_slots:
            selected_effect_ids.append(FIRE_SPEAR_BUFF_EFFECT_ID)
        if slot in self._roll_iframe_signal_slots:
            selected_effect_ids.append(ROLL_IFRAME_EFFECT_ID)
        if slot in self._endure_signal_slots:
            selected_effect_ids.append(ENDURE_POISE_BUFF_EFFECT_ID)
        effect_rows = self.read_slot_special_effects(
            slot,
            tuple(selected_effect_ids),
            read_errors=read_errors,
        )
        if FIRE_SPEAR_BUFF_EFFECT_ID in effect_rows:
            (
                fire_spear_buff_observed,
                _fire_spear_effect_present,
                fire_spear_buff_remaining,
                fire_spear_buff_duration,
            ) = effect_rows[FIRE_SPEAR_BUFF_EFFECT_ID]
        if ROLL_IFRAME_EFFECT_ID in effect_rows:
            (
                roll_iframe_effect_observed,
                roll_iframe_effect_present,
                roll_iframe_effect_remaining,
                roll_iframe_effect_duration,
            ) = effect_rows[ROLL_IFRAME_EFFECT_ID]
        if ENDURE_POISE_BUFF_EFFECT_ID in effect_rows:
            (
                endure_effect_observed,
                endure_effect_present,
                endure_effect_remaining,
                endure_effect_duration,
            ) = effect_rows[ENDURE_POISE_BUFF_EFFECT_ID]

        max_stamina = _as_int(values["max_stamina"])
        stamina_raw = _as_int(values["stamina"])
        stamina = self._normalize_slot_stamina(
            slot, stamina_raw, max_stamina
        )

        valid = values["hp"] is not None and values["max_hp"] is not None
        return CharacterMemorySnapshot(
            slot=slot,
            local_id=local_id,
            name=_as_str(values["name"]),
            hp=_as_int(values["hp"]),
            max_hp=_as_int(values["max_hp"]),
            max_hp_alt=_as_int(values["max_hp_alt"]),
            base_max_hp=_as_int(values["base_max_hp"]),
            fp=_as_int(values["fp"]),
            max_fp=_as_int(values["max_fp"]),
            stamina=stamina,
            max_stamina=max_stamina,
            animation_a=_as_int(values["animation_a"]),
            animation_b=_as_int(values["animation_b"]),
            animation_speed=_as_float(values["animation_speed"]),
            position_x=_as_float(position_x),
            position_y=_as_float(position_y),
            position_z=_as_float(position_z),
            lock_target_handle=lock_target_handle,
            locked=lock_target_handle is not None,
            valid=valid,
            current_poise=current_poise,
            facing_x=_as_float(facing_x),
            facing_z=_as_float(facing_z),
            fire_spear_buff_remaining=(_as_float(fire_spear_buff_remaining)),
            fire_spear_buff_duration=(_as_float(fire_spear_buff_duration)),
            fire_spear_buff_observed=bool(fire_spear_buff_observed),
            roll_iframe_effect_remaining=(_as_float(roll_iframe_effect_remaining)),
            roll_iframe_effect_duration=(_as_float(roll_iframe_effect_duration)),
            roll_iframe_effect_observed=bool(roll_iframe_effect_observed),
            roll_iframe_effect_present=bool(roll_iframe_effect_present),
            endure_effect_remaining=(_as_float(endure_effect_remaining)),
            endure_effect_duration=(_as_float(endure_effect_duration)),
            endure_effect_observed=bool(endure_effect_observed),
            endure_effect_present=bool(endure_effect_present),
            action_modifier_flags=action_modifier_flags,
            action_modifier_flags_observed=bool(
                action_modifier_flags_observed
            ),
            dodging_action_flag=bool(dodging_action_flag),
            jump_lower_body_iframe_action_flag=bool(
                jump_lower_body_iframe_action_flag
            ),
            stamina_raw=stamina_raw,
            lock_target_observed=lock_target_observed,
            read_errors=read_errors,
            animation_internal_id=policy_animation_clock['animation_id'],
            animation_elapsed_seconds=policy_animation_clock['elapsed_seconds'],
            animation_duration_seconds=policy_animation_clock['duration_seconds'],
            animation_clock_observed=animation_clock is not None,
            animation_clock_status="observed" if animation_clock is not None else "unavailable",
            animation_clock_source=policy_animation_clock['source'],
            animation_clock_read_index=(animation_clock.read_index if animation_clock else None),
            animation_clock_write_index=(animation_clock.write_index if animation_clock else None),
            animation_play_time2_seconds=policy_animation_clock['play_time2'],
            animation_clock_entry_count=(animation_clock.queue_entry_count if animation_clock else None),
            animation_clock_selection_version=ANIMATION_CLOCK_SELECTION_VERSION,
            animation_clock_head=(dict(
                index=animation_clock.read_index,
                animation_id=animation_clock.animation_id,
                elapsed_seconds=animation_clock.elapsed_seconds,
                play_time2_seconds=animation_clock.play_time2,
                duration_seconds=animation_clock.duration_seconds,
            ) if animation_clock else None),
            animation_clock_companion=(animation_clock.companion if animation_clock else None),
        )

    def _normalize_slot_stamina(
        self, slot: int, value: int | None, maximum: int | None
    ) -> int | None:
        normalized = _normalize_stamina(value, maximum)
        if value is None or maximum is None or maximum <= 0:
            return normalized

        if value < 0 or _looks_like_wrapped_stamina_debt(value, maximum):
            self._stamina_debt_active[slot] = True
            if normalized is not None:
                self._stamina_last_value[slot] = normalized
            return normalized

        previous = self._stamina_last_value.get(slot)
        debt_active = self._stamina_debt_active.get(slot, False)
        if (
            previous is None
            and value == maximum
            and slot not in self.trusted_initial_full_slots
        ):
            self._stamina_last_value[slot] = 0
            return 0

        sudden_full = (
            value == maximum
            and previous is not None
            and previous < maximum - STAMINA_FULL_JUMP_MARGIN
        )

        if value == maximum and (debt_active or sudden_full):
            self._stamina_last_value[slot] = 0
            return 0

        if value == maximum:
            self._stamina_debt_active.pop(slot, None)
            self._stamina_last_value[slot] = maximum
            return maximum

        if value >= maximum - STAMINA_FULL_JUMP_MARGIN:
            self._stamina_debt_active.pop(slot, None)
        if normalized is not None:
            self._stamina_last_value[slot] = normalized
        return normalized


def planar_distance(
    a: CharacterMemorySnapshot, b: CharacterMemorySnapshot
) -> float | None:
    """Return x/z-plane distance between two snapshots, ignoring height."""

    if (
        a.position_x is None
        or a.position_z is None
        or b.position_x is None
        or b.position_z is None
    ):
        return None
    return math.hypot(a.position_x - b.position_x, a.position_z - b.position_z)


def _as_int(value: object) -> int | None:
    return None if value is None else int(value)


def _normalize_stamina(value: int | None, maximum: int | None) -> int | None:
    """Keep wrapped remote stamina from looking like a real full bar.

    Local stamina can be a small negative signed value when the game allows
    stamina debt. Remote slots may expose that same debt as a zero-extended
    16-bit value, for example -1 becoming 65535. A fake huge value is worse
    than losing the negative amount because the policy would learn that the
    opponent suddenly refilled stamina, so suspicious wrapped values are
    clamped to 0 at the data source.
    """

    if value is None:
        return None
    if maximum is None or maximum <= 0:
        return value
    if value <= maximum:
        return value

    if _looks_like_wrapped_stamina_debt(value, maximum):
        return 0
    return value


def _looks_like_wrapped_stamina_debt(value: int, maximum: int) -> bool:
    suspicious_threshold = max(maximum * 2, 1000)
    return value >= suspicious_threshold


def _as_float(value: object) -> float | None:
    if value is None:
        return None
    resolved = float(value)
    return resolved if math.isfinite(resolved) else None


def _decode_animation_clock_entry(raw: bytes, index: int, *, companion: bool = False):
    label = "animation clock companion" if companion else "animation clock"
    animation_id, elapsed, play_time2, duration = struct.unpack_from(
        "<ifff", raw, index * TIME_ACT_ENTRY_SIZE
    )
    if not 0 <= animation_id < 1_000_000_000:
        raise RuntimeError(f"{label} ID is invalid: {animation_id}")
    if not all(math.isfinite(value) for value in (elapsed, play_time2, duration)):
        raise RuntimeError(f"{label} contains a non-finite time")
    if duration <= 0:
        raise RuntimeError(f"{label} duration is not positive: {duration}")
    if not 0 <= elapsed <= duration + ANIMATION_CLOCK_END_TOLERANCE_S:
        raise RuntimeError(f"{label} elapsed time is outside its duration: {elapsed} / {duration}")
    return animation_id, elapsed, play_time2, duration


def _read_error(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"


def _as_str(value: object) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text or None
