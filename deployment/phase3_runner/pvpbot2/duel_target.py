"""Read-only target binding for a single manually started duel.

The caller owns the reader, input release and hotkey loop. Make a fresh
DuelTarget per F11 edge, bind immediately and discard it on any error. No
fallback opponent, waiting for a lock, or automatic relocking here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import threading
import time

from .primary_clock import primary_pair


class DuelTargetError(RuntimeError):
    """Stop the current duel and release inputs before returning to standby."""


def _valid_id(value):
    return type(value) is int and 0 < value < (1 << 64) - 1


@dataclass(frozen=True)
class _Actors:
    own: int
    target: int
    # Local instance tokens are compared only within this session. Never put
    # them in observations or diagnostics.
    own_instance: int = field(repr=False)
    target_instance: int = field(repr=False)


@dataclass
class _Snapshot:
    data: dict

    def to_dict(self):
        return self.data


class _PairReader:
    """Expose the selected two actors to the existing bounded clock retry."""

    def __init__(self, reader, actors, source_slot):
        self.reader = reader
        self.actors = actors
        self.source_slot = source_slot

    def read_slot(self, logical):
        source = self.source_slot if logical else 0
        row = self.reader.read_slot(source).to_dict()
        errors = row.get("read_errors") or {}
        expected = self.actors.target if logical else self.actors.own
        # Check each attempt, even if primary_pair would retry the clock.
        if (type(row.get("slot")) is not int or row["slot"] != source
                or not _valid_id(row.get("local_id")) or row["local_id"] != expected
                or not isinstance(row.get("name"), str) or not row["name"].strip()
                or any(key in errors for key in ("local_id", "character_pointer", "name"))):
            raise DuelTargetError("duel_actor_identity_unknown_or_changed")
        if (row.get("valid") is not True or "hp" in errors or "max_hp" in errors
                or type(row.get("hp")) is not int or type(row.get("max_hp")) is not int
                or not 0 < row["hp"] <= row["max_hp"]
                or 60502 in (row.get("animation_a"), row.get("animation_b"),
                             row.get("animation_internal_id"))):
            raise DuelTargetError("duel_actor_invalid_or_dead")
        # A replicated opponent's own lock need not be observable here.
        if not logical and (row.get("lock_target_observed") is not True
                            or "lock_target_handle" in errors or row.get("locked") is not True
                            or not _valid_id(row.get("lock_target_handle"))
                            or row["lock_target_handle"] != self.actors.target):
            raise DuelTargetError("duel_lock_unknown_or_changed")
        return _Snapshot(dict(row, source_slot=source, slot=logical))


class DuelTarget:
    """Main loop reads the pair. The input scheduler can only verify its lock."""

    def __init__(self, reader):
        self._reader = reader
        self._access = threading.Lock()
        self._actors = None
        self._names = None
        self._closed = False
        self.source_slot: int | None = None
        # Configure all possible sources. Only the two selected actors incur
        # a full read, and these calls do not read anything from the game.
        reader.configure_policy_signal_slots(*range(6))
        reader.configure_action_modifier_signal_slots(*range(6))
        reader.configure_roll_iframe_signal_slots(*range(6))

    def _locate(self):
        reader = self._reader
        # Capture the lock before doing anything else on the F11 edge.
        target = reader.read_slot_lock_target_handle(0)
        if not _valid_id(target):
            raise DuelTargetError("duel_not_locked")
        if self._actors is not None and target != self._actors.target:
            raise DuelTargetError("duel_lock_changed")
        own = reader.read_slot_local_id(0)
        if not _valid_id(own) or own == target:
            raise DuelTargetError("duel_invalid_self_or_self_lock")
        source = None
        for slot in range(1, 6):
            try:
                candidate = reader.read_slot_local_id(slot)
            except RuntimeError as exc:
                # The existing reader signals an empty player slot this way.
                # An unreadable list/slot could mask an ambiguous match.
                if str(exc) == f"slot {slot} character pointer resolved to 0":
                    continue
                raise
            if not _valid_id(candidate) or candidate == own:
                raise DuelTargetError("duel_candidate_identity_unknown")
            if candidate == target:
                if source is not None:
                    raise DuelTargetError("duel_target_ambiguous")
                source = slot
        if source is None:
            raise DuelTargetError("duel_target_missing")
        actors = _Actors(own, target, reader.read_slot_character_pointer(0),
                         reader.read_slot_character_pointer(source))
        if (not _valid_id(actors.own_instance) or not _valid_id(actors.target_instance)
                or actors.own_instance == actors.target_instance
                or self._actors is not None and self._actors != actors):
            raise DuelTargetError("duel_actor_instance_changed")
        final_lock = reader.read_slot_lock_target_handle(0)
        if not _valid_id(final_lock) or final_lock != target:
            raise DuelTargetError("duel_lock_changed_during_read")
        return actors, source

    def _sample(self, *, binding=False, verify_only=False):
        # Never race a deferred key-down check with a full two-actor read.
        with self._access:
            return self._sample_locked(binding=binding, verify_only=verify_only)

    def _sample_locked(self, *, binding=False, verify_only=False, execution=False, primary_start=None):
        try:
            if self._closed or binding != (self._actors is None):
                raise DuelTargetError("duel_requires_new_start")
            started = time.perf_counter()
            actors, source = self._locate()
            if verify_only:
                self.source_slot = source
                return
            reader = _PairReader(self._reader, actors, source)
            if execution:
                from .live_io import LiveSampler
                slots = LiveSampler._read_slots(reader)
            else:
                slots, retry = primary_pair(reader, started if primary_start is None else primary_start)
            names = tuple(row["name"] for row in slots)
            if self._names is not None and names != self._names:
                raise DuelTargetError("duel_actor_name_changed")
            # A stable identity may move between samples, never within one.
            if self._locate() != (actors, source):
                raise DuelTargetError("duel_pair_changed_during_read")
            self._actors = actors
            self._names = names
            self.source_slot = source
            return slots if primary_start is None else (slots, retry)
        except Exception as exc:
            self._closed = True
            self.source_slot = None
            if isinstance(exc, DuelTargetError):
                raise
            raise DuelTargetError("duel_target_read_failed") from exc

    def bind(self) -> list[dict]:
        """Take the first complete observation now or reject this start."""
        return self._sample(binding=True)

    def read(self) -> list[dict]:
        """Take a fresh pair with original timestamps and logical slots 0/1."""
        return self._sample()

    def read_primary(self, started):
        with self._access:
            return self._sample_locked(primary_start=started)

    def read_execution(self) -> list[dict]:
        """Apply the same lock and identity checks to a single auxiliary read."""
        with self._access:
            return self._sample_locked(execution=True)

    def verify(self) -> None:
        """Recheck identity and lock just before dispatch, without resampling HP."""
        self._sample(verify_only=True)

    def terminal_hp(self, source, *, available=None):
        """Check a short local replication tail after release, never rebind.

        Death may clear the lock before zero HP reaches this client. Do not
        cross a target switch, look for a replacement, or infer missing damage.
        """
        with self._access:
            a = self._actors
            if not self._closed or a is None or source not in range(1, 6):
                return None
            try:
                sides = (0, source)
                ids = (a.own, a.target)
                instances = (a.own_instance, a.target_instance)
                def unchanged():
                    lock = self._reader.read_slot_lock_target_handle(0)
                    if _valid_id(lock) and lock != a.target:
                        return False
                    return all(self._reader.read_slot_local_id(i) == ids[j] and
                               self._reader.read_slot_character_pointer(i) == instances[j]
                               for j, i in enumerate(sides))
                deadline = time.monotonic() + .15
                while available is None or available():
                    if not unchanged():
                        return None
                    hp = []
                    for j, i in enumerate(sides):
                        s = self._reader.read_slot(i).to_dict()
                        if (s.get("slot") != i or s.get("local_id") != ids[j]
                                or s.get("name") != self._names[j] or not s.get("valid")
                                or any(k in (s.get("read_errors") or {}) for k in
                                       ("hp", "max_hp", "name", "local_id", "character_pointer"))
                                or type(s.get("hp")) is not int or type(s.get("max_hp")) is not int
                                or not 0 <= s["hp"] <= s["max_hp"] or s["max_hp"] <= 0):
                            return None
                        hp.append(s["hp"])
                    if 0 in hp:
                        return hp if unchanged() else None
                    if available is None or time.monotonic() + .016 >= deadline:
                        return None
                    time.sleep(.016)
            except Exception:
                return None
