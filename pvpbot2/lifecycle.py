"""Transport-free two-node round barriers, extracted from the legacy reset flow.

This module never imports game/input/RPC modules. Callers execute ``commands``
with bounded local workers and acknowledge real observations, not RPC status.
All deadlines and receipt ages use this coordinator's clock. Node monotonic
timestamps belong in diagnostic payloads and must not be compared here.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import math
import time
from typing import Callable, Mapping


class Phase(str, Enum):
    STOPPING = "stopping"
    PREPARING = "preparing"
    RESETTING = "resetting"
    BASELINE = "baseline"
    COMBAT = "combat"
    STOPPED = "stopped"


class LifecycleError(RuntimeError):
    pass


@dataclass(frozen=True)
class TerminalReceipt:
    """Reference to an already persisted final learner transition.

    The recorder must consume the last HP delta before constructing this
    receipt. ``kind`` keeps genuine termination apart from external truncation;
    this class intentionally does not implement rewards, GAE or bootstrap.
    """

    transition_id: str
    final_observation_id: str
    kind: str  # death, time_limit, trial_complete, external_interrupt
    reward: float
    dead_nodes: tuple[str, ...] = ()


@dataclass(frozen=True)
class BaselineProof:
    observation_id: str
    config_id: str
    self_id: str
    enemy_id: str
    self_hp: int
    self_max_hp: int
    enemy_hp: int
    enemy_max_hp: int
    valid: bool
    correct_lock: bool
    animations_clear: bool
    room_verified: bool
    observed_age_s: float


class RoundLifecycle:
    """Single-owner coordinator with cumulative, same-round barrier evidence.

    Startup: stop/release both -> prepare both -> fresh baselines -> start.
    Death: terminal receipt -> stop/release both -> death clear + relock both
    -> reset items on both -> own E3 completion proofs -> fresh baselines ->
    start. There is no fixed post-reset sleep and no mandatory PPO update.

    Each acknowledgement carries run_id, round_id and node_id. Duplicates and
    completed old rounds are harmless; an unexpected future round stops both.
    Recovery always starts a new run with a new initial observation/history.
    """

    def __init__(
        self, *, run_id: str, nodes: tuple[str, str], config_id: str,
        policy_version: str, timeout_s: float = 45.0,
        freshness_s: float = 0.5, clock: Callable[[], float] = time.monotonic,
        e3_animation_ids: tuple[int, ...] = (50180,),
    ) -> None:
        if not run_id or not config_id or not policy_version:
            raise ValueError("run/config/policy identifiers must be nonempty")
        if len(nodes) != 2 or len(set(nodes)) != 2 or not all(nodes):
            raise ValueError("exactly two distinct nodes are required")
        if not all(math.isfinite(v) and v > 0 for v in (timeout_s, freshness_s)):
            raise ValueError("timeouts must be positive and finite")
        if not e3_animation_ids:
            raise ValueError("verified E3 animation IDs are required")
        self.run_id, self.nodes, self.config_id = run_id, nodes, config_id
        self.policy_version = policy_version
        self.timeout_s, self.freshness_s, self.clock = timeout_s, freshness_s, clock
        self.e3_animation_ids = frozenset(e3_animation_ids)
        self.round_id = 0
        self.phase = Phase.STOPPING
        self.phase_started = clock()
        self.sequence = 0
        self.events: list[dict] = []
        self.commands: list[dict] = []
        self.stop_reason: str | None = None
        self.update_pending = False
        self.needs_reset = False
        self.terminal: TerminalReceipt | None = None
        self.released: set[str] = set()
        self.prepared: set[str] = set()
        self.e3_proofs: dict[str, str] = {}
        self.baselines: dict[str, tuple[BaselineProof, float]] = {}
        self._emit("initial_release_requested")
        self._command_both("stop_and_release")

    def _emit(self, event: str, **payload: object) -> None:
        self.sequence += 1
        self.events.append({"event_id": f"{self.run_id}:{self.round_id}:{self.sequence}",
                            "run_id": self.run_id, "round_id": self.round_id,
                            "coordinator_monotonic": self.clock(),
                            "phase": self.phase.value, "event": event, **payload})

    def _command_both(self, command: str, **payload: object) -> None:
        for node in self.nodes:
            self.commands.append({"run_id": self.run_id, "round_id": self.round_id,
                                  "node_id": node, "command": command, **payload})

    def drain_commands(self) -> list[dict]:
        commands, self.commands = self.commands, []
        return commands

    def _advance(self, phase: Phase) -> None:
        self.phase, self.phase_started = phase, self.clock()
        self._emit("phase_changed")

    def _fail(self, reason: str) -> None:
        self.stop(reason)
        raise LifecycleError(reason)

    def stop(self, reason: str) -> None:
        if self.phase == Phase.STOPPED:
            return
        self.stop_reason = reason
        self.commands.clear()  # queued start/reset commands must not survive stop
        self._advance(Phase.STOPPED)
        self._emit("paired_stop_requested", reason=reason)
        self._command_both("stop_and_release", reason=reason)

    def check_timeout(self) -> None:
        if self.phase not in (Phase.COMBAT, Phase.STOPPED):
            if self.clock() - self.phase_started >= self.timeout_s:
                self._fail(f"{self.phase.value}_timeout")

    def _accept(self, *, run_id: str, round_id: int, node_id: str) -> bool:
        self.check_timeout()
        if self.phase == Phase.STOPPED:
            return False
        if run_id != self.run_id or node_id not in self.nodes:
            self._fail("message_identity_mismatch")
        if round_id < self.round_id:
            self._emit("stale_message_ignored", node_id=node_id, message_round_id=round_id)
            return False
        if round_id != self.round_id:
            self._fail("future_round_message")
        return True

    def acknowledge_release(self, *, inputs_disabled: bool, held_keys: tuple[str, ...],
                            **identity: object) -> bool:
        if not self._accept(**identity):
            return False
        node = identity["node_id"]
        if node in self.released:
            return False
        if self.phase != Phase.STOPPING or not inputs_disabled or held_keys:
            self._fail("release_not_proved")
        self.released.add(node)
        self._emit("release_proved", node_id=node)
        if len(self.released) == 2:
            self._advance(Phase.PREPARING)
            self._command_both("prepare_reset" if self.needs_reset else "verify_initial_pair")
        return True

    def acknowledge_prepared(self, *, death_complete: bool, correct_lock: bool,
                             valid_pair: bool, **identity: object) -> bool:
        if not self._accept(**identity):
            return False
        node = identity["node_id"]
        if node in self.prepared:
            return False
        if self.phase != Phase.PREPARING or not all((death_complete, correct_lock, valid_pair)):
            self._fail("pre_reset_not_proved")
        self.prepared.add(node)
        self._emit("pre_reset_ready", node_id=node)
        if len(self.prepared) == 2:
            if self.needs_reset:
                self._advance(Phase.RESETTING)
                self._command_both("use_reset_items", slots=[1, 2, 3])
            else:
                self._advance(Phase.BASELINE)
                self._command_both("read_fresh_baseline")
        return True

    def acknowledge_e3(self, *, proof_id: str, completed_slots: tuple[int, ...],
                       animation_id: int, cycle_complete: bool, **identity: object) -> bool:
        if not self._accept(**identity):
            return False
        node = identity["node_id"]
        if node in self.e3_proofs:
            if self.e3_proofs[node] != proof_id:
                self._fail("conflicting_e3_proof")
            return False
        if (self.phase != Phase.RESETTING or not proof_id or completed_slots != (1, 2, 3)
                or animation_id not in self.e3_animation_ids or not cycle_complete):
            self._fail("e3_cycle_not_proved")
        self.e3_proofs[node] = proof_id
        self._emit("own_e3_cycle_complete", node_id=node, proof_id=proof_id,
                   animation_id=animation_id)
        if len(self.e3_proofs) == 2:
            self._advance(Phase.BASELINE)
            self._command_both("read_fresh_baseline")
        return True

    def acknowledge_baseline(self, proof: BaselineProof, **identity: object) -> bool:
        if not self._accept(**identity):
            return False
        if self.phase != Phase.BASELINE:
            self._fail("baseline_before_pair_ready")
        if self.update_pending:
            return False  # optimizer completion will explicitly request new observations
        if (not all((proof.valid, proof.correct_lock, proof.animations_clear,
                     proof.room_verified, proof.observation_id, proof.self_id, proof.enemy_id))
                or proof.config_id != self.config_id or proof.self_id == proof.enemy_id
                or proof.self_max_hp <= 0 or proof.enemy_max_hp <= 0
                or proof.self_hp != proof.self_max_hp or proof.enemy_hp != proof.enemy_max_hp
                or not math.isfinite(proof.observed_age_s)
                or not 0 <= proof.observed_age_s <= self.freshness_s):
            self._fail("invalid_baseline")
        node = identity["node_id"]
        self.baselines[node] = (proof, self.clock())
        self._emit("baseline_ready", node_id=node, proof=asdict(proof))
        return True

    def start_round(self) -> int:
        self.check_timeout()
        if self.phase != Phase.BASELINE or self.update_pending or len(self.baselines) != 2:
            raise LifecycleError("both fresh baselines and completed update are required")
        if any(self.clock() - received + proof.observed_age_s > self.freshness_s
               for proof, received in self.baselines.values()):
            self.baselines.clear()
            self._command_both("read_fresh_baseline")
            raise LifecycleError("baselines_expired")
        # Memory local IDs are per client: do not compare IDs across machines.
        baseline_ids = {node: proof.observation_id for node, (proof, _) in self.baselines.items()}
        self.round_id += 1
        self.terminal = None
        self._advance(Phase.COMBAT)
        self._emit("round_started", policy_version=self.policy_version,
                   first_observations=baseline_ids, rebuild_history=True)
        self._command_both("start_combat", policy_version=self.policy_version,
                           first_observations=baseline_ids, rebuild_history=True)
        return self.round_id

    def close_round(self, receipt: TerminalReceipt, *, run_id: str, round_id: int,
                    update_due: bool = False) -> bool:
        if run_id != self.run_id:
            self._fail("terminal_run_mismatch")
        if round_id < self.round_id:
            return False
        if round_id != self.round_id:
            self._fail("terminal_future_round")
        if self.terminal is not None:
            if receipt != self.terminal:
                self._fail("conflicting_terminal_receipt")
            return False
        if (self.phase != Phase.COMBAT or not receipt.transition_id
                or not receipt.final_observation_id or not math.isfinite(receipt.reward)
                or receipt.kind not in ("death", "time_limit", "trial_complete", "external_interrupt")
                or not set(receipt.dead_nodes).issubset(self.nodes)
                or (receipt.kind == "death" and not receipt.dead_nodes)):
            self._fail("invalid_terminal_receipt")
        self.terminal = receipt
        self._emit("terminal_recorded", receipt=asdict(receipt))
        if receipt.kind == "external_interrupt":
            self.stop("external_interrupt")
            return True
        self.update_pending = update_due
        self.needs_reset = True
        self.released.clear()
        self.prepared.clear()
        self.e3_proofs.clear()
        self.baselines.clear()
        self.commands.clear()
        self._advance(Phase.STOPPING)
        self._command_both("stop_and_release")
        return True

    def complete_update(self, policy_version: str) -> None:
        if not self.update_pending or self.phase in (Phase.COMBAT, Phase.STOPPED):
            raise LifecycleError("no update is permitted at this boundary")
        if not policy_version:
            raise ValueError("policy version is required")
        self.policy_version, self.update_pending = policy_version, False
        self.baselines.clear()
        self._emit("update_complete", policy_version=policy_version)
        if self.phase == Phase.BASELINE:
            self._command_both("read_fresh_baseline")

    def checkpoint_state(self) -> Mapping[str, object]:
        """Diagnostic state only; a restarted process must create a new run."""
        return {"schema": "pvpbot2_lifecycle_v1", "run_id": self.run_id,
                "round_id": self.round_id, "phase": self.phase.value,
                "policy_version": self.policy_version, "config_id": self.config_id,
                "stop_reason": self.stop_reason, "update_pending": self.update_pending,
                "terminal": asdict(self.terminal) if self.terminal else None,
                "restart_requires_new_run_and_history": True}
