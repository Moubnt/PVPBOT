"""One private V2223 opponent in an already joined mirror room.

The host owns its own inputs. The caller polls check() during the match and
releases host inputs before leaving this context. No reset or second round.
"""
from pathlib import Path
import time
import uuid

from pvpbot2 import training_desk as desk
from pvpbot2.partner import Partner


BUNDLE = desk.ROOT / "runs/analysis/merge86/duel/v2223_8e9c3e982876/bundle.json"
MANIFEST = "6e4385a854082ce0ba6d7888710d9f86e38aaa2aa56e06de5d816f46da464f10"
EQUIPMENT = "6e059ca774a37fdfb5328063038e78dd715970ed739bec59e9df6c5ffc931736"
FIGHT_SECONDS = 180


class SmokePeer:
    def __init__(self, output: Path, *, lights=False):
        self.output = Path(output)
        self.run_id = "live_smoke_" + uuid.uuid4().hex
        self.peer = None
        self.command_seq = None
        self.closed = False
        self.next_guard = 0.
        self.lights = lights
        self.log = dict(run_id=self.run_id, policy="continuous_light" if lights else 2223, frozen=True)

    def _save(self):
        desk.save(self.output / "peer.json", self.log)

    def _guard(self):
        reason = self.ctl.stop_reason(desk.ROOT)
        if reason:
            raise InterruptedError(reason)

    def _wait(self, phase, seq, seconds):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self._guard()
            self.peer.check()
            state = self.peer.latest
            if state and state["phase"] == phase and state["last_processed_seq"] >= seq:
                if (state["latest_observation"] and state["inputs_disabled"]
                        and state["maintenance_disabled"] and state["os_keys"] == []):
                    return state
            time.sleep(.05)
        raise TimeoutError("partner waiting for " + phase)

    def _validate(self, state, *, locked):
        if (state["run_id"] != self.run_id or state["node_id"] != "partner"
                or state["frozen_model_identity"] != self.identity
                or state["round_id"] != 0 or state["terminal"]
                or state["runtime"]["held"] or state["runtime"]["pending"]
                or state["runtime"]["enabled"] or state["runtime"]["fault_reason"]
                or time.perf_counter() - self.peer.last_received_at > 1):
            raise RuntimeError("invalid or stale frozen opponent baseline")
        slots = state["latest_observation"]["slots"]
        if ([s.get("name") for s in slots] != ["ExampleGuest", "ExampleHost"]
                or any(not s["valid"] or s.get("local_id") is None or s["hp"] <= 0 for s in slots)
                or slots[0]["local_id"] == slots[1]["local_id"]):
            raise RuntimeError("unexpected characters in private room")
        ids = tuple(s["local_id"] for s in slots)
        if locked and (ids != self.ids or slots[0]["lock_target_handle"] != ids[1]
                       or not state["maintenance_proof"]["correct_lock"]):
            raise RuntimeError("opponent target changed or unlocked")
        return ids

    def __enter__(self):
        if self.closed or self.peer is not None:
            raise RuntimeError("one smoke duel per context")
        self.ctl = desk.legacy()
        self._guard()
        bundle = desk.read(BUNDLE)
        if (bundle["manifest_sha256"] != MANIFEST or bundle["equipment_sha256"] != EQUIPMENT
                or bundle["configuration_id"] != "mirror_f27_resource300"
                or bundle["deterministic"] is not False):
            raise RuntimeError("unexpected V2223 bundle")
        self.identity = {k: bundle[k] for k in ("manifest_sha256", "equipment_sha256", "configuration_id")}
        if self.lights:
            self.identity = bundle = None
        self.ctl.assert_no_local_controller()
        # Full node inventory can take over 5 seconds. Do it outside the
        # controller's lease. Partner monitors just its own small status file.
        self.ctl.authenticated_peer()
        self._guard()
        self.peer = Partner(desk.ROOT, self.run_id)
        try:
            self._guard()
            self.log.update(started=time.time(), manifest=None if self.lights else MANIFEST)
            self._save()
            self.peer.start(capture=False, max_seconds=300, frozen_model_bundle=bundle)
            self.ids = self._validate(self._wait("idle", -1, 65), locked=False)
            seq = self.peer.command("prepare", {"max_movement_s": 0})
            state = self._wait("ready", seq, 20)
            self._validate(state, locked=True)
            self.log.update(ready=time.time(), hp_peer_host=[s["hp"] for s in state["latest_observation"]["slots"]])
            self._save()
            return self
        except BaseException as exc:
            # A failed __enter__ does not trigger Python's context exit.
            self.__exit__(type(exc), exc, exc.__traceback__)
            raise

    def fight(self):
        if self.closed or self.command_seq is not None or "ready" not in self.log:
            raise RuntimeError("opponent not ready or already started")
        self._guard()
        self.peer.check()
        state = self.peer.latest
        if state["phase"] != "ready" or state["os_keys"] or not state["maintenance_disabled"]:
            raise RuntimeError("opponent no longer ready")
        self._validate(state, locked=True)
        if self.lights:
            args = dict(style="continuous_light", allow_partial_hp=True, seed=2223, duration_s=FIGHT_SECONDS + 10,
                        tail_s=1.5, start_delay_range_s=[.6,.8], interval_range_s=[.61,.89])
        else:
            args = dict(style="frozen_model", seed=2223, trial_id=self.run_id,
                    duration_s=FIGHT_SECONDS + 10, tail_s=1.5, allow_partial_hp=True,
                    require_terminal_receipt=True, deterministic=False,
                    model_manifest_sha256=MANIFEST, equipment_sha256=EQUIPMENT,
                    configuration_id=self.identity["configuration_id"])
        self.sent = time.perf_counter()
        self.command_seq = self.peer.command("opponent", args, next_round=True)
        self.log.update(fight_sent=time.time(), command_seq=self.command_seq)

    def check(self) -> bool:
        """No network round trip. End on death or horizon. Faults raise."""
        if self.closed or "end" in self.log:
            return True
        if self.peer is None:
            raise RuntimeError("enter SmokePeer first")
        self.peer.check()
        state = self.peer.latest
        now = time.perf_counter()
        if now >= self.next_guard:
            self._guard()
            self.next_guard = now + .15
        if now - self.peer.last_received_at > 1.5:
            raise TimeoutError("no fresh partner status")
        if state["phase"] in {"external_interrupt", "startup_failed", "stopped"}:
            raise RuntimeError("opponent stopped: " + str(state.get("error")))
        if state["terminal"] or state["phase"] in {"death_draining", "terminal"}:
            self.log["end"] = (state["terminal"] or {}).get("kind", state["phase"])
            return True
        slots = state["latest_observation"]["slots"]
        if tuple(s.get("local_id") for s in slots) != self.ids:
            raise RuntimeError("private duel pair changed")
        if self.command_seq is None:
            return False
        if state["last_processed_seq"] < self.command_seq:
            if now - self.sent > 5:
                raise TimeoutError("no opponent command acknowledgement")
            return False
        if state["round_id"] != 1 or state["phase"] not in {"opponent", "lock_recovery", "draining"}:
            raise RuntimeError("unexpected opponent phase " + str(state["phase"]))
        if now - self.sent >= FIGHT_SECONDS:
            self.log["end"] = "time_limit"
            return True
        return False

    def __exit__(self, exc_type, exc, tb):
        if self.closed:
            return
        self.closed = True
        if exc_type:
            self.log["failure"] = exc_type.__name__
        try:
            try:
                result = self.peer.close()
                self.log["stop_acknowledged"] = result.get("stop_acknowledged", False)
            finally:
                self.peer.revoke_lease()
                if self.peer.process and self.peer.latest:
                    proof = self.ctl.authenticated_peer(run_id=self.run_id)
                    self.log["release"] = {k: proof[k] for k in (
                        "phase", "peer_processes_quiet", "maintenance_disabled", "os_keys", "runtime")}
                else:
                    self.ctl.authenticated_peer()
                    self.log["no_worker_status"] = True
        except BaseException as error:
            self.log["cleanup_error"] = type(error).__name__
            raise
        finally:
            self.log["closed"] = time.time()
            self._save()
