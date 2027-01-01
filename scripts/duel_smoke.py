"""Lab only. Run one explicitly requested, paired smoke test, never a training batch."""
from pathlib import Path
import sys
import threading
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from pvpbot2 import duel_assist as da
from scripts.duel_smoke_partner import SmokePeer


def lock_private(reader, guard):
    from pvpbot.control.hard_rules import HardRuleController
    from pvpbot2.input_runtime import WindowsControlMutex
    from pvpbot2.training_desk import legacy

    guard.check()
    if legacy().stop_reason(ROOT):
        raise da.Stopped("stopped before lock")
    slots = [reader.read_slot(i) for i in range(6)]
    if ([s.name for s in slots[:2]] != ["ExampleHost", "ExampleGuest"] or any(
            not s.valid or s.hp <= 0 for s in slots[:2]) or any(s.valid for s in slots[2:])):
        raise da.Stopped("not the private pair")
    if slots[0].lock_target_handle == slots[1].local_id:
        return
    controller = HardRuleController(reader, focus_callback=lambda **kw: guard.check())
    mutex = WindowsControlMutex()
    mutex.acquire()
    done = threading.Event()

    def stop():
        end = time.monotonic() + 8
        while not done.wait(.02):
            try:
                guard.check()
                if time.monotonic() >= end:
                    raise da.Stopped("lock timeout")
            except Exception:
                controller.input.disable_inputs()
                return

    thread = threading.Thread(target=stop, daemon=True)
    try:
        thread.start()
        if not controller.acquire_correct_lock(attempts=12, settle_s=.1, skip_forward_attempt=True,
                                               lock_stable_s=.15, abort_on_death=True).success:
            raise da.Stopped("cannot acquire host lock")
    finally:
        done.set()
        thread.join()
        try:
            controller.input.disable_inputs()
        finally:
            mutex.close()


def main(*, lights=False):
    import json
    output = da.OUTPUT / ("test_" + uuid.uuid4().hex[:12])
    output.mkdir(parents=True)
    print("evidence", output, flush=True)
    pid = da.current_game_pid()
    guard = da.StopGuard(pid, threading.Event())
    guard.check()
    pool_started = da.verify_pool(pid)
    model = da.load_agent()
    reader = da.attach(pid)
    try:
        lock_private(reader, guard)
        print("host locked, waiting for partner", flush=True)
        with SmokePeer(output, lights=lights) as peer:
            guard.check()
            target = da.DuelTarget(reader)
            print("partner ready", flush=True)
            last = []

            def monitor():
                if peer.check():
                    return True
                observation = peer.peer.latest["latest_observation"]["slots"]
                hp = [s["hp"] for s in observation]
                if not last or last[-1][1] != hp:
                    last.append([time.time(), hp])
                return False

            try:
                peer.fight()
                while peer.peer.latest["last_processed_seq"] < peer.command_seq:
                    guard.check()
                    if monitor():
                        raise da.Stopped("opponent stopped before first frame")
                    time.sleep(.005)
                result = da.run_duel(model, target, guard, lambda a, b: None, check=monitor,
                                     seed=42223, out=output, pool_started=pool_started)
                print("host stopped", result, flush=True)
            finally:
                peer.log["hp_peer_host"] = last
                peer.log["host_keys_at_end"] = [k for k in (1, 2, 16, 32, 37, 39, *map(ord, "WASDEQFR1234"))
                                                if da.down(k)]
        print("peer stopped", peer.log.get("release"))
    finally:
        reader.close()


if __name__ == "__main__":
    if sys.argv[1:] not in (["--private-one"], ["--private-one", "--lights"]):
        raise SystemExit("Explicit --private-one required")
    main(lights="--lights" in sys.argv)
