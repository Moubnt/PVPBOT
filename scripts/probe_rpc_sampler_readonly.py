"""Read-only 5s+5s sampler/RPC opener comparison; no input/video/node startup."""
from __future__ import annotations

import hashlib
import io
import json
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pvpbot.remote import client
from pvpbot.remote.protocol import load_link_config
from pvpbot2.live_io import LiveSampler


def statistics_ms(values):
    ordered = sorted(value * 1000 for value in values)
    if not ordered:
        return {"count": 0}
    return {"count": len(ordered), "median_ms": statistics.median(ordered),
            "p95_ms": ordered[int((len(ordered) - 1) * .95)], "max_ms": ordered[-1]}


def local_error_path_checks(original_factory):
    opener = original_factory()
    classes = [type(handler).__name__ for handler in opener.handlers]
    assert "HTTPSHandler" not in classes and "ProxyHandler" not in classes and "HTTPRedirectHandler" not in classes
    errors = []
    for code, message in [(302, "Found"), (401, "Unauthorized"), (500, "Server error")]:
        request = urllib.request.Request("http://unit-test.invalid/rpc", method="POST")
        try:
            opener.error("http", request, io.BytesIO(b"synthetic error body"), code, message,
                         {"Location": "http://never-contacted.invalid/"})
        except urllib.error.HTTPError as error:
            assert error.code == code and error.read() == b"synthetic error body"
            error.close()
            errors.append({"code": code, "raises_http_error": True, "network_request_sent": False})
        else:
            raise AssertionError("HTTP error was swallowed or redirected")
    return {"handler_classes": classes, "no_proxy_or_redirect": True, "errors": errors}


def main():
    config = load_link_config(ROOT)
    peer = json.loads((ROOT / "configs/local/dual_machine_peer.json").read_text(encoding="utf-8-sig"))
    host = peer["host"]
    identity = client.rpc(host, config, "status", timeout_s=3)
    if identity["node_id"] != peer["node_id"]:
        raise RuntimeError("Authenticated node identity mismatch")
    if identity["project_root"].replace("\\", "/").casefold() != peer["expected_project_root"].casefold():
        raise RuntimeError("Authenticated node root mismatch")
    expected_server = hashlib.sha256((ROOT / "deployment/partner_node/pvpbot/remote/server.py").read_bytes()).hexdigest()
    if identity["server_implementation_sha256"].lower() != expected_server:
        raise RuntimeError("Authenticated node server implementation mismatch")
    output = ROOT / "runs/rpc_sampler_comparison" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output.mkdir(parents=True, exist_ok=False)
    original_factory = client._private_http_opener
    phases = []
    sampler = LiveSampler(output / "sampler", period_s=.05, max_gap_s=.075)
    client_hash = hashlib.sha256((ROOT / "pvpbot/remote/client.py").read_bytes()).hexdigest()
    try:
        sampler.start()
        for name in ("old_build_opener", "new_http_only_threadlocal"):
            phase = {"name": name, "poll_period_s": .15, "requested_duration_s": 5.,
                     "schedule": "fixed 150ms start deadlines; missed deadlines are skipped", "rpc_calls": [], "openers": []}

            def measured_factory():
                began = time.perf_counter()
                if name == "old_build_opener":
                    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                else:
                    opener = original_factory()
                phase["openers"].append({"started": began, "ended": time.perf_counter()})
                return opener

            client._private_http_opener = measured_factory
            stop = threading.Event()
            sampler.mode = name
            phase["started"] = time.perf_counter()
            deadline_end = phase["started"] + 5.

            def poll():
                deadline = time.perf_counter()
                while not stop.is_set() and time.perf_counter() < deadline_end:
                    began = time.perf_counter()
                    result = {"started": began, "action": "status"}
                    try:
                        value = client.rpc(host, config, "status", timeout_s=1)
                        result["identity_verified"] = value.get("node_id") == peer["node_id"]
                        result["ok"] = result["identity_verified"]
                    except Exception as error:
                        # Never save request headers or exception text that could
                        # reflect authentication data from an HTTP response.
                        result["ok"] = False
                        result["error_type"] = type(error).__name__
                        result["http_code"] = getattr(error.__cause__, "code", None)
                    result["ended"] = time.perf_counter()
                    phase["rpc_calls"].append(result)
                    deadline += .15
                    if deadline <= result["ended"]:
                        deadline += (int((result["ended"] - deadline) / .15) + 1) * .15
                    stop.wait(max(0., min(deadline, deadline_end) - time.perf_counter()))

            thread = threading.Thread(target=poll, name=f"read_only_{name}", daemon=True)
            thread.start()
            stop.wait(max(0., deadline_end - time.perf_counter()))
            stop.set()
            thread.join(timeout=2)
            if thread.is_alive():
                raise RuntimeError("Bounded read-only RPC thread did not exit")
            phase["ended"] = time.perf_counter()
            phase["duration_s"] = phase["ended"] - phase["started"]
            phases.append(phase)
        if sampler.error:
            raise RuntimeError("Read-only memory sampler failed")
    finally:
        client._private_http_opener = original_factory
        sampler.close()
    if sampler.thread and sampler.thread.is_alive():
        raise RuntimeError("Read-only memory sampler did not exit")
    rows = [json.loads(line) for line in (output / "sampler/samples.jsonl").read_text(encoding="utf-8").splitlines()]
    for phase in phases:
        selected = [row for row in rows if phase["started"] <= row["monotonic"] < phase["ended"]]
        interval_rows = [row for row in selected if row["interval_s"] is not None
                         and row["monotonic"] - row["interval_s"] >= phase["started"]]
        phase["samples"] = len(selected)
        phase["sample_interval"] = statistics_ms([row["interval_s"] for row in interval_rows])
        phase["read_time"] = statistics_ms([row["read_ended"] - row["monotonic"] for row in selected])
        phase["gaps_over_75ms"] = sum(row["interval_s"] > .075 for row in interval_rows)
        phase["missing_50ms_slots"] = sum(row["missed_slots"] for row in interval_rows)
        phase["valid_counts"] = {str(slot): sum(row["slots"][slot]["valid"] for row in selected) for slot in (0, 1)}
        phase["opener_construction_or_lookup"] = statistics_ms([row["ended"] - row["started"] for row in phase["openers"]])
        phase["rpc_roundtrip"] = statistics_ms([row["ended"] - row["started"] for row in phase["rpc_calls"]])
        phase["rpc_failures"] = sum(not row["ok"] for row in phase["rpc_calls"])
        phase["gap_rows"] = [{"sequence": row["sequence"], "started": row["monotonic"],
                              "interval_s": row["interval_s"], "read_time_s": row["read_ended"] - row["monotonic"]}
                             for row in interval_rows if row["interval_s"] > .075]
    summary = {"scope": "read_only_local_memory_and_authenticated_status_only", "no_inputs_video_or_node_start": True,
               "sampler_stopped": True, "rpc_threads_stopped": True, "client_sha256": client_hash,
               "client_sha256_after": hashlib.sha256((ROOT / "pvpbot/remote/client.py").read_bytes()).hexdigest(),
               "peer": {"host": host, "node_id": identity["node_id"], "project_root": identity["project_root"],
                        "server_implementation_sha256": expected_server},
               "phases": phases, "http_error_review": local_error_path_checks(original_factory),
               "limitations": "Single old-then-new 5-second pair, not a long-run reliability guarantee; Windows scheduling and network noise remain."}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    compact = [{key: phase[key] for key in ("name", "samples", "sample_interval", "read_time", "gaps_over_75ms",
               "missing_50ms_slots", "opener_construction_or_lookup", "rpc_roundtrip", "rpc_failures", "valid_counts")}
               for phase in phases]
    print(json.dumps({"output": str(output), "sampler_stopped": True, "phases": compact}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
