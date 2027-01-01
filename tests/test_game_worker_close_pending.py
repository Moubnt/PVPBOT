"""Wait for an actual new close observation, never acknowledge a cached one."""
from copy import deepcopy
import json
from pathlib import Path
import pytest
from tests.test_game_worker_death_drain import Harness


def missing(row):
    row["slots"][0].update(animation_internal_id=None,animation_clock_observed=False,
        animation_elapsed_seconds=None,animation_duration_seconds=None)


def pending():
    h=Harness()
    h.ready_to_close()
    h.tick(missing)
    assert h.core.handle_command(h.command(3,"close_round",round_id=1,receipt_id="final-sample"))
    assert h.core.phase=="death_draining" and h.core.final_receipt_id is None
    assert h.core.status([])["close_pending"] is not None
    return h


def test_clock_hole_waits_without_input_then_new_complete_row_acknowledges_once():
    h=pending()
    calls=deepcopy(h.runtime.calls)
    h.tick(missing)
    assert h.core.final_receipt_id is None and not h.runtime.enabled
    final=h.tick()
    assert h.core.phase=="terminal" and h.core.final_receipt_id=="final-sample"
    assert len([e for e in h.events if e["event"]=="round_closed"])==1
    closed=next(e for e in h.events if e["event"]=="round_closed")
    assert closed["observation_sequence"]==final["sequence"]
    assert all(c[0]=="heartbeat" for c in h.runtime.calls[len(calls):])
    assert not h.core.handle_command(h.command(3,"close_round",round_id=1,receipt_id="final-sample"))


@pytest.mark.parametrize("fault",["identity","hp","max_hp","active","death","gap","enabled","pending","held","maintenance"])
def test_wait_does_not_allow_state_or_ownership_change(fault):
    h=pending()
    def change(row):
        if fault=="identity":row["slots"][0]["local_id"]+=10
        elif fault=="hp":row["slots"][0]["hp"]-=1
        elif fault=="max_hp":row["slots"][0]["max_hp"]+=1
        elif fault=="active":row["slots"][0]["animation_internal_id"]=27032000
        elif fault=="death":row["slots"][0].update(animation_a=60502,animation_internal_id=60502)
        elif fault=="gap":row["external_gap"]=True
    if fault=="enabled":h.runtime.enabled=True
    elif fault=="held":h.runtime.held=["w"]
    elif fault=="pending":h.runtime.pending={"light":"old"}
    elif fault=="maintenance":h.core.maintenance_active=True
    h.tick(change)
    assert h.core.should_stop and h.core.final_receipt_id is None
    assert not h.runtime.enabled


@pytest.mark.parametrize("command",["stop","idle"])
def test_new_command_cancels_late_ack(command):
    h=pending()
    assert h.core.handle_command(h.command(4,command,round_id=1))
    h.tick()
    assert h.core.final_receipt_id is None
    assert h.core._pending_close is None


def test_no_observed_clear_baseline_cannot_wait_or_close():
    h=Harness()
    h.death()
    h.tick(missing)
    assert not h.core.handle_command(h.command(3,"close_round",round_id=1,receipt_id="unproved"))
    assert h.core.should_stop


def test_missing_clock_has_finite_five_second_bound_without_widening_sampling_gap():
    h=pending()
    for _ in range(101):
        if h.core.should_stop:break
        h.tick(missing)
    assert h.core.error=="close_round_fresh_observation_timeout"
    assert h.core.final_receipt_id is None
    assert not h.runtime.enabled


def test_real_peer_3023_hole_and_3024_actual_complete_observation_replay():
    root=Path(__file__).resolve().parents[1]
    doc=json.loads((root/"runs/analysis/d_pressure_close_fault_001/peer_close_window.json").read_text(encoding="utf-8"))
    source=doc["rows"]
    saved=deepcopy(source)
    h=Harness()
    h.core.run_id=doc["run_id"]
    h.core.round_id=6
    h.core.last_processed_seq=35
    h.core.phase="death_draining"
    h.core.terminal=dict(kind="death",dead_slots=[0])
    h.core.death_animation_seen={0}
    h.runtime.pause_policy("fixture_preexisting_proved_death")
    initial=next(r for r in source if r["sequence"]==3018)
    h.now=initial["read_ended"]+.001
    h.core.latest=initial
    h.core.last_sample_seq=3018
    h.core.terminal_last=initial
    h.core.drain_proof={"proof_id":"fixture_actual_death_drain"}
    h.core._remember_close_clear()
    for row in source:
        if not 3019<=row["sequence"]<=3023:continue
        h.now=row["read_ended"]+.001
        h.core.on_sample(row)
    assert h.core.latest["sequence"]==3023
    assert not h.core.latest["slots"][0]["animation_clock_observed"]
    command=h.command(36,"close_round",round_id=6,receipt_id="fixture_original_ledger_receipt")
    command["run_id"]=doc["run_id"]
    assert h.core.handle_command(command)
    assert h.core.final_receipt_id is None and h.core._pending_close is not None
    next_row=next(r for r in source if r["sequence"]==3024)
    h.now=next_row["read_ended"]+.001
    h.core.on_sample(next_row)
    assert h.core.final_receipt_id=="fixture_original_ledger_receipt"
    assert h.core.phase=="terminal" and not h.core.should_stop
    assert next(e for e in h.events if e["event"]=="round_closed")["observation_sequence"]==3024
    assert source==saved  # Counterfactual handshake replay, never rewriting actual failure/raw.
