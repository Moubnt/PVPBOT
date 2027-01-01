"""Synthetic certificates exercise bookkeeping, never certify live animation IDs."""
from copy import deepcopy
from dataclasses import replace

import pytest

from pvpbot2.scope_tracker import (VERSION, InstanceScopeTracker, ScopeFrame,
                                 ScopeObservation, ScopeRegistry)

IDLE, LIGHT, WALK, WHIFF, BACKSTAB, RECEIVE, RECOVER, BULLET = (
    10000000, 27032000, 10020110, 27031719, 27031710, 70000, 27500, 999)


def registry_document():
    entries = []
    for i, kind in ((IDLE, "finite_nonemitting"), (LIGHT, "finite_melee"),
                    (WALK, "finite_nonemitting"), (WHIFF, "paired_melee"),
                    (BACKSTAB, "paired_melee"), (RECEIVE, "paired_melee"),
                    (RECOVER, "paired_melee"), (BULLET, "unresolved_effect")):
        entries.append(dict(animation_id=i, kind=kind, evidence_refs=["fixture"],
            no_residual_after_observed_exit=kind != "unresolved_effect",
            settled_endpoint=i == IDLE,
            paired_group="synthetic-critical-chain" if kind == "paired_melee" else None))
    return dict(schema=VERSION, configuration_id="SYNTHETIC-NOT-GAME-EVIDENCE",
        frame_data_sha256="0" * 64,
        evidence_files={"fixture": {"path": "fixture.txt", "sha256": "0" * 64}}, entries=entries)


def tracker(document=None):
    doc = document or registry_document()
    return InstanceScopeTracker(ScopeRegistry(doc), configuration_id=doc["configuration_id"])


def frame(n, own=IDLE, enemy=IDLE, *, own_phase=None, enemy_phase=None, own_life="L0",
          enemy_life="L0", own_identity=11, enemy_identity=22, own_public=None,
          enemy_public=None, own_reliable=True, enemy_reliable=True, at=None):
    at = 10 + n * .05 if at is None else at
    observations = []
    for actor, i, phase, life, identity, public, reliable in (
        ("self", own, own_phase, own_life, own_identity, own_public, own_reliable),
        ("enemy", enemy, enemy_phase, enemy_life, enemy_identity, enemy_public, enemy_reliable)):
        observations.append(ScopeObservation(actor, life, identity, at, i,
            n * .05 if phase is None else phase, 20., 1., reliable,
            (i, i) if public is None else public, True))
    return ScopeFrame(f"fixture:{n}", n, at, tuple(observations))


def records(t, **where):
    return [r for r in t.snapshot()["records"] if all(r[k] == v for k, v in where.items())]


def test_registry_is_explicit_and_cannot_turn_unknown_effect_into_timeout_clearance():
    doc = registry_document()
    doc["entries"] = []
    t = tracker(doc)
    t.observe(frame(0))
    assert len(t.snapshot()["pending_record_ids"]) == 2
    assert not t.snapshot()["terminal_proof"]
    with pytest.raises(ValueError, match="configuration mismatch"):
        InstanceScopeTracker(ScopeRegistry(doc), configuration_id="wrong")
    doc = registry_document()
    doc["entries"][-1]["no_residual_after_observed_exit"] = True
    with pytest.raises(ValueError, match="unresolved effects"):
        ScopeRegistry(doc)
    with pytest.raises(ValueError, match="75ms"):
        InstanceScopeTracker(ScopeRegistry(registry_document()),
            configuration_id="SYNTHETIC-NOT-GAME-EVIDENCE", max_gap_s=.1)


def test_actor_and_same_id_restart_instances_do_not_share_a_resolution_key():
    t = tracker()
    t.observe(frame(0, LIGHT, LIGHT, own_phase=.5, enemy_phase=.5))
    t.observe(frame(1, LIGHT, LIGHT, own_phase=.01, enemy_phase=.55))
    own = records(t, actor="self", animation_id=LIGHT)
    assert len(own) == 2 and own[-1]["observed_entry_reason"] == "same_id_restart"
    assert len({r["record_id"] for r in own}) == 2
    t.observe(frame(2, IDLE, LIGHT, enemy_phase=.6))
    assert all(r["status"] == "resolved" for r in records(t, actor="self", animation_id=LIGHT))
    assert records(t, actor="enemy", animation_id=LIGHT)[0]["status"] == "pending"
    t.observe(frame(3))
    assert t.snapshot()["animation_scope_closed"]


def test_public_idle_does_not_hide_internal_attack_and_public_lag_delays_exit():
    t = tracker()
    t.observe(frame(0, LIGHT, own_public=(IDLE, IDLE)))
    t.observe(frame(1, LIGHT, own_public=(IDLE, IDLE)))
    assert records(t, animation_id=LIGHT)[0]["status"] == "pending"
    t.observe(frame(2, IDLE, own_public=(LIGHT, IDLE)))
    assert records(t, animation_id=LIGHT)[0]["status"] == "pending"
    t.observe(frame(3))
    assert records(t, animation_id=LIGHT)[0]["resolution"]["sample_id"] == "fixture:3"


def test_whiff_backstab_receiver_and_recovery_require_same_pair_joint_exit():
    t = tracker()
    t.observe(frame(0, WHIFF))
    t.observe(frame(1, BACKSTAB, RECEIVE))
    t.observe(frame(2, IDLE, RECEIVE))
    t.observe(frame(3, IDLE, RECOVER))
    t.observe(frame(4, IDLE, IDLE, enemy_public=(RECOVER, IDLE)))
    chain = [r for r in t.snapshot()["records"] if r["kind"] == "paired_melee"]
    assert len(chain) == 4 and all(r["status"] == "pending" for r in chain)
    t.observe(frame(5))
    chain = [r for r in t.snapshot()["records"] if r["kind"] == "paired_melee"]
    assert all(r["resolution"]["sample_id"] == "fixture:5" for r in chain)
    assert all(r["resolution"]["method"] == "joint_original_pair_observed_exit" for r in chain)


@pytest.mark.parametrize("change", [{"own_life": "L1"}, {"own_identity": 33}])
def test_new_life_or_changed_identity_cannot_close_previous_life(change):
    t = tracker()
    t.observe(frame(0, LIGHT))
    t.observe(frame(1, **change))
    assert records(t, animation_id=LIGHT)[0]["status"] == "pending"
    with pytest.raises(ValueError, match="retired original-life"):
        t.observe(frame(2))


def test_unknown_and_declared_bullet_persist_after_idle_without_expiry():
    t = tracker()
    t.observe(frame(0, BULLET, 123456))
    for n in range(1, 22):
        t.observe(frame(n))
    assert all(r["status"] == "pending" for r in t.snapshot()["records"]
               if r["animation_id"] in (BULLET, 123456))


def test_clock_gap_then_same_id_phase_drop_is_not_a_verified_restart():
    t = tracker()
    t.observe(frame(0, LIGHT, own_phase=.5))
    t.observe(frame(1, LIGHT, own_phase=.55, own_reliable=False))
    t.observe(frame(2, LIGHT, own_phase=.01))
    t.observe(frame(3))
    light = records(t, animation_id=LIGHT, source="internal")
    assert len(light) == 2
    assert light[-1]["observed_entry_reason"] == "after_observation_gap"
    assert all(r["observed_entry_reason"] != "same_id_restart" for r in light)
    assert records(t, source="observation_gap") and not t.snapshot()["animation_scope_closed"]
    assert light[0]["status"] == "pending" and light[0]["blocked_by"]


def test_opponent_clock_gap_blocks_new_paired_stage_even_when_processed_second():
    t = tracker()
    t.observe(frame(0))
    t.observe(frame(1, IDLE, RECEIVE, own_reliable=False))
    t.observe(frame(2))
    receiver = records(t, animation_id=RECEIVE)[0]
    assert receiver["blocked_by"] and receiver["status"] == "pending"


def test_true_time_gap_and_phase_jump_are_not_silently_repaired():
    t = tracker()
    t.observe(frame(0, LIGHT))
    t.observe(frame(1, at=10.1))
    assert "noncontinuous_actor_samples" in {r["observed_entry_reason"] for r in records(t, source="observation_gap")}
    t = tracker()
    t.observe(frame(0, LIGHT, own_phase=.1))
    t.observe(frame(1, LIGHT, own_phase=.8))
    assert "same_id_phase_discontinuity" in {r["observed_entry_reason"] for r in records(t, source="observation_gap")}


def test_public_only_finite_stage_keeps_unknown_phase_and_waits_for_exit():
    t = tracker()
    t.observe(frame(0, own_public=(LIGHT, IDLE)))
    public = records(t, source="public_only")[0]
    assert not public["actual_onset_known"] and public["status"] == "pending"
    t.observe(frame(1))
    assert records(t, source="public_only")[0]["status"] == "resolved"


def test_finite_movement_exit_preserves_history_and_does_not_claim_terminal_or_hp():
    t = tracker()
    t.observe(frame(0, WALK))
    t.observe(frame(1))
    state = t.snapshot()
    assert state["animation_scope_closed"] and not state["terminal_proof"]
    assert state["hp_accounting"] == "not_read_or_modified"
    assert records(t, animation_id=WALK)[0]["status"] == "resolved"
    # Snapshot mutation cannot clear internal pending or rewrite history.
    state["records"].clear()
    assert records(t, animation_id=WALK)


def test_duplicate_idempotence_changed_duplicate_and_out_of_order_are_rejected():
    t = tracker()
    f = frame(0, LIGHT)
    t.observe(f)
    initial = deepcopy(t.snapshot())
    assert t.observe(f) == [] and t.snapshot() == initial
    with pytest.raises(ValueError, match="changed contents"):
        t.observe(replace(f, at=f.at + .001))
    assert t.snapshot() == initial
    t.observe(frame(2))
    with pytest.raises(ValueError, match="out-of-order"):
        t.observe(frame(1))


def test_replay_hashes_evidence_and_keeps_source_hp_out_of_accounting(tmp_path):
    import hashlib
    import json
    from dataclasses import asdict
    from scripts.replay_scope_tracker import replay

    evidence = tmp_path / "fixture.txt"
    evidence.write_bytes(b"synthetic evidence only")
    doc = registry_document()
    doc["evidence_files"]["fixture"]["sha256"] = hashlib.sha256(evidence.read_bytes()).hexdigest()
    source = tmp_path / "source.jsonl"
    source.write_text("\n".join(json.dumps(asdict(f)) for f in (frame(0, WALK), frame(1))) + "\n", encoding="utf-8")
    before = source.read_bytes()
    result = replay(source, ScopeRegistry(doc), tmp_path / "out", root=tmp_path,
                    configuration_id=doc["configuration_id"])
    assert source.read_bytes() == before
    assert result["counts"]["resolved"] == 1 and not result["terminal_proof"]
    assert result["consumed_prefix_sha256"] == hashlib.sha256(before).hexdigest()
    evidence.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA mismatch"):
        replay(source, ScopeRegistry(doc), tmp_path / "bad", root=tmp_path,
               configuration_id=doc["configuration_id"])
    assert not (tmp_path / "bad").exists()


def test_native_adapter_ignores_hp_and_stops_before_death_instead_of_guessing_new_life(tmp_path):
    import json
    from scripts.replay_scope_tracker import native_predeath_frame, replay

    def raw(i):
        return dict(sample_id=f"native:{i}", episode_id="native:round1", sampled_at=10 + i * .05,
            self_identity=11, enemy_identity=22, valid=True, external_gap=False,
            self_hp=100, enemy_hp=100, self_animation_clock=dict(observed=True, status="observed",
                internal_id=IDLE, elapsed_s=.1, duration_s=3., speed=1., animation_a=IDLE,
                animation_b=IDLE, animation_a_observed=True, sampled_at=10 + i * .05),
            enemy_animation_clock=dict(observed=True, status="observed", internal_id=IDLE,
                elapsed_s=.1, duration_s=3., speed=1., animation_a=IDLE,
                animation_b=IDLE, animation_a_observed=True, sampled_at=10 + i * .05))
    initial = raw(0)
    changed_hp = deepcopy(initial)
    changed_hp["self_hp"], changed_hp["enemy_hp"] = 0, 99999
    assert native_predeath_frame(initial, 0) == native_predeath_frame(changed_hp, 0)
    rows = [dict(event="episode_baseline", frame=initial),
        dict(event="transition", before=initial, after=raw(1), dead_latched=[False, False]),
        dict(event="transition", before=raw(1), after=raw(2), dead_latched=[True, False])]
    source = tmp_path / "native.jsonl"
    source.write_text("\n".join(json.dumps(row) for row in rows) + "\nUNREAD MALFORMED TAIL\n", encoding="utf-8")
    doc = registry_document()
    doc["entries"], doc["evidence_files"] = [], {}
    result = replay(source, ScopeRegistry(doc), tmp_path / "out", root=tmp_path,
                    configuration_id=doc["configuration_id"], format="predeath_transitions")
    assert result["frames"] == 2 and result["source_lines_read"] == 3
    assert not result["source_fully_consumed"] and "before_first" in result["stop"]
