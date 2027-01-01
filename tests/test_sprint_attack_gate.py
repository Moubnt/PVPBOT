import pytest

from pvpbot2.sprint_attack_gate import capture_sprint_attack_gate, conditional_sprint_attack_blocked


def row(animation_id=10020210, *, at=10.0, valid=True, observed=True, mode="combat", gap=False):
    return {"mode": mode, "external_gap": gap, "read_ended": at,
            "slots": [{"valid": valid, "sample_ended": at, "animation_internal_id": animation_id,
                       "animation_clock_observed": observed, "animation_elapsed_seconds": .2,
                       "animation_duration_seconds": 1., "read_errors": {}}]}


@pytest.mark.parametrize(("keys", "direction", "blocked"), [
    (("w", "space"), 1, False), (("w", "a", "space"), 5, True), (("w", "d", "space"), 8, True),
    (("a", "space"), 2, True), (("s", "space"), 3, True), (("d", "space"), 4, True),
    (("space",), 0, True), ((), 0, True),
])
def test_reviewed_running_body_allows_only_actual_w(keys, direction, blocked):
    proof = capture_sprint_attack_gate(row(), now=10.05, held_keys=keys)
    assert proof["observedrunning"] and proof["currentdirection"] == direction
    assert proof["attackblocked"] is blocked


@pytest.mark.parametrize("animation_id", (27032000, 27032010, 27032200, 5000, 27110, 10026250, 10027010, 10300000))
def test_attack_hurt_roll_stumble_backstep_crouch_with_Space_are_not_sprint_inference(animation_id):
    proof = capture_sprint_attack_gate(row(animation_id), now=10.01, held_keys=("s", "space"))
    assert not proof["observedrunning"] and not proof["attackblocked"]
    assert proof["diagnostic"] == "reliable_nonreviewed_animation_unaffected"
    assert not conditional_sprint_attack_blocked(proof, 5, 1)


def test_source_freshness_and_validity_are_explicit_unknown_diagnostics():
    for changed in (row(at=9.8), row(valid=False), row(observed=False), row(gap=True), row(mode="reset")):
        proof = capture_sprint_attack_gate(changed, now=10.0, held_keys=("s", "space"))
        assert not proof["observedrunning"] and not proof["attackblocked"]
        assert proof["diagnostic"] == "source_unreliable_or_unknown_no_running_inference"


def test_space_release_does_not_erase_a_reliably_observed_running_body():
    proof = capture_sprint_attack_gate(row(), now=10.01, held_keys=("s",))
    assert proof["observedrunning"] and proof["currentdirection"] == 3 and proof["attackblocked"]
    assert "space" not in proof["held_keys"]


def test_known_reviewed_f02_counterpart_carries_explicit_origin():
    proof = capture_sprint_attack_gate(row(2020210), now=10.01, held_keys=("w", "a"))
    assert proof["observedrunning"] and proof["attackblocked"]
    assert "f02" in proof["IDsorigin"]["origin"]


@pytest.mark.parametrize("animation_id", (10000000, 10020010, 10020110, 10020111, 10020113, 10020200,
                                         2000000, 2020010, 2020110, 2020113, 2020200))
def test_ground_locomotion_held_Space_blocks_diagonal_before_running_body(animation_id):
    proof = capture_sprint_attack_gate(row(animation_id), now=10.01, held_keys=("w", "a", "space"))
    assert not proof["observedrunning"]
    assert proof["observedlocomotion"] and proof["observedsprintheld"] and proof["sprintintentobserved"]
    assert proof["attackblocked"]
    assert conditional_sprint_attack_blocked(proof, 5, 0)
    assert conditional_sprint_attack_blocked(proof, 8, 2)  # release does not erase the already observed intent
    assert not conditional_sprint_attack_blocked(proof, 1, 2)


def test_walking_without_Space_only_same_step_Hold_introduces_attack_constraint():
    proof = capture_sprint_attack_gate(row(10020110), now=10.01, held_keys=("w", "a"))
    assert proof["observedlocomotion"] and not proof["observedrunning"] and not proof["attackblocked"]
    assert not conditional_sprint_attack_blocked(proof, 5, 0)
    assert not conditional_sprint_attack_blocked(proof, 8, 2)
    assert conditional_sprint_attack_blocked(proof, 5, 1)
    assert conditional_sprint_attack_blocked(proof, 8, 1)
    assert not conditional_sprint_attack_blocked(proof, 1, 1)


def test_current_W_running_but_sampled_diagonal_attack_is_blocked_even_with_Release():
    proof = capture_sprint_attack_gate(row(), now=10.01, held_keys=("w",))
    assert not proof["attackblocked"] and proof["observedrunning"]
    for sprint in range(3):
        assert conditional_sprint_attack_blocked(proof, 5, sprint)
        assert conditional_sprint_attack_blocked(proof, 8, sprint)
        assert not conditional_sprint_attack_blocked(proof, 1, sprint)


def test_unknown_clock_or_explicit_read_failure_cannot_establish_locomotion_intent():
    for changes in ({"animation_elapsed_seconds": None}, {"animation_duration_seconds": 0},
                    {"animation_internal_id_observed": False}, {"read_errors": {"animation_internal_id": "failed"}}):
        source = row(10020110)
        source["slots"][0].update(changes)
        proof = capture_sprint_attack_gate(source, now=10.01, held_keys=("w", "a", "space"))
        assert not proof["observedlocomotion"] and not proof["sprintintentobserved"]
        assert not conditional_sprint_attack_blocked(proof, 5, 1)


def test_unversioned_old_proof_cannot_silently_skip_new_same_step_rule():
    with pytest.raises(ValueError, match="known versioned sprint attack proof required"):
        conditional_sprint_attack_blocked({"observedrunning": False}, 5, 1)


@pytest.mark.parametrize("held", ((), ("space",)))
def test_reviewed_f10_standing_with_no_WASD_exempts_only_sampled_direction_None(held):
    proof = capture_sprint_attack_gate(row(10000000), now=10.01, held_keys=held)
    assert proof["observedstandingneutral"] and not proof["observedrunning"]
    assert not proof["requires_w_at_source"] and not proof["attackblocked"]
    for sprint in range(3):
        assert not conditional_sprint_attack_blocked(proof, 0, sprint)
        assert not conditional_sprint_attack_blocked(proof, 1, sprint)
        for direction in (2, 3, 4, 5, 6, 7, 8):
            assert conditional_sprint_attack_blocked(proof, direction, sprint) == bool(held or sprint == 1)


@pytest.mark.parametrize("animation_id", (2000000, 10020110, 10020210, 2020210))
def test_neutral_standing_exception_does_not_generalize_to_f02_walk_or_real_running(animation_id):
    proof = capture_sprint_attack_gate(row(animation_id), now=10.01, held_keys=("space",))
    assert not proof["observedstandingneutral"] and proof["attackblocked"]
    assert conditional_sprint_attack_blocked(proof, 0, 0)
    assert conditional_sprint_attack_blocked(proof, 0, 1)


def test_neutral_standing_requires_known_held_keys_and_no_movement_or_source_failure():
    for held in (None, ("w",), ("a", "space"), ("w", "s", "space")):
        proof = capture_sprint_attack_gate(row(10000000), now=10.01, held_keys=held)
        assert not proof["observedstandingneutral"]
    for source in (row(10000000, valid=False), row(10000000, observed=False), row(10000000, at=9.8)):
        assert not capture_sprint_attack_gate(source, now=10., held_keys=("space",))["observedstandingneutral"]


def test_frozen_11_space_keep_and_one_directionless_Hold_requests_retain_ordinary_Light():
    import hashlib
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    evidence_path = root / "runs/analysis/symmetric_combat_001/wonly_standing_neutral_fix_001/frozen_standing_light_evidence.json"
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    source = root / "runs/analysis/symmetric_combat_001/animation_combat_light_mapping_audit_001/requests.json"
    assert evidence["source"]["sha256"] == "7cc45c0766001c0bda6c3906db543f27202047c63a358f707beb9f155e6b1b32"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == evidence["source"]["sha256"]
    assert [len(group["records"]) for group in evidence["groups"]] == [11, 1]
    for group in evidence["groups"]:
        for request in group["records"]:
            assert request["source_id"] == 10000000 and request["confirmed_target"] == 27032000
            confirmation = request["confirmation"]
            assert request["confirmed"] and confirmation["event"] == "tactic_confirmed"
            assert confirmation["status"] == "confirmed" and confirmation["source_clock_reliable"]
            assert request["unique_physical_press"] and not request["interval_contains_external_gap"]
            clock = confirmation["source_clock"]
            source_row = row(10000000, at=clock["sample_ended"])
            source_row["slots"][0].update(animation_elapsed_seconds=clock["elapsed_s"],
                                          animation_duration_seconds=clock["duration_s"])
            proof = capture_sprint_attack_gate(source_row, now=request["source_at"], held_keys=request["source_held"])
            assert proof["observedstandingneutral"] and not proof["attackblocked"]
            direction, sprint, tactic = request["sampled_action"]
            assert tactic == 2 and not conditional_sprint_attack_blocked(proof, direction, sprint)
