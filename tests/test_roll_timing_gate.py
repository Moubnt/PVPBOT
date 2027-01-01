"""Pure frame-time Roll gate: source clocks only, no device or environment."""
from __future__ import annotations

import copy
import json
import sys
from types import SimpleNamespace

import pytest

from pvpbot2.frame_data import FrameData
from pvpbot2.roll_timing_gate import (CLAWS_OF_NIGHT_REMOTE_BULLET_CANDIDATE_ANIMATION_IDS,
                                      GUARDED_ROLL_TRANSITION_VERSION,
                                      RemoteBulletGate, RollTimingConfig, evaluate_roll_timing)


NOW = 100.02


def slot(animation_id, phase, *, stamp=100., duration=3., speed=1., observed=True, valid=True):
    return {
        "valid": valid, "sample_ended": stamp, "animation_clock_observed": observed,
        "animation_internal_id": animation_id, "animation_elapsed_seconds": phase,
        "animation_duration_seconds": duration, "animation_speed": speed,
        "animation_clock_status": "observed", "read_errors": {},
    }


def source(own, enemy, *, external_gap=False):
    return {"read_ended": NOW, "external_gap": external_gap, "slots": [own, enemy]}


@pytest.fixture(scope="module")
def frames():
    return FrameData.load()


def test_real_idle_and_roll_family_open_single_future_attack_with_json_safe_proof(frames):
    proof = evaluate_roll_timing(frames, source(slot(10000000, .1), slot(27032000, .2, duration=1.8)), NOW, None)
    assert proof["allowed"]
    assert proof["reason"] == "predicted_mandatory_iframe_covers_uncovered_enemy_attack_segment"
    assert proof["self_dodge_cancel"]["selection"] == "regular"
    assert proof["roll_family_mandatory_iframe_intersection"] == [{"start_seconds": 0., "end_seconds": 13 / 30}]
    assert proof["predicted_roll_onset_bounds"]["earliest_at"] == pytest.approx(NOW + .04)
    assert proof["predicted_roll_onset_bounds"]["latest_at"] == pytest.approx(NOW + .11)
    target = proof["target_attack_windows"][0]
    assert target["remaining_start_at"] == pytest.approx(100.23333333333333)
    assert target["eligible_target"]
    json.dumps(proof, allow_nan=False)


def test_real_roll_uses_its_point7_dodge_cancel_instead_of_an_universal_hitstun_ban(frames):
    proof = evaluate_roll_timing(frames, source(slot(27110, .1, duration=2.), slot(27032000, .2, duration=1.8)), NOW)
    cancel = proof["self_dodge_cancel"]
    assert cancel["start_seconds"] == pytest.approx(.7)
    assert cancel["start_at"] == pytest.approx(100.6)
    assert proof["predicted_roll_onset_bounds"] == {
        "earliest_at": pytest.approx(100.6), "latest_at": pytest.approx(100.65),
        "from_input_delay_bounds_s": [.04, .11], "from_cancel_open_delay_bounds_s": [0., .05],
    }
    assert not proof["allowed"]
    assert proof["reason"] == "predicted_mandatory_iframe_does_not_cover_remaining_enemy_attack_segments"


def test_real_future_and_expired_enemy_windows_close_with_distinct_reasons(frames):
    future = evaluate_roll_timing(frames, source(slot(10000000, .1), slot(27032000, 0., duration=1.8)), NOW)
    expired = evaluate_roll_timing(frames, source(slot(10000000, .1), slot(27032000, .6, duration=1.8)), NOW)
    assert not future["allowed"] and future["reason"] == "predicted_mandatory_iframe_does_not_cover_remaining_enemy_attack_segments"
    assert not expired["allowed"] and expired["reason"] == "enemy_attack_windows_expired"


@pytest.mark.parametrize("animation_id, reason", [
    (10020010, "self_cancel_track_unknown"),
    (10020110, "self_cancel_track_unknown"),
    (10020210, "self_cancel_track_unknown"),
    (10022100, "self_dodge_cancel_window_unavailable"),
])
def test_unmapped_locomotion_never_silently_becomes_zero_cancel_delay(frames, animation_id, reason):
    proof = evaluate_roll_timing(frames, source(slot(animation_id, .1), slot(27032000, .2, duration=1.8)), NOW)
    assert not proof["allowed"] and proof["reason"] == reason
    assert proof["self_dodge_cancel"] is None


def test_explicit_evidenced_locomotion_fallback_is_narrow_and_uses_its_own_latency_bounds(frames):
    digest = "a" * 64
    proof = evaluate_roll_timing(frames, source(slot(10020210, .1), slot(27032000, .2, duration=1.8)), NOW,
                                 {"locomotion_dodge_fallbacks": ({"animation_id": 10020210,
                                                                   "evidence_sha256": digest,
                                                                   "standing_latency_bounds_s": (.04, .11)},)})
    assert proof["allowed"]
    assert proof["self_timing_source"] == "explicit_locomotion_fallback"
    assert proof["self_dodge_cancel"]["evidence_sha256"] == digest
    assert proof["predicted_roll_onset_bounds"] == {
        "earliest_at": pytest.approx(NOW + .04), "latest_at": pytest.approx(NOW + .11),
        "from_explicit_locomotion_fallback_standing_latency_bounds_s": [.04, .11],
    }
    unmatched = evaluate_roll_timing(frames, source(slot(10020110, .1), slot(27032000, .2, duration=1.8)), NOW,
                                     {"locomotion_dodge_fallbacks": ({"animation_id": 10020210,
                                                                       "evidence_sha256": digest,
                                                                       "standing_latency_bounds_s": (.04, .11)},)})
    assert not unmatched["allowed"] and unmatched["reason"] == "self_cancel_track_unknown"


def test_public_json_config_lists_round_trip_and_normalize_to_immutable_tuples():
    public = json.loads(json.dumps({
        "roll_animation_ids": [27110, 27111, 27112, 27113],
        "locomotion_dodge_fallbacks": [{
            "animation_id": 10020210, "evidence_sha256": "b" * 64,
            "standing_latency_bounds_s": [.04, .11],
        }],
    }))
    config = RollTimingConfig(**public)
    assert config.roll_animation_ids == (27110, 27111, 27112, 27113)
    assert isinstance(config.roll_animation_ids, tuple)
    assert isinstance(config.locomotion_dodge_fallbacks, tuple)
    assert config.locomotion_dodge_fallbacks[0].standing_latency_bounds_s == (.04, .11)


def fake_description(*, attacks=(), bullets=(), iframes=(), cancels=(), attacks_known=True, iframes_known=True,
                     cancels_known=True, table_id="fake"):
    return {"animation_known": True, "table_id": table_id, "attacks_known": attacks_known,
            "iframes_known": iframes_known, "cancels_known": cancels_known,
            "attack_windows": [{"kind": "Attack", "start_seconds": start, "end_seconds": end} for start, end in attacks],
            "bullet_spawn_windows": [{"kind": "Bullet", "start_seconds": start, "end_seconds": end}
                                    for start, end in bullets],
            "iframes": [{"start_seconds": start, "end_seconds": end, "optional": optional}
                        for start, end, optional in iframes],
            "cancels": list(cancels)}


def dodge_cancel(start=0., end=2., *, regular=True):
    return {"kind": "Dodge", "regular": ({"start_seconds": start, "end_seconds": end} if regular else None),
            "light_equip_load": None}


class FakeFrames:
    def __init__(self, entries):
        self.entries = entries
        self.version = "test"
        self.manifest = {"catalog": {"sha256": "test"}}

    def describe(self, animation_id, phase):
        desc = copy.deepcopy(self.entries[animation_id])
        if phase is not None:
            for bullet in desc.get("bullet_spawn_windows", []):
                bullet["active_now"] = bullet["start_seconds"] <= phase < bullet["end_seconds"]
        return desc


def fake_frames(*, attacks=((.2, .4),), bullets=(), own_iframes=(), cancel=(0., 2.), enemy_id=2):
    roll = fake_description(iframes=((0., .4, False), (.4, .5, True)), table_id="roll")
    return FakeFrames({
        1: fake_description(iframes=own_iframes, cancels=(dodge_cancel(*cancel),), table_id="self"),
        enemy_id: fake_description(attacks=attacks, bullets=bullets, iframes_known=False, cancels=(), table_id="enemy"),
        27110: roll, 27111: roll, 27112: roll, 27113: roll,
    })


def test_each_attack_segment_is_independent_and_one_covered_segment_opens():
    frames = fake_frames(attacks=((.2, .4), (.8, .9)))
    proof = evaluate_roll_timing(frames, source(slot(1, 0.), slot(2, 0.)), NOW,
                                 {"input_delay_bounds_s": (.1, .1)})
    assert proof["allowed"]
    assert [window["eligible_target"] for window in proof["target_attack_windows"]] == [True, False]


def test_current_active_mandatory_iframe_blocks_redundant_target_but_not_all_animation_forever():
    frames = fake_frames(attacks=((.12, .28),), own_iframes=((0., .4, False),))
    proof = evaluate_roll_timing(frames, source(slot(1, .1), slot(2, 0.)), NOW,
                                 {"input_delay_bounds_s": (.1, .1)})
    assert not proof["allowed"]
    assert proof["reason"] == "current_mandatory_iframe_already_covers_remaining_enemy_attack_segments"
    assert proof["current_mandatory_iframe_bounds"]


def test_cross_slot_timestamps_and_speed_are_converted_per_slot_not_as_one_clock():
    frames = fake_frames(attacks=((.2, .4),))
    fast_enemy = slot(2, 0., stamp=99.98, speed=2.)
    proof = evaluate_roll_timing(frames, source(slot(1, 0., stamp=100.), fast_enemy), NOW,
                                 {"input_delay_bounds_s": (.04, .04)})
    assert proof["allowed"]
    target = proof["target_attack_windows"][0]
    assert target["start_at"] == pytest.approx(100.08)
    assert target["end_at"] == pytest.approx(100.18)
    assert proof["self_clock"]["sample_ended"] == 100.
    assert proof["enemy_clock"]["sample_ended"] == 99.98


@pytest.mark.parametrize("mutate, reason", [
    (lambda row: row.update(external_gap=True), "source_gap_or_unknown"),
    (lambda row: row.update(slots=[row["slots"][0]]), "source_requires_exact_self_enemy_slots"),
    (lambda row: row["slots"][0].update(animation_clock_observed=False), "self_clock_not_observed"),
    (lambda row: row["slots"][1].update(animation_speed=0.), "enemy_clock_time_or_speed_invalid"),
])
def test_source_quality_and_cross_slot_clock_failures_close_without_synthetic_safe_state(frames, mutate, reason):
    row = source(slot(10000000, .1), slot(27032000, .2, duration=1.8))
    mutate(row)
    proof = evaluate_roll_timing(frames, row, NOW)
    assert not proof["allowed"] and proof["reason"] == reason


def test_unknown_enemy_attack_track_and_boundary_coverage_have_explicit_outcomes():
    unknown = fake_frames()
    unknown.entries[2]["attacks_known"] = False
    proof = evaluate_roll_timing(unknown, source(slot(1, 0.), slot(2, 0.)), NOW,
                                 {"input_delay_bounds_s": (.1, .1)})
    assert not proof["allowed"] and proof["reason"] == "enemy_attack_windows_track_unknown"

    # Exact interval boundaries count as complete half-open coverage: attack
    # end equals iframe end, so no active attack instant is left uncovered.
    boundary = fake_frames(attacks=((.12, .52),))
    proof = evaluate_roll_timing(boundary, source(slot(1, 0.), slot(2, 0.)), NOW,
                                 {"input_delay_bounds_s": (.1, .1)})
    assert proof["allowed"] and proof["target_attack_windows"][0]["eligible_target"]


def test_optional_roll_iframes_do_not_expand_common_guarantee():
    frames = fake_frames(attacks=((.53, .55),))
    # Prediction is .12-.52 only because optional .4-.5 is excluded; it cannot
    # cover this later segment under the common mandatory guarantee.
    proof = evaluate_roll_timing(frames, source(slot(1, 0.), slot(2, 0.)), NOW,
                                 {"input_delay_bounds_s": (.1, .1)})
    assert not proof["allowed"]
    assert not proof["target_bullet_windows"]


def test_default_bullet_uses_its_static_spawn_window_as_a_nearby_attack_proxy():
    frames = fake_frames(attacks=(), bullets=((.2, .4),))
    proof = evaluate_roll_timing(frames, source(slot(1, 0.), slot(2, 0.)), NOW,
                                 {"input_delay_bounds_s": (.1, .1)})
    assert proof["allowed"]
    assert proof["reason"] == "predicted_mandatory_iframe_covers_uncovered_enemy_bullet_proxy"
    target = proof["target_bullet_windows"]
    assert len(target) == 1
    assert target[0]["timing_semantics"] == "default_nearby_spawn_window_proxy"
    assert target[0]["end_seconds"] == pytest.approx(.4)
    assert "post_spawn_coverage_s" not in target[0]


def test_real_bullet_only_table_entry_uses_default_nearby_proxy_without_remote_extension(frames):
    # Shield of Night's a952_040000 has a static Bullet window but no Attack.
    proof = evaluate_roll_timing(frames, source(slot(10000000, .1), slot(952040000, .0, duration=2.)), NOW,
                                 {"input_delay_bounds_s": (.8, .8)})
    assert proof["allowed"]
    assert not proof["target_attack_windows"]
    target = proof["target_bullet_windows"]
    assert len(target) == 1
    assert target[0]["timing_semantics"] == "default_nearby_spawn_window_proxy"
    assert target[0]["end_seconds"] == pytest.approx(1.)
    assert "post_spawn_coverage_s" not in target[0]


def test_stateless_timing_gate_defers_configured_remote_bullets_to_receipt_gate():
    remote_id = CLAWS_OF_NIGHT_REMOTE_BULLET_CANDIDATE_ANIMATION_IDS[0]
    frames = fake_frames(attacks=(), bullets=((.2, .21),), enemy_id=remote_id)
    proof = evaluate_roll_timing(frames, source(slot(1, 0.), slot(remote_id, .0)), NOW,
                                 {"input_delay_bounds_s": (.1, .1),
                                  "remote_bullet_coverages": [{"animation_id": remote_id, "post_spawn_coverage_s": 1.}]})
    assert not proof["allowed"]
    assert proof["reason"] == "remote_bullet_requires_stateful_observed_spawn_gate"
    deferred = proof["deferred_remote_bullet_spawn_windows"]
    assert deferred[0]["timing_semantics"] == "requires_stateful_observed_spawn_gate"
    assert deferred[0]["post_spawn_coverage_s"] == pytest.approx(1.)


def test_remote_bullet_gate_opens_from_current_receipt_once_and_survives_animation_end():
    remote_id = CLAWS_OF_NIGHT_REMOTE_BULLET_CANDIDATE_ANIMATION_IDS[0]
    frames = fake_frames(attacks=(), bullets=((.2, .21),), enemy_id=remote_id)
    gate = RemoteBulletGate({"remote_bullet_coverages": [{"animation_id": remote_id, "post_spawn_coverage_s": 1.}]})
    first = gate.observe(frames, source(slot(1, .0, stamp=100.), slot(remote_id, .2, stamp=100.)), 100.02)
    assert first["allowed"]
    assert first["reason"] == "new_observed_remote_bullet_spawn_proxy"
    assert first["active_until_at"] == pytest.approx(101.)
    assert len(first["new_observed_spawn_events"]) == 1
    repeated = gate.observe(frames, source(slot(1, .0, stamp=100.01), slot(remote_id, .205, stamp=100.01)), 100.03)
    assert repeated["allowed"]
    assert repeated["reason"] == "prior_observed_remote_bullet_spawn_proxy_still_open"
    assert not repeated["new_observed_spawn_events"]
    assert repeated["active_until_at"] == pytest.approx(101.)
    after_animation = gate.observe(frames, source(slot(1, .0, stamp=100.5), slot(2, .0, stamp=100.5)), 100.52)
    assert after_animation["allowed"]
    assert after_animation["active_until_at"] == pytest.approx(101.)
    expired = gate.observe(frames, source(slot(1, .0, stamp=101.), slot(2, .0, stamp=101.)), 101.)
    assert not expired["allowed"]


def test_remote_bullet_gate_never_opens_for_future_static_window_and_rearms_on_new_instance():
    remote_id = CLAWS_OF_NIGHT_REMOTE_BULLET_CANDIDATE_ANIMATION_IDS[0]
    frames = fake_frames(attacks=(), bullets=((.2, .21),), enemy_id=remote_id)
    gate = RemoteBulletGate({"remote_bullet_coverages": [{"animation_id": remote_id, "post_spawn_coverage_s": 1.}]})
    future = gate.observe(frames, source(slot(1, .0, stamp=100.), slot(remote_id, .0, stamp=100.)), 100.02)
    assert not future["allowed"] and not future["new_observed_spawn_events"]
    observed = gate.observe(frames, source(slot(1, .0, stamp=100.2), slot(remote_id, .2, stamp=100.2)), 100.22)
    assert observed["allowed"] and len(observed["new_observed_spawn_events"]) == 1
    # A reliable identity transition makes the later same-ID receipt a new
    # animation instance, rather than extending every repeated sample.
    gate.observe(frames, source(slot(1, .0, stamp=101.3), slot(2, .0, stamp=101.3)), 101.32)
    again = gate.observe(frames, source(slot(1, .0, stamp=101.5), slot(remote_id, .2, stamp=101.5)), 101.52)
    assert again["allowed"] and len(again["new_observed_spawn_events"]) == 1
    assert again["active_until_at"] == pytest.approx(102.5)


def test_public_remote_bullet_config_round_trips_and_can_disable_the_default_exception_list():
    config = RollTimingConfig(**json.loads(json.dumps({"remote_bullet_coverages": [{
        "animation_id": 42, "post_spawn_coverage_s": 1.0,
    }]})))
    assert config.remote_bullet_coverages[0].animation_id == 42
    assert config.remote_bullet_coverages[0].post_spawn_coverage_s == 1.
    assert RollTimingConfig(remote_bullet_coverages=()).remote_bullet_coverages == ()


def test_claws_of_night_candidate_list_is_not_enabled_by_default_and_is_staticly_a_projectile_candidate(frames):
    assert RollTimingConfig().remote_bullet_coverages == ()
    for animation_id in CLAWS_OF_NIGHT_REMOTE_BULLET_CANDIDATE_ANIMATION_IDS:
        desc = frames.describe(animation_id, None)
        assert desc["weapon_ids"] == [22500000]
        assert desc["bullet_spawn_windows"]
        for window in desc["bullet_spawn_windows"]:
            profile = window["parameters"]
            assert profile["resolved"] and profile["initial_speed_min_mps"] > 0.


@pytest.mark.parametrize("kwargs", [
    {"input_delay_bounds_s": (.11, .04)},
    {"cancel_open_delay_bounds_s": (-.001, .01)},
    {"dodge_cancel_window": "unknown"},
    {"locomotion_dodge_fallbacks": ({"animation_id": 10020210, "evidence_sha256": "bad",
                                      "standing_latency_bounds_s": (.04, .11)},)},
])
def test_config_validation(kwargs):
    with pytest.raises(ValueError):
        RollTimingConfig(**kwargs)


@pytest.fixture
def guarded_source_stub(monkeypatch):
    """Isolate gate composition from the shared helper's separate proof tests."""
    calls = []
    evidence = {"version": GUARDED_ROLL_TRANSITION_VERSION, "actor_id": 123,
                "sequence": 67, "sampled_at": 100., "body_animation_id": 10020210,
                "guard_animation_id": 10019002}

    def helper(row, now, version):
        calls.append((row, now, version))
        return evidence

    monkeypatch.setitem(sys.modules, "pvpbot2.guarded_roll", SimpleNamespace(guarded_roll_source=helper))
    return calls, evidence


def test_guarded_transition_default_does_not_call_helper_or_change_old_onset(guarded_source_stub):
    calls, _ = guarded_source_stub
    proof = evaluate_roll_timing(fake_frames(), source(slot(1, 0.), slot(2, 0.)), NOW)
    assert proof["allowed"]
    assert not calls
    assert proof["guarded_roll_source"] is None
    assert proof["guarded_roll_onset_bounds_s"] is None
    assert proof["predicted_roll_onset_bounds"]["latest_at"] == pytest.approx(NOW + .11)


def test_guarded_transition_uses_provisional_bounds_and_closes_too_early_attack(guarded_source_stub):
    calls, evidence = guarded_source_stub
    row = source(slot(1, 0.), slot(2, 0.))
    proof = evaluate_roll_timing(fake_frames(), row, NOW,
                                 {"guarded_roll_transition_version": GUARDED_ROLL_TRANSITION_VERSION})
    assert calls == [(row, NOW, GUARDED_ROLL_TRANSITION_VERSION)]
    assert not proof["allowed"]
    assert proof["reason"] == "predicted_mandatory_iframe_does_not_cover_remaining_enemy_attack_segments"
    assert proof["guarded_roll_source"] == evidence
    assert proof["guarded_roll_onset_bounds_s"] == [.14, .28]
    assert proof["predicted_roll_onset_bounds"]["earliest_at"] == pytest.approx(NOW + .14)
    assert proof["predicted_roll_onset_bounds"]["latest_at"] == pytest.approx(NOW + .28)
    assert proof["predicted_roll_onset_bounds"]["from_guarded_roll_onset_bounds_s"] == [.14, .28]
    json.dumps(proof, allow_nan=False)


def test_guarded_transition_can_cover_later_attack_and_keeps_later_cancel_constraint(guarded_source_stub):
    config = {"guarded_roll_transition_version": GUARDED_ROLL_TRANSITION_VERSION}
    proof = evaluate_roll_timing(fake_frames(attacks=((.31, .4),)),
                                 source(slot(1, 0.), slot(2, 0.)), NOW, config)
    assert proof["allowed"]
    later = evaluate_roll_timing(fake_frames(attacks=((.41, .5),), cancel=(.35, 2.)),
                                 source(slot(1, 0.), slot(2, 0.)), NOW, config)
    assert later["allowed"]
    assert later["predicted_roll_onset_bounds"]["earliest_at"] == pytest.approx(100.35)
    assert later["predicted_roll_onset_bounds"]["latest_at"] == pytest.approx(100.40)
    expired = evaluate_roll_timing(fake_frames(cancel=(0., .29)),
                                   source(slot(1, 0.), slot(2, 0.)), NOW, config)
    assert not expired["allowed"]
    assert expired["reason"] == "self_dodge_cancel_ends_before_latest_predicted_onset"


def test_guarded_transition_not_lost_in_locomotion_fallback_and_cannot_bypass_unknown_cancel(guarded_source_stub):
    frames = fake_frames()
    frames.entries[1]["cancels_known"] = False
    config = {"guarded_roll_transition_version": GUARDED_ROLL_TRANSITION_VERSION,
              "locomotion_dodge_fallbacks": [{"animation_id": 1, "evidence_sha256": "a" * 64,
                                               "standing_latency_bounds_s": [.04, .11]}]}
    proof = evaluate_roll_timing(frames, source(slot(1, 0.), slot(2, 0.)), NOW, config)
    assert proof["self_timing_source"] == "explicit_locomotion_fallback"
    assert not proof["allowed"]
    assert proof["predicted_roll_onset_bounds"]["earliest_at"] == pytest.approx(NOW + .14)
    assert proof["predicted_roll_onset_bounds"]["latest_at"] == pytest.approx(NOW + .28)
    config["locomotion_dodge_fallbacks"] = []
    unknown = evaluate_roll_timing(frames, source(slot(1, 0.), slot(2, 0.)), NOW, config)
    assert not unknown["allowed"] and unknown["reason"] == "self_cancel_track_unknown"


def test_guarded_transition_unmatched_source_keeps_normal_timing(monkeypatch):
    monkeypatch.setitem(sys.modules, "pvpbot2.guarded_roll",
                        SimpleNamespace(guarded_roll_source=lambda *args: None))
    proof = evaluate_roll_timing(fake_frames(), source(slot(1, 0.), slot(2, 0.)), NOW,
                                 {"guarded_roll_transition_version": GUARDED_ROLL_TRANSITION_VERSION})
    assert proof["allowed"] and proof["guarded_roll_source"] is None
    assert proof["predicted_roll_onset_bounds"]["latest_at"] == pytest.approx(NOW + .11)


def test_guarded_transition_helper_version_mismatch_fails_closed(guarded_source_stub):
    _, evidence = guarded_source_stub
    evidence["version"] = "unverified_future_version"
    proof = evaluate_roll_timing(fake_frames(), source(slot(1, 0.), slot(2, 0.)), NOW,
                                 {"guarded_roll_transition_version": GUARDED_ROLL_TRANSITION_VERSION})
    assert not proof["allowed"]
    assert proof["reason"] == "guarded_roll_source_version_mismatch"
    assert proof["predicted_roll_onset_bounds"] is None


@pytest.mark.parametrize("kwargs", [
    {"guarded_roll_transition_version": "unknown"},
    {"guarded_roll_transition_version": True},
    {"guarded_roll_onset_bounds_s": [.28, .14]},
    {"guarded_roll_onset_bounds_s": [-.1, .28]},
    {"guarded_roll_onset_bounds_s": [0., .28]},
    {"guarded_roll_onset_bounds_s": [.14, float("nan")]},
    {"guarded_roll_onset_bounds_s": [.14, float("inf")]},
    {"guarded_roll_onset_bounds_s": [.14]},
])
def test_guarded_transition_configuration_rejects_unknown_version_and_invalid_bounds(kwargs):
    with pytest.raises(ValueError):
        RollTimingConfig(**kwargs)


def test_guarded_transition_public_json_config_roundtrip():
    config = RollTimingConfig(**json.loads(json.dumps({
        "guarded_roll_transition_version": GUARDED_ROLL_TRANSITION_VERSION,
        "guarded_roll_onset_bounds_s": [.14, .28],
    })))
    assert config.guarded_roll_transition_version == GUARDED_ROLL_TRANSITION_VERSION
    assert config.guarded_roll_onset_bounds_s == (.14, .28)
