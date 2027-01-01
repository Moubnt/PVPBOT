"""The opt-in buffered Roll request cost is based only on the exact s_t proof."""
from copy import deepcopy
from pathlib import Path

import pytest

from pvpbot2.rolling_roll_request_cost import (cancelled, capture_source, preference_proof,
                                               validate_scope)
from pvpbot2.trajectory import CombatFrame, RewardConfig, SampledAction, TrajectoryError, TrajectoryRecorder


def row(*, identity=27110, elapsed=.05, duration=.7, now=1., **changes):
    slot = dict(valid=True, sample_ended=now, animation_clock_observed=True,
                animation_internal_id=identity, animation_elapsed_seconds=elapsed,
                animation_duration_seconds=duration, animation_speed=1.,
                animation_a=identity, animation_b=identity, read_errors={})
    result = dict(read_ended=now, mode="combat", external_gap=False,
                  input=dict(enabled=True, held=[], pending={}), slots=[slot, deepcopy(slot)])
    result.update(changes)
    return result


def proof(raw=None, *, action=(0, 0, 1), coefficient=.005):
    raw = row() if raw is None else raw
    return preference_proof(capture_source(raw, sample_id="r:0", control_available=True),
                            action_id="a", from_sample_id="r:0", sampled_at=1.001,
                            sampled_action=action, coefficient=coefficient)


class CompleteAttackFrames:
    version = "fixture-attack-windows"
    manifest = {"catalog": {"sha256": "fixture-catalog"}}

    def __init__(self, windows, iframes=None, *, iframes_known=True):
        self.windows = windows
        self.iframes = ([dict(start_seconds=0., end_seconds=.4, optional=False)]
                        if iframes is None else iframes)
        self.iframes_known = iframes_known

    def describe(self, animation_id, _):
        return dict(animation_known=True, attacks_known=True, table_id=f"fixture:{animation_id}",
                    attack_windows=deepcopy(self.windows), attack_overflow=False,
                    attack_windows_truncated=False, truncated=False,
                    iframes_known=self.iframes_known, iframes=deepcopy(self.iframes),
                    iframe_overflow=False, iframe_windows_truncated=False)


def ended_proof(raw=None, *, action=(0, 0, 1), windows=None):
    raw = row() if raw is None else raw
    windows = [dict(kind="Attack", start_seconds=.1, end_seconds=.2)] if windows is None else windows
    return preference_proof(capture_source(raw, sample_id="r:0", control_available=True),
                            action_id="a", from_sample_id="r:0", sampled_at=1.001,
                            sampled_action=action, coefficient=.005,
                            scope="ended_current_attack_windows",
                            frames=CompleteAttackFrames(windows))


def iframe_proof(raw=None, *, action=(0, 0, 1), windows=None, iframes=None,
                 iframes_known=True):
    raw = row() if raw is None else raw
    windows = [dict(kind="Attack", start_seconds=.1, end_seconds=.3)] if windows is None else windows
    return preference_proof(capture_source(raw, sample_id="r:0", control_available=True),
                            action_id="a", from_sample_id="r:0", sampled_at=1.001,
                            sampled_action=action, coefficient=.005,
                            scope="current_iframe_covers_attack",
                            frames=CompleteAttackFrames(windows, iframes, iframes_known=iframes_known))


def frames():
    before = CombatFrame("r:0", "r", 1., 100, 100, 100, 100)
    after = CombatFrame("r:1", "r", 1.05, 90, 100, 100, 100)
    action = SampledAction("a", "r:0", 1.001, (0, 0, 1), -.7, (True,) * 16, "v")
    return before, after, action


def action(before, tactic=1):
    return SampledAction("a", before.sample_id, before.sampled_at + .001,
                         (0, 0, tactic), -.7, (True,) * 16, "v")


def recorder():
    before, _, _ = frames()
    result = TrajectoryRecorder(reward=RewardConfig(rolling_roll_request_cost=.005))
    result.begin_episode(before, policy_version="v")
    return result


def test_exact_source_roll_is_charged_when_following_frame_is_idle():
    source = row(identity=27110, elapsed=.05)
    following = row(identity=10000000, elapsed=.1)
    charged = proof(source)
    assert charged["cost"] == .005 and charged["self_internal_id"] == 27110
    assert proof(following)["cost"] == 0


@pytest.mark.parametrize("change", [
    lambda value: value["slots"][0].update(animation_clock_observed=False),
    lambda value: value["slots"][0].update(animation_elapsed_seconds=.7),
    lambda value: value["slots"][0].update(animation_internal_id=10000000),
])
def test_unknown_ended_or_nonroll_source_is_not_charged(change):
    source = row(); change(source)
    actual = proof(source)
    assert actual["cost"] == 0 and not actual["eligible"]


def test_none_is_not_charged_even_while_the_self_roll_clock_is_live():
    actual = proof(action=(0, 0, 0))
    assert actual["reason"] == "not_roll_request" and actual["cost"] == 0


def test_normal_none_proof_round_trips_through_the_ledger():
    before, after, _ = frames()
    none = action(before, 0)
    source = capture_source(row(), sample_id=before.sample_id, control_available=True)
    normal_none = preference_proof(source, action_id=none.action_id, from_sample_id=none.from_sample_id,
                                   sampled_at=none.sampled_at, sampled_action=none.sampled_action,
                                   coefficient=.005)
    ledger = recorder()
    transition = ledger.record(none, after, rolling_roll_request_cost_proof=normal_none)
    assert transition.rolling_roll_request_cost_applied == 0
    assert transition.rolling_roll_request_cost_proof["source"] == source


@pytest.mark.parametrize("change", [
    lambda value: value["slots"][0].update(animation_clock_observed=False),
    lambda value: value["slots"][0].update(animation_elapsed_seconds=.7),
    lambda value: value["slots"][0].update(animation_internal_id=10000000),
    lambda value: value.update(external_gap=True),
    lambda value: value["input"].update(enabled=False),
    lambda value: value.update(slots=[value["slots"][0]]),
])
def test_every_enabled_roll_skip_proof_round_trips_through_the_ledger(change):
    before, after, sampled = frames()
    source_row = row(); change(source_row)
    skipped = proof(source_row)
    ledger = recorder()
    transition = ledger.record(sampled, after, rolling_roll_request_cost_proof=skipped)
    assert not skipped["eligible"]
    assert transition.rolling_roll_request_cost_applied == 0


def test_a_b_disagreement_is_audited_but_cannot_replace_reliable_internal_clock_truth():
    source = row(); source["slots"][0].update(animation_a=10000000, animation_b=99999999)
    actual = proof(source)
    assert actual["cost"] == .005 and not actual["a_b_used_for_membership"]


def test_cancelled_sample_costs_nothing_and_same_action_cannot_be_recorded_twice():
    before, after, action = frames(); ledger = recorder()
    with pytest.raises(ValueError, match="rolling Roll proof"):
        ledger.record(action, after, rolling_roll_request_cost_proof=cancelled(proof()))
    transition = ledger.record(action, after, rolling_roll_request_cost_proof=cancelled(proof()),
                               rolling_roll_request_cost_cancelled_by_notice=True)
    assert transition.rolling_roll_request_cost_applied == 0 and transition.reward == -.1
    with pytest.raises(TrajectoryError, match="already recorded"):
        ledger.record(action, after, rolling_roll_request_cost_proof=cancelled(proof()),
                      rolling_roll_request_cost_cancelled_by_notice=True)


def test_default_zero_keeps_existing_reward_and_needs_no_proof():
    before, after, action = frames()
    ledger = TrajectoryRecorder(reward=RewardConfig())
    ledger.begin_episode(before, policy_version="v")
    transition = ledger.record(action, after)
    assert transition.reward == -.1
    assert transition.rolling_roll_request_cost_applied == 0
    assert transition.rolling_roll_request_cost_proof is None


def test_targeted_cost_is_additional_to_the_uniform_request_cost_once():
    before, after, action = frames()
    ledger = TrajectoryRecorder(reward=RewardConfig(roll_request_cost=.001,
                                                    rolling_roll_request_cost=.005))
    ledger.begin_episode(before, policy_version="v")
    transition = ledger.record(action, after, rolling_roll_request_cost_proof=proof())
    assert transition.roll_request_cost_applied == .001
    assert transition.reward_before_rolling_roll_request_cost == pytest.approx(-.101)
    assert transition.rolling_roll_request_cost_applied == .005
    assert transition.reward == pytest.approx(-.106)


def test_ended_window_scope_uses_the_saved_source_and_charges_once_in_ledger():
    before, after, sampled = frames()
    source = row(elapsed=.05)
    source["slots"][1].update(animation_internal_id=400, animation_elapsed_seconds=.5,
                               animation_duration_seconds=1.)
    after_source_changes = row(elapsed=.05)
    after_source_changes["slots"][1].update(animation_internal_id=400, animation_elapsed_seconds=.1,
                                              animation_duration_seconds=1.)
    table = CompleteAttackFrames([dict(kind="Attack", start_seconds=.1, end_seconds=.2)])
    actual = ended_proof(source, windows=table.windows)
    assert actual["cost"] == .005
    assert actual["enemy_phase_seconds"] == .5
    assert actual["full_attack_windows"] == [dict(start_seconds=.1, end_seconds=.2)]
    assert ended_proof(after_source_changes, windows=table.windows)["cost"] == 0
    ledger = TrajectoryRecorder(reward=RewardConfig(rolling_roll_request_cost=.005,
                                                    rolling_roll_request_cost_scope="ended_current_attack_windows"))
    ledger.begin_episode(before, policy_version="v")
    transition = ledger.record(sampled, after, rolling_roll_request_cost_proof=actual,
                               rolling_roll_request_cost_frames=table)
    assert transition.rolling_roll_request_cost_applied == .005
    with pytest.raises(TrajectoryError, match="already recorded"):
        ledger.record(sampled, after, rolling_roll_request_cost_proof=actual,
                      rolling_roll_request_cost_frames=table)


@pytest.mark.parametrize("windows,phase,reason", [
    ([dict(kind="Attack", start_seconds=.1, end_seconds=.2),
      dict(kind="Attack", start_seconds=.3, end_seconds=.8)], .5, "current_or_future_enemy_attack_window"),
    ([dict(kind="Attack", start_seconds=.1, end_seconds=.2)], .2, "current_or_future_enemy_attack_window"),
    ([], .5, "enemy_attack_windows_empty"),
])
def test_ended_window_scope_requires_every_complete_attack_window_to_be_strictly_ended(windows, phase, reason):
    source = row(); source["slots"][1].update(animation_internal_id=400, animation_elapsed_seconds=phase,
                                                animation_duration_seconds=1.)
    actual = ended_proof(source, windows=windows)
    assert actual["cost"] == 0 and actual["reason"] == reason


def test_ended_window_scope_skips_unknown_or_unreliable_enemy_source():
    source = row(); source["slots"][1].update(animation_clock_observed=False)
    actual = ended_proof(source)
    assert actual["cost"] == 0 and actual["reason"] == "enemy_clock_unknown_or_unreliable"
    source = row(); source["slots"][1].update(animation_internal_id=400, animation_elapsed_seconds=.5,
                                                animation_duration_seconds=1.)
    class UnknownFrames(CompleteAttackFrames):
        def describe(self, animation_id, _):
            return dict(animation_known=False, attacks_known=False, table_id=None)
    actual = preference_proof(capture_source(source, sample_id="r:0", control_available=True), action_id="a",
                              from_sample_id="r:0", sampled_at=1.001, sampled_action=(0, 0, 1),
                              coefficient=.005, scope="ended_current_attack_windows", frames=UnknownFrames([]))
    assert actual["cost"] == 0 and actual["reason"] == "enemy_attack_track_unknown"


def test_current_iframe_scope_charges_when_one_current_mandatory_iframe_covers_all_remaining_windows():
    source = row(elapsed=.1)
    source["slots"][0]["sample_ended"] = .99
    source["slots"][1].update(animation_internal_id=400, animation_elapsed_seconds=.15,
                               animation_duration_seconds=1., sample_ended=1.)
    actual = iframe_proof(source, windows=[dict(kind="Attack", start_seconds=.1, end_seconds=.3)])
    assert actual["cost"] == .005
    assert actual["reason"] == "self_roll_still_playing_current_iframe_covers_remaining_enemy_attack_windows"
    assert actual["self_sample_ended"] == .99 and actual["enemy_sample_ended"] == 1.
    assert actual["covering_current_mandatory_iframe"]["optional"] is False
    assert actual["remaining_attack_windows_at_source"][0]["end_at"] == pytest.approx(1.15)


def test_current_iframe_scope_requires_margin_and_one_iframe_for_every_remaining_window():
    source = row(elapsed=.1)
    source["slots"][1].update(animation_internal_id=400, animation_elapsed_seconds=.1,
                               animation_duration_seconds=1.)
    boundary = iframe_proof(source, windows=[dict(kind="Attack", start_seconds=.1,
                                                   end_seconds=.4 - 1 / 30)])
    assert boundary["cost"] == 0
    assert boundary["reason"] == "self_current_iframe_does_not_cover_all_remaining_enemy_attack_windows"
    multiple = iframe_proof(source, windows=[dict(kind="Attack", start_seconds=.1, end_seconds=.3),
                                             dict(kind="Attack", start_seconds=.31, end_seconds=.5)])
    assert multiple["cost"] == 0
    assert multiple["reason"] == "self_current_iframe_does_not_cover_all_remaining_enemy_attack_windows"


@pytest.mark.parametrize("iframes,iframes_known,own_elapsed,reason", [
    ([dict(start_seconds=0., end_seconds=.4, optional=True)], True, .1,
     "self_current_iframe_optional_only"),
    ([dict(start_seconds=0., end_seconds=.4, optional=False)], True, .45,
     "self_current_mandatory_iframe_not_active"),
    ([], False, .1, "self_iframe_track_unknown"),
])
def test_current_iframe_scope_never_uses_optional_unknown_or_expired_iframes(
        iframes, iframes_known, own_elapsed, reason):
    source = row(elapsed=own_elapsed)
    source["slots"][1].update(animation_internal_id=400, animation_elapsed_seconds=.15,
                               animation_duration_seconds=1.)
    actual = iframe_proof(source, iframes=iframes, iframes_known=iframes_known)
    assert actual["cost"] == 0 and actual["reason"] == reason


def test_current_iframe_scope_none_cancel_and_tampering_cannot_charge_or_bypass_recomputation():
    before, after, sampled = frames()
    source = row(elapsed=.1)
    source["slots"][1].update(animation_internal_id=400, animation_elapsed_seconds=.15,
                               animation_duration_seconds=1.)
    table = CompleteAttackFrames([dict(kind="Attack", start_seconds=.1, end_seconds=.3)])
    actual = iframe_proof(source, windows=table.windows, iframes=table.iframes)
    cancelled_actual = cancelled(actual)
    ledger = TrajectoryRecorder(reward=RewardConfig(rolling_roll_request_cost=.005,
                                                    rolling_roll_request_cost_scope="current_iframe_covers_attack"))
    ledger.begin_episode(before, policy_version="v")
    transition = ledger.record(sampled, after, rolling_roll_request_cost_proof=cancelled_actual,
                               rolling_roll_request_cost_cancelled_by_notice=True,
                               rolling_roll_request_cost_frames=table)
    assert transition.rolling_roll_request_cost_applied == 0
    none = action(before, 0)
    none_proof = iframe_proof(source, action=(0, 0, 0), windows=table.windows, iframes=table.iframes)
    second = TrajectoryRecorder(reward=RewardConfig(rolling_roll_request_cost=.005,
                                                    rolling_roll_request_cost_scope="current_iframe_covers_attack"))
    second.begin_episode(before, policy_version="v")
    assert second.record(none, after, rolling_roll_request_cost_proof=none_proof,
                         rolling_roll_request_cost_frames=table).rolling_roll_request_cost_applied == 0
    tampered = deepcopy(actual); tampered["cost"] = 0.
    third = TrajectoryRecorder(reward=RewardConfig(rolling_roll_request_cost=.005,
                                                   rolling_roll_request_cost_scope="current_iframe_covers_attack"))
    third.begin_episode(before, policy_version="v")
    with pytest.raises(ValueError, match="rolling Roll proof"):
        third.record(sampled, after, rolling_roll_request_cost_proof=tampered,
                     rolling_roll_request_cost_frames=table)


def test_default_scope_keeps_any_live_self_roll_behavior_and_scope_does_not_change_masks():
    source = row(); source["slots"][1].update(animation_internal_id=400, animation_elapsed_seconds=.1,
                                                animation_duration_seconds=1.)
    default = proof(source)
    narrowed = ended_proof(source, windows=[dict(kind="Attack", start_seconds=.1, end_seconds=.8)])
    assert default["scope"] == "any_rolling" and default["cost"] == .005
    assert narrowed["cost"] == 0
    import tests.test_full_pvp_env as fixtures
    from pvpbot2.frame_data import FrameData
    case = fixtures.FullPVPTests()
    case.frames = FrameData.load()
    try:
        source_rows = fixtures.rows({0: (100, 100)}, enemy_death=None)
        first = case.backend(source_rows, control_profile="roll_defense", start_protocol="armed_commit_v2",
                             rolling_roll_request_cost=.005)
        second = case.backend(source_rows, control_profile="roll_defense", start_protocol="armed_commit_v2",
                              rolling_roll_request_cost=.005,
                              rolling_roll_request_cost_scope="ended_current_attack_windows")
        assert first.action_masks().tolist() == second.action_masks().tolist()
    finally:
        case.doCleanups()


@pytest.mark.parametrize("stage,profile,objective", [
    ("A_roll", "roll_defense", "profile_default"),
    ("D_pvp", "standard", "profile_default"),
    ("D_pvp", "roll_defense", "hp_and_stumble"),
])
def test_scope_rejected_before_cuda_or_backend_start(tmp_path, stage, profile, objective):
    from scripts.train_live import _main, parser
    args = parser().parse_args(["--stage", stage, "--control-profile", profile,
                                "--reward-objective", objective, "--rolling-roll-request-cost", ".005"])
    with pytest.raises(ValueError, match="rolling_roll_request_cost"):
        _main(args, runtime_metadata={})
    from pvpbot2.full_pvp_env import FullPVPBackend
    with pytest.raises(ValueError, match="rolling_roll_request_cost"):
        FullPVPBackend(Path.cwd(), tmp_path / "never_started", "fixture", stage=stage,
                       control_profile=profile, reward_objective=objective,
                       rolling_roll_request_cost=.005)
    assert not (tmp_path / "never_started").exists()


def test_cli_default_and_named_cost():
    from scripts.train_live import parser
    assert parser().parse_args([]).rolling_roll_request_cost == 0.
    assert parser().parse_args([]).rolling_roll_request_cost_scope == "any_rolling"
    assert parser().parse_args(["--rolling-roll-request-cost", ".005"]).rolling_roll_request_cost == .005
    assert parser().parse_args(["--rolling-roll-request-cost-scope", "ended_current_attack_windows"]).rolling_roll_request_cost_scope == "ended_current_attack_windows"
    assert parser().parse_args(["--rolling-roll-request-cost-scope", "current_iframe_covers_attack"]).rolling_roll_request_cost_scope == "current_iframe_covers_attack"


@pytest.mark.parametrize("stage,profile,objective", [
    ("A_roll", "roll_defense", "profile_default"),
    ("D_pvp", "standard", "profile_default"),
    ("D_pvp", "roll_defense", "hp_and_stumble"),
])
def test_nondefault_scope_is_rejected_before_cuda_or_backend_start_even_with_zero_cost(tmp_path, stage, profile, objective):
    from scripts.train_live import _main, parser
    args = parser().parse_args(["--stage", stage, "--control-profile", profile,
                                "--reward-objective", objective, "--rolling-roll-request-cost", "0",
                                "--rolling-roll-request-cost-scope", "ended_current_attack_windows"])
    with pytest.raises(ValueError, match="rolling_roll_request_cost"):
        _main(args, runtime_metadata={})
    from pvpbot2.full_pvp_env import FullPVPBackend
    with pytest.raises(ValueError, match="rolling_roll_request_cost"):
        FullPVPBackend(Path.cwd(), tmp_path / "never_started", "fixture", stage=stage,
                       control_profile=profile, reward_objective=objective,
                       rolling_roll_request_cost_scope="ended_current_attack_windows")
    assert not (tmp_path / "never_started").exists()


def test_backend_uses_saved_source_not_next_frame_and_tracks_proof_totals():
    import tests.test_full_pvp_env as fixtures
    from pvpbot2.frame_data import FrameData

    case = fixtures.FullPVPTests(); case.frames = FrameData.load()
    try:
        source = fixtures.rows({0: (100, 100), 10: (90, 100)}, enemy_death=None)
        for item in source:
            item["mode"] = "combat"
            item["slots"][0].update(animation_internal_id=10000000, animation_a=10000000,
                                     animation_b=10000000, animation_duration_seconds=.7,
                                     animation_elapsed_seconds=.1)
        source[0]["slots"][0].update(animation_internal_id=27110, animation_a=10000000,
                                      animation_b=99999999, animation_elapsed_seconds=.05)
        backend = case.backend(source, control_profile="roll_defense", start_protocol="armed_commit_v2",
                               rolling_roll_request_cost=.005)
        saved = deepcopy(backend._rolling_roll_source)
        result = case.step(backend, (0, 0, 1))
        transition = backend.ledger.transitions[-1]
        assert transition.rolling_roll_request_cost_applied == .005
        assert transition.rolling_roll_request_cost_proof["source_sample_id"].endswith(":0")
        assert transition.rolling_roll_request_cost_proof["self_internal_id"] == 27110
        assert transition.after.self_animation_clock["internal_id"] == 10000000
        assert saved["slots"][0]["animation_internal_id"] == 27110
        assert result.reward == pytest.approx(-.105)
        assert backend.episode_stats["rolling_roll_request_cost_total"] == .005
        assert backend.episode_stats["rolling_roll_request_cost_requests"] == 1
        assert backend.public_configuration()["rolling_roll_request_preference"]["enabled"]
    finally:
        case.doCleanups()
