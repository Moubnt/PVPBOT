import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from pvpbot2 import desk_control as c
from pvpbot2 import desk_human as h
from scripts.train_live import validate_human_mode


def flag(**kwargs):
    return dict(ds_round=True, ds_fault=True, push_done=False, push_fault=False, **kwargs)


def test_prepared_start_requires_matched_parent_and_receipt(tmp_path, monkeypatch):
    from scripts.desk import resume_exam
    target = tmp_path / 'runs' / 'variant'
    target.mkdir(parents=True)
    monkeypatch.setattr(c.d,'ROOT',tmp_path)
    monkeypatch.setattr(c.d,'read',lambda file: dict(checkpoint='parent',version=17))
    monkeypatch.setattr(c.d,'legacy',lambda: SimpleNamespace(verify_checkpoint=None))
    monkeypatch.setattr(resume_exam,'bound_source',lambda *a: dict(policy_version=18,manifest_sha256='ok'))
    job = dict(mode='mirror',manual=False)
    assert c.bound_training_start(job) is None
    branch = dict(checkpoint=str(target),parent='parent',parent_version=17,sha='ok')
    assert c.bound_training_start(dict(job,prepared_branch=branch))==target
    for change in (dict(parent='stale'),dict(parent_version=16),dict(sha='mismatch'),dict(checkpoint=str(tmp_path))):
        with pytest.raises(ValueError):
            c.bound_training_start(dict(job,prepared_branch={**branch,**change}))
    with pytest.raises(ValueError):
        c.bound_training_start(dict(job,prepared_branch=branch,manual=True))


def test_training_and_review_keep_distinct_cadences(tmp_path):
    course = dict(gae_lambda=.997, movement_decision_seconds=5/30)
    args = c.s.round_training_args(course, 300)
    i = args.index('--movement-decision-seconds') + 1
    assert float(args[i]) == 5/30
    for period in (.3, 5/30):
        (tmp_path/'manifest.json').write_text(json.dumps({
            'manifest': {'arguments': {'movement_decision_seconds': period}}
        }), encoding='utf8')
        c.s.bind_frozen_movement(args, tmp_path)
        assert float(args[i]) == period
    assert '--movement-decision-seconds' not in c.s.round_training_args(dict(gae_lambda=.997), 299)


def test_new_cadence_permits_wait_and_earlier_change_with_roll_override():
    import numpy as np
    from pvpbot2.defense_cadence import DefenseCadence
    cadence = DefenseCadence(5/30, 1.4, sprint_mode='hold_dwell')
    cadence.consume((1,0,0), 0.)
    base = np.ones(16, dtype=bool)
    assert cadence.mask(base, 4/30)[:9].sum() == 1
    assert cadence.mask(base, 5/30)[:9].all()
    cadence.consume((0,0,0), 5/30)
    cadence.observe_direction_override(6/30, enabled=True)
    assert cadence.mask(base, 6/30)[:9].all()
    assert list(np.flatnonzero(cadence.mask(base, 7/30)[:9])) == [0]


@pytest.mark.parametrize("mode", ["mirror", "human"])
def test_plan_really_stops_and_never_inherits_an_infinite_repeat(mode):
    r = c.request(mode, 7, 60, {**flag(), "mirror_selfplay": True}, manual=False)
    assert r["options"]["rounds"] == 7 and not r["options"]["mirror_selfplay"]
    assert r["minutes"] == 60 and not r["manual"] and r["stop"] is None


@pytest.mark.parametrize(
    "mode,count,minutes",
    [
        ("mirror", 0, 1),
        ("human", 1000, 1),
        ("unknown", 1, 1),
        ("mirror", 1, -1),
        ("human", 1, 10081),
        ("human", 1, 3.5),
        ("mirror", True, 60),
    ],
)
def test_reject_invalid(mode, count, minutes):
    with pytest.raises(ValueError):
        c.request(mode, count, minutes, flag())


def test_soft_stop_is_local_to_this_job(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "HOME", tmp_path)
    (tmp_path / "a").mkdir()
    monkeypatch.setattr(c.time, "time", lambda: 900)
    assert c.stop_at_boundary("a", 901) is None
    assert c.stop_at_boundary("a", 900) == "计时结束"
    (tmp_path / "a" / "finish").touch()
    assert c.stop_at_boundary("a", None) == "本轮后停止"
    assert c.stop_at_boundary("b", None) is None


def test_immediate_stop_receipt_does_not_replace_other_signal(tmp_path, monkeypatch):
    monkeypatch.setattr(c.d, "ROOT", tmp_path)
    (tmp_path / "runs").mkdir()
    file = tmp_path / "runs/STOP"
    c.stop()
    assert c.request("mirror", 1, 0, flag())["stop"][2] == b"training_desk_user_stop".hex()
    file.write_bytes(b"other-stop")
    c.stop()
    assert file.read_bytes() == b"other-stop"


def fake_roster():
    data = {v: dict(version=v, bundle=str(v), sha=f"sha{v}", style="historic") for v in range(1, 13)}
    latest = dict(version=12, mirror_round=47, frozen_pool=dict(members=[data[i] for i in range(4, 12)]))
    return data, latest


def test_pool_changes_at_new_epoch_without_mutating_prior_ledger():
    data, prev = fake_roster()
    clone = json.dumps(prev)
    rows = [[1, 2, 3, 4], [5, 6], [7, 8]]
    cfg = c.edit_pool({}, prev, rows, data)
    assert cfg["start_round"] == 48
    view = c.pool_view(prev, dict(frozen_pool=cfg))
    assert [x["version"] for x in view["members"]] == [1, 2, 3, 4, 5, 7, 11, 12]
    assert json.dumps(prev) == clone


@pytest.mark.parametrize("group", [[1, 8], [8], [9, 11], [8, 12], [8, 77]])
def test_pool_requires_unique_available_candidates(group):
    data, latest = fake_roster()
    with pytest.raises(ValueError):
        c.edit_pool({}, latest, [[1, 2, 3, 4], [5, 6], group], data)


def test_history_counts_only_four_consistent_panels(tmp_path, monkeypatch):
    monkeypatch.setattr(c.d, "STATE", tmp_path)
    cfg = dict(frozen_pool=dict(seeds=[dict(sha=str(i)) for i in range(4)]), expected_max_hp=[2612, 2887])
    rows = [dict(frozen_pool=dict(slot=i, start_round=9, epoch=0, format="archive8"),
                 pool_opening_hp=[[2612, 2887]], games=6, version=21+i, mirror_round=9+i,
                 checkpoint=str(i), opponent_sha=str(i), mean_opening_hp_fraction_net=.25,
                 outcomes=dict(win=i)) for i in range(4)]
    latest = dict(mirror_round=12)
    path = tmp_path / "sessions" / "a" / "session.json"
    c.d.save(path, dict(results=rows[:3]))
    assert not c.fixed_history(latest, cfg)
    c.d.save(path, dict(results=rows))
    assert c.fixed_history(latest, cfg)[0]["wins"] == [0, 1, 2, 3]
    rows[1]["pool_opening_hp"] = [[2090, 2887]]
    c.d.save(path, dict(results=rows))
    assert not c.fixed_history(latest, cfg)


def test_frozen_signature_keeps_gameplay_when_console_changes():
    from scripts.desk.tactical_review import signature

    cfg = dict(arguments=dict(opponent_styles=["frozen_model"]),
               frame_data=dict(manifest_sha256="frames"), full_tactics_configuration=dict(sha256="tactics"),
               frozen_model_opponent=dict(manifest_sha256="model"),
               code_sha256={"scripts/game_worker.py": "a", "pvpbot2/desk_human.py": "b",
                            "pvpbot2/desk_control.py": "c"})
    panel = dict(seed=42, evaluation_trial_seconds=180)
    before = signature(cfg, panel)
    cfg["code_sha256"].update({"pvpbot2/desk_human.py": "d", "pvpbot2/desk_control.py": "e"})
    assert signature(cfg, panel) == before
    cfg["code_sha256"]["scripts/game_worker.py"] = "new-game-code"
    assert signature(cfg, panel) != before


def test_rechecked_health_bound_to_original_panel(tmp_path):
    row = dict(technical=True, tactical_review_error="protocol mismatch", version=3, mirror_round=2,
               checkpoint="cp", exam="frozen", opponent_sha="sha", protocol="protocol",
               outcomes={"win": 6}, chain=str(tmp_path))
    proof = dict(row, source_protocol=row["protocol"], observation_only=True,
                 pool_opening_hp=[[2612, 2887]], after=row["outcomes"])
    c.d.save(tmp_path / "verified_panel.json", proof)
    assert c.panel_health(row) == [[2612, 2887]]
    for key in ("exam", "outcomes", "checkpoint", "version", "mirror_round", "protocol", "opponent_sha"):
        assert c.panel_health(dict(row, **{key: "mismatch"})) is None


def human(**extra):
    fields = dict(
        mode="train",
        stage="D_pvp",
        opponent_styles=["human335_v1"],
        no_capture=True,
        eval_episodes=0,
        opponent_opening_flame_spear=False,
        frozen_opponent_bundle=None,
        human_clone_contract=False,
        resume=Path("main"),
        live_human_ppo=True,
    )
    return SimpleNamespace(**{**fields, **extra})


@pytest.mark.parametrize(
    "change",
    [
        {"live_human_ppo": False},
        {"mode": "evaluate"},
        {"stage": "P0_attack"},
        {"opponent_styles": ["human335_v1", "frozen_model"]},
        {"eval_episodes": 6},
        {"no_capture": False},
        {"frozen_opponent_bundle": "model"},
        {"opponent_opening_flame_spear": True},
        {"human_clone_contract": True},
        {"resume": None},
    ],
)
def test_human_training_refuses_unsafe_combinations(change):
    with pytest.raises(ValueError):
        validate_human_mode(human(**change))


def test_human_and_demo_are_separate(monkeypatch):
    monkeypatch.delenv("PVPBOT_TRAINING_ALTERNATE_FROZEN_BUNDLE", raising=False)
    validate_human_mode(human())
    validate_human_mode(human(mode="evaluate", no_capture=False, live_human_ppo=False, eval_episodes=6))
    monkeypatch.setenv("PVPBOT_TRAINING_ALTERNATE_FROZEN_BUNDLE", "opponent")
    with pytest.raises(ValueError):
        validate_human_mode(human())


def test_human_training_recording_requires_explicit_pair(monkeypatch):
    monkeypatch.delenv("PVPBOT_TRAINING_ALTERNATE_FROZEN_BUNDLE", raising=False)
    validate_human_mode(human(record_human_ppo=True, no_capture=False))
    for invalid in (dict(no_capture=True),dict(live_human_ppo=False),dict(opponent_styles=["frozen_model"])):
        with pytest.raises(ValueError):
            validate_human_mode(human(**dict(dict(record_human_ppo=True,no_capture=False),**invalid)))


def test_recorded_practice_requires_archived_source(tmp_path,monkeypatch):
    monkeypatch.setattr(h.d,"ROOT",tmp_path)
    monkeypatch.setattr(h,"RECORDED",tmp_path/"source.json")
    saved=tmp_path/"runs/verified/archive/v7"
    saved.mkdir(parents=True)
    pin=dict(version=7,checkpoint=str(saved),manifest_sha256="hash")
    h.d.save(h.RECORDED,pin)
    assert h.source_for("recorded")== (saved,7,"hash")
    for bad in (dict(checkpoint=str(tmp_path)),dict(manifest_sha256="")):
        h.d.save(h.RECORDED,dict(pin,**bad))
        with pytest.raises(ValueError):
            h.source_for("recorded")

def test_partial_tail_ignored_and_wrong_opponent_rejected(tmp_path):
    p = tmp_path / "episodes.jsonl"
    p.write_bytes(b'{"opponent_style":"human335_v1","outcome":"win","steps":42}\n{')
    assert h.tally(tmp_path) == dict(games=1, wins=1, losses=0, steps=42)
    p.write_bytes(b'{"opponent_style":"frozen_model","steps":5}\n')
    with pytest.raises(ValueError):
        h.tally(tmp_path)


def test_human_requires_one_committed_update(tmp_path, monkeypatch):
    target = tmp_path / "candidates" / "0002_batch_0001"
    target.mkdir(parents=True)
    path = tmp_path / "run_summary.json"
    report = dict(
        status="stopped_after_bounded_run",
        training_batches=[dict(policy_version=2, rollout=dict(optimizer_completed=True))],
        latest_recoverable_candidate=str(target),
        evaluations=[],
    )
    (tmp_path / "episodes.jsonl").write_bytes(
        b'{"opponent_style":"human335_v1","outcome":"loss","steps":42}\n'
    )
    monkeypatch.setattr(
        h.d,
        "legacy",
        lambda: SimpleNamespace(verify_checkpoint=lambda x: dict(policy_version=2, manifest_sha256="abc")),
    )
    h.d.save(path, report)
    assert h.check_update(tmp_path, 1)["version"] == 2
    with pytest.raises(ValueError):
        h.check_update(tmp_path, 2)
    report["training_batches"][0]["rollout"]["optimizer_completed"] = False
    h.d.save(path, report)
    with pytest.raises(RuntimeError):
        h.check_update(tmp_path, 1)


def test_mock_two_round_human_learning_keeps_main_and_reloads_new_branch(tmp_path, monkeypatch):
    """No game, GPU, network or user inputs. Exercise the controller and commit path."""
    fake = SimpleNamespace(acquire=lambda: None, close=lambda: None)
    monkeypatch.setattr(h, "WindowsControlMutex", lambda name: fake)
    monkeypatch.setattr(h.d, "ROOT", tmp_path)
    monkeypatch.setattr(h, "HOME", tmp_path / "human")
    monkeypatch.setattr(h, "LAST", h.HOME / "latest.json")
    monkeypatch.setattr(h, "CURRENT", h.HOME / "session.json")
    monkeypatch.setattr(h.s, "CURRENT", tmp_path / "mirror.json")
    monkeypatch.setattr(h.s, "LATEST", tmp_path / "exam.json")
    monkeypatch.setattr(h.mirror, "SELFPLAY", tmp_path / "course.json")
    h.d.save(h.s.CURRENT, dict(ended=True))
    h.d.save(h.s.LATEST, dict(checkpoint=str(tmp_path / "v1"), version=1))
    h.d.save(tmp_path / "runs/当前状态.json", {})
    h.d.save(h.mirror.SELFPLAY, dict(expected_max_hp=[2612, 2887]))
    monkeypatch.setattr(h.d, "selected_weapons", lambda: [h.d.MIRROR] * 2)
    releases = []
    ctl = SimpleNamespace(
        assert_no_local_controller=lambda: None,
        authenticated_peer=lambda *a: releases.append(("peer", a)),
        assert_local_release=lambda *a: releases.append(("host", a)),
        verify_checkpoint=lambda p: dict(policy_version=int(p.name[1:]), manifest_sha256="abc"),
    )
    monkeypatch.setattr(h.d, "legacy", lambda: ctl)
    monkeypatch.setattr(h.s, "ready", lambda *a: True)
    monkeypatch.setattr(h.s, "MIN_FREE_GIB", 0)
    calls = []

    def simulate(source, out, course, *, recording=False):
        assert not recording
        calls.append(source.name)
        nxt = int(source.name[1:]) + 1
        target = out / "candidates" / f"v{nxt}"
        target.mkdir(parents=True)
        h.d.save(
            out / "run_summary.json",
            dict(
                status="stopped_after_bounded_run",
                latest_recoverable_candidate=str(target),
                training_batches=[dict(policy_version=nxt, rollout=dict(optimizer_completed=True))],
            ),
        )
        (out / "episodes.jsonl").write_bytes(
            b'{"opponent_style":"human335_v1","outcome":"win","steps":8200}\n'
        )
        return []

    monkeypatch.setattr(h, "command", simulate)
    monkeypatch.setattr(
        h.subprocess, "Popen", lambda *a, **k: SimpleNamespace(poll=lambda: 0, returncode=0)
    )
    co = SimpleNamespace(desk_job="test", deadline=None, guard=lambda: None, boundary_stop=lambda: None)
    result = h.run(
        co,
        dict(rounds=2, ds_round=False, ds_fault=False, push_done=False, push_fault=False),
        "latest",
        False,
    )
    assert result["completed"] == 2 and calls == ["v1", "v2"]
    assert [x[0] for x in releases] == ["peer", "host", "peer", "host", "peer"]
    assert h.d.read(h.LAST)["version"] == 3 and h.d.read(h.s.LATEST)["version"] == 1
