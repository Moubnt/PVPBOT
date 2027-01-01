"""Bounded desktop jobs. UI is a detachable client, only the runner owns the desk."""

import os
import subprocess
import time
import uuid
from pathlib import Path

from . import desk_human as h
from . import desk_mirror as m
from . import desk_session as s
from . import training_desk as d
from .input_runtime import WindowsControlMutex

# A mode binds a separate control lifecycle. Future locked-target use can register
# its own handler without acquiring a partner or invoking the match reset layer.
MODES = {"mirror": "双机自训", "human": "人工陪练"}
HOME = d.STATE / "console"
JOB = HOME / "job.json"
SETTINGS = d.LOCAL / "console.json"
MUTEX = "Global\\PVPBOT2_CONSOLE_PLAN_V1"
SESSION_MUTEX = "Global\\PVPBOT2_DESK_SESSION_V1"
PIN = 1700


def read(path):
    try:
        return d.read(path)
    except (OSError, ValueError):
        return {}


def running(row):
    if not row or row.get("ended") or not row.get("pid"):
        return False
    import psutil

    try:
        return abs(psutil.Process(row["pid"]).create_time() - row["birth"]) < 0.5
    except (psutil.Error, KeyError):
        return False


def panel_health(result):
    if result.get("pool_opening_hp") is not None:
        return result["pool_opening_hp"]
    if not result.get("tactical_review_error") or not result.get("chain"):
        return None
    proof = read(Path(result["chain"]) / "verified_panel.json")
    keys = ("mirror_round", "version", "checkpoint", "exam", "opponent_sha")
    if (proof.get("observation_only") is True and proof.get("source_protocol") == result.get("protocol")
            and proof.get("after") == result.get("outcomes")
            and all(result.get(k) and proof.get(k) == result[k] for k in keys)):
        return proof.get("pool_opening_hp")
    return None


def fixed_history(latest, course, limit=12):
    """Keep only complete four-reference panels from the same roster and HP setting."""
    seeds = course["frozen_pool"]["seeds"][:4]
    expected = [x["sha"] for x in seeds]
    groups = {}
    for file in (d.STATE / "sessions").glob("*/session.json"):
        for result in read(file).get("results", []):
            pool = result.get("frozen_pool") or {}
            i = pool.get("slot")
            if (pool.get("format") != "archive8" or i not in range(4)
                    or result.get("games") != 6 or result.get("mirror_round", 0) > latest["mirror_round"]
                    or panel_health(result) != [course["expected_max_hp"]]
                    or result.get("opponent_sha") != expected[i]
                    or result.get("mean_opening_hp_fraction_net") is None):
                continue
            start = pool["start_round"] + pool["epoch"] * 8
            if result["mirror_round"] != start + i:
                continue
            groups.setdefault(start, {}).setdefault(i, {})[result["checkpoint"]] = result
    rows = []
    for start, members in sorted(groups.items()):
        if len(members) != 4 or any(len(group) != 1 for group in members.values()):
            continue
        tests = [next(iter(members[i].values())) for i in range(4)]
        versions = [r["version"] for r in tests]
        if versions != list(range(versions[0], versions[0] + 4)):
            continue
        wins = [r["outcomes"].get("win", 0) for r in tests]
        net = sum(r["mean_opening_hp_fraction_net"] for r in tests) / 4
        rows.append(dict(start=start, first=versions[0], last=versions[-1], wins=wins, net=net))
    return rows[-limit:]


def request(mode, rounds, minutes, flags, *, cold=False, choice="latest", manual=True):
    if (
        mode not in MODES
        or (mode == "mirror" and choice != "latest")
        or choice not in ("latest", "practice", "approved", "recorded")
    ):
        raise ValueError("训练模式或起始点不匹配")
    if type(minutes) is not int or not 0 <= minutes <= 10080:
        raise ValueError("时长应为 0 至 10080 分钟")
    if type(cold) is not bool:
        raise ValueError("启动方式无效")
    opts = s.options(dict(flags, rounds=rounds, mirror_selfplay=False))
    stop = s.stop_snapshot(d.ROOT / "runs/STOP")
    key = uuid.uuid4().hex
    return dict(
        key=key,
        mode=mode,
        options=opts,
        minutes=minutes,
        cold=cold,
        choice=choice,
        created=time.time(),
        manual=manual,
        stop=[*stop[:2], stop[2].hex()] if manual and stop else None,
    )


def launch(req):
    folder = HOME / req["key"]
    folder.mkdir(parents=True, exist_ok=False)
    d.save(folder / "request.json", req)
    with (folder / "runner.log").open("w", encoding="utf-8") as log:
        p = subprocess.Popen(
            [d.PYTHON, "-X", "utf8", "-u", "scripts/desk/console_job.py", req["key"]],
            cwd=d.ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    return p


def stop_at_boundary(key, deadline):
    if (HOME / key / "finish").exists():
        return "本轮后停止"
    if deadline and time.time() >= deadline:
        return "计时结束"
    return None


def finish(job):
    if running(job):
        (HOME / job["key"] / "finish").touch(exist_ok=True)


def stop():
    marker = d.ROOT / "runs/STOP"
    try:
        with marker.open("xb") as f:
            f.write(b"training_desk_user_stop")
    except FileExistsError:
        if marker.read_bytes() == b"training_desk_user_stop":
            marker.touch()


def bound_training_start(req):
    """Optional prepared, untrained branch. Never silently rebase on a new tip."""
    branch = req.get("prepared_branch")
    if branch is None:
        return None
    from scripts.desk.resume_exam import bound_source
    if req["mode"] != "mirror" or req["manual"] or req.get("stop"):
        raise ValueError("分支试训只能在空闲且未收到停止时启动")
    path = Path(branch["checkpoint"]).resolve(strict=True)
    if not path.is_relative_to((d.ROOT / "runs").resolve()):
        raise ValueError("分支检查点不在本项目运行目录")
    latest = d.read(s.LATEST)
    if latest["checkpoint"] != branch["parent"] or latest["version"] != branch["parent_version"]:
        raise ValueError("主线已变化，分支试训未启动")
    ctl = d.legacy()
    source = bound_source(latest, dict(initial=str(path)), dict(source_initial=str(path)), ctl.verify_checkpoint)
    if source["manifest_sha256"] != branch["sha"] or source["policy_version"] != latest["version"]+1:
        raise ValueError("试训起点与批准的检查点不符")
    return path


def execute(req):
    import psutil

    key = req["key"]
    folder = HOME / key
    lock = WindowsControlMutex(MUTEX)
    lock.acquire()
    now = time.time()
    deadline = now + req["minutes"] * 60 if req["minutes"] else None
    job = dict(**req, started=now, deadline=deadline, pid=os.getpid(), birth=psutil.Process().create_time())

    def post(**fields):
        job.update(**fields, updated=time.time())
        d.save(folder / "status.json", job)
        d.save(JOB, job)

    try:
        post(phase="准备启动")
        if d.selected_weapons() != [d.MIRROR, d.MIRROR]:
            raise ValueError("仅支持火焰枪小刺内战")
        opts = req["options"]
        co = d.Coordinator(lambda note: post(note=note))
        co.deadline = deadline
        co.desk_job = key
        # This flag belongs only to the timed unattended job. Normal desk
        # sessions still pause when a human-trial candidate is confirmed.
        co.archive_nominees = req.get("archive_nominees") is True
        interval = req.get("outcome_archive_interval", 0)
        if type(interval) is not int or not 0 <= interval <= 999:
            raise ValueError("经验抽样间隔无效")
        if (co.archive_nominees or interval) and (req["mode"] != "mirror" or not deadline):
            raise ValueError("连续归档仅用于有截止时间的机械训练")
        co.outcome_archive_interval = interval
        hp=req.get("mirror_health")
        if hp is not None:
            if (req["mode"]!="mirror" or not deadline or not isinstance(hp,list)
                    or len(hp)!=2 or any(type(x) is not int or x<=0 for x in hp)):
                raise ValueError("血量分组限于定时机械训练，需明确双方生命上限")
            co.mirror_health=hp
        co.boundary_stop = lambda: stop_at_boundary(key, deadline)
        t = req.get("stop")
        ticket = (t[0], t[1], bytes.fromhex(t[2])) if t else None
        worker = s.worker_stop_ticket() if req["manual"] and not ticket else None
        if worker and Path(worker["chain"]).stat().st_mtime > req["created"]:
            raise InterruptedError("启动后出现新停止")
        post(phase="执行中")
        if req["mode"] == "mirror":
            from scripts.desk.branch_segments import stopped_ticket

            result = s.run(
                co,
                opts,
                cold=req["cold"],
                initial_checkpoint=bound_training_start(req),
                clicked_stop=ticket,
                worker_resume=worker,
                comparison_resume=stopped_ticket() if req["manual"] else None,
            )
        elif req["mode"] == "human":
            co.practice_resume_sha = req.get("practice_resume_sha")
            co.practice_source_sha = req.get("source_manifest_sha256")
            co.practice_outcomes = req.get("practice_outcomes") is True
            co.outcome_bootstrap = req.get("outcome_bootstrap")
            co.practice_support = req.get("practice_support", [])
            co.practice_replay = req.get("practice_replay")
            if co.practice_replay and not co.practice_outcomes:
                raise ValueError("真人复习需要开启双侧收益训练")
            if co.outcome_bootstrap and (not co.practice_outcomes or not co.practice_resume_sha):
                raise ValueError("对照训练须核对首批结算")
            if co.practice_outcomes and (req["choice"] != "recorded" or not co.practice_source_sha):
                raise ValueError("双侧收益训练须指定已封存的人工陪练起点")
            result = h.run(co, opts, req["choice"], req["cold"], ticket, worker)
        else:
            raise ValueError("未实现此模式")
        post(
            ended=time.time(),
            phase=result["phase"],
            completed=result.get("completed"),
            reason=result.get("boundary_stop"),
            model=result.get("model"),
        )
    except Exception as exc:
        stopped = isinstance(exc, InterruptedError) or d.legacy().stop_reason(d.ROOT)
        post(ended=time.time(), phase="已停止" if stopped else "训练异常", error=str(exc)[:650])
        raise
    finally:
        lock.close()


def pool_view(latest, course):
    """Show the actual next roster including unpublished next-round snapshot."""
    cfg = course["frozen_pool"]
    number = latest["mirror_round"] + 1
    from .desk_pool import _archive_cycle

    return _archive_cycle(
        cfg,
        latest,
        number,
        dict(opponent_version=latest["version"], opponent_bundle=None, opponent_sha=None),
    )[0]


def catalog(course):
    cfg = course["frozen_pool"]
    items = {}
    for path in (m.SELFPLAY.parent / "opponents").glob("v*/bundle.json"):
        try:
            f = m.frozen_model(path)
            v = f["opponent_version"]
            if (
                not (path.parent / "model.zip").exists()
                and not (d.ROOT / d.read(path)["manifest_path"]).with_name("model.zip").is_file()
            ):
                continue
            items[v] = dict(version=v, bundle=str(path), sha=f["opponent_sha"], style="历史冻结")
        except (OSError, KeyError, ValueError):
            continue
    for x in cfg["seeds"] + sum(cfg["archive_groups"], []):
        items[x["version"]] = x
    return items


def edit_pool(cfg, latest, rows, items):
    if cfg and ("archive_groups" not in cfg or len(cfg["seeds"]) != 5):
        raise ValueError("请核对当前八人轮换配置")
    if len(rows) != 3 or len(rows[0]) != 4 or min(map(len, rows[1:])) < 2:
        raise ValueError("固定对照需 4 人，两组轮换各至少 2 人")
    past = latest["frozen_pool"]["members"][7]
    ids = sum(rows, []) + [past["version"], latest["version"]]
    if len(ids) != len(set(ids)):
        raise ValueError("不能重复选择，也不能与两名自动快照重叠")
    if any(v not in items or v >= latest["version"] for v in sum(rows, [])):
        raise ValueError("只能选择可用的历史冻结版本")
    fixed, a, b = [[items[v] for v in row] for row in rows]
    return dict(start_round=latest["mirror_round"] + 1, seeds=fixed + [past], archive_groups=[a, b])


def save_pool(rows, base_round):
    lock = WindowsControlMutex(SESSION_MUTEX)
    lock.acquire()
    try:
        latest = d.read(s.LATEST)
        if running(read(JOB)) or not d.read(s.CURRENT).get("ended") or latest["mirror_round"] != base_round:
            raise ValueError("训练中或轮次已变化，请在停训后刷新")
        course = d.read(m.SELFPLAY)
        previous = course["frozen_pool"]
        cfg = edit_pool(previous, latest, rows, catalog(course))
        from .frozen_model_assets import preflight_bundle

        for x in cfg["seeds"] + sum(cfg["archive_groups"], []):
            path = Path(x["bundle"])
            if m.frozen_model(path, expected_sha=x["sha"])["opponent_version"] != x["version"]:
                raise ValueError("冻结版本身份有误")
            preflight_bundle(d.ROOT, d.read(path))
        pool_view(latest, dict(course, frozen_pool=cfg))
        d.save(HOME / "pool_history" / f"{time.time_ns()}.json", dict(before=previous, after=cfg))
        d.save(m.SELFPLAY, dict(course, frozen_pool=cfg))
    finally:
        lock.close()
