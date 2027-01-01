"""Host PPO with physical demonstrations. Recording video remains opt-in."""

import json
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path

from . import desk_mirror as mirror
from . import desk_session as s
from . import training_desk as d
from .input_runtime import WindowsControlMutex

HOME = d.STATE / "human_practice"
CURRENT = HOME / "session.json"
LAST = HOME / "latest.json"
RECORDED = HOME / "recorded_source.json"


def source_for(choice):
    if choice == "recorded":
        pin = d.read(RECORDED)
        path = Path(pin["checkpoint"]).resolve(strict=True)
        root = (d.ROOT / "runs/verified").resolve(strict=True)
        if not path.is_relative_to(root) or not pin.get("manifest_sha256"):
            raise ValueError("录制陪练须使用已留存且有校验值的版本")
        return path, pin["version"], pin["manifest_sha256"]
    if choice == "approved":
        pin = d.read(d.ROOT / "runs/verified/mirror_user_v1700.json")
        if pin["version"] != 1700 or not pin["user_approved"]:
            raise ValueError("缺少认可版本 v1700")
        return Path(pin["checkpoint"]), pin["version"], pin["manifest_sha256"]
    if choice not in ("practice", "latest"):
        raise ValueError("人工训练起点无效")
    row = d.read(LAST if choice == "practice" else s.LATEST)
    return Path(row["checkpoint"]), row["version"], row.get("manifest_sha256")


def command(source, run, course, *, validate=False, recording=False):
    """Use the same full tactics, timing, reward and native optimizer as the host."""
    ctl = d.legacy()
    import run_duel_selfplay as duel

    args = ctl.old.build_batch_args(source, run, 1, batches=1, skip_initial=True)
    for flag in (
        "--export-first-rollout-diagnostics",
        "--opponent-opening-flame-spear",
        "--post-opening-spacing",
        "--post-run-analysis",
    ):
        if flag in args:
            args.remove(flag)
    fields = {
        "--configuration": s.learner_configuration(source, s.opponent_assets(d.MIRROR)),
        "--opponent-style": "human335_v1",
        "--episodes": 0,
        "--defense-seconds": 180,
        "--max-round-seconds": 240,
        "--steps-per-batch": course["steps_per_batch"],
        "--movement-decision-seconds": course.get("movement_decision_seconds", 0.3),
        "--seed": uuid.uuid4().int % (2**31 - 1),
        "--gae-lambda": course["gae_lambda"],
        "--roll-timing-config": s.learner_roll_configuration(source,d.read(duel.PLAN)["roll_timing_configuration"]),
        "--attack-whiff-cost-hp": 80,
    }
    for flag, value in fields.items():
        if flag in args:
            args[args.index(flag) + 1] = str(value)
        else:
            args.extend([flag, str(value)])
    args.append("--live-human-ppo")
    if recording:
        args.append("--record-human-ppo")
    if validate:
        args.append("--validate-only")
    return [d.PYTHON, *args]


def tally(run):
    path = run / "episodes.jsonl"
    rows = []
    if path.is_file():
        with path.open("rb") as stream:
            rows = [json.loads(line) for line in stream if line.endswith(b"\n")]
    if any(r.get("opponent_style") != "human335_v1" for r in rows):
        raise ValueError("人工陪练中出现其他对手")
    return dict(
        games=len(rows),
        wins=sum(r.get("outcome") == "win" for r in rows),
        losses=sum(r.get("outcome") == "loss" for r in rows),
        steps=sum(r.get("steps", 0) for r in rows),
    )


def check_update(run, before, *, recording=False):
    data = d.read(run / "run_summary.json")
    batches = data.get("training_batches", [])
    if (
        data.get("status") != "stopped_after_bounded_run"
        or data.get("error")
        or len(batches) != 1
        or not batches[0]["rollout"].get("optimizer_completed")
        or data.get("evaluations")
        or (not recording and (run / "learner/review.mp4").exists())
    ):
        raise RuntimeError(
            str(data.get("error") or data.get("last_stop_reason") or "人工训练未完成完整更新")
        )
    path = Path(data["latest_recoverable_candidate"]).resolve(strict=True)
    if path.parent != run / "candidates":
        raise ValueError("人工训练输出与本轮不符")
    info = d.legacy().verify_checkpoint(path)
    games = tally(run)
    if (
        not games["games"]
        or info["policy_version"] != before + 1
        or batches[0].get("policy_version") != before + 1
    ):
        raise ValueError("人工更新缺少对局或版本不连续")
    return dict(
        checkpoint=str(path),
        manifest_sha256=info["manifest_sha256"],
        version=before + 1,
        run=str(run),
        updated=time.time(),
        **games,
    )


def merge_demonstration(co, out, record, update, log):
    """Both controllers must be released. Publish only a fully verified sibling."""
    folder = out/'human_partner'
    source = Path(record['checkpoint'])
    target = out/'joint_candidate'
    def offline(args):
        with log.open('a',encoding='utf8') as stream:
            code = subprocess.run([d.PYTHON,'-X','utf8','-u',*map(str,args)],cwd=d.ROOT,
                stdout=stream,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW).returncode
        co.guard()
        if code:
            raise RuntimeError(f"真人示范未通过校验，已单独保留主机更新。详情见 {log}")
    co.guard()
    update(phase="回收真人操作", ppo_checkpoint=str(source), ppo_version=record['version'])
    if not (folder/'collection.json').exists():
        offline(['scripts/collect_human_capture.py',out])
    update(phase="学习真人示范")
    if not (target/'human_update.json').exists():
        offline(['scripts/learn_human_practice.py','--run',out,'--source',source,
                 '--data',out/'demo_labels','--out',target])
    proof = d.read(target/'human_update.json')
    info = d.legacy().verify_checkpoint(target)
    if (proof != d.read(target/'manifest.json')['manifest']['human_practice_update']
            or proof['run']!=out.name or Path(proof['ppo_checkpoint'])!=source
            or proof['ppo_sha256']!=record['manifest_sha256'] or proof['ppo_steps']!=record['steps']
            or proof['demo_rows']<=0 or proof['actor_steps']<=0
            or not proof['critic_unchanged'] or not proof['ppo_adam_unchanged']
            or info['policy_version']!=record['version']+1):
        raise ValueError('人工更新与本轮实战不一致')
    return dict(record, ppo_checkpoint=str(source), ppo_version=record['version'],
                checkpoint=str(target), version=info['policy_version'], manifest_sha256=info['manifest_sha256'],
                demo_rows=proof['demo_rows'], demo_steps=proof['actor_steps'], demo_metrics=proof['metrics'],
                updated=time.time())


def run(co, opts, choice, cold, clicked_stop=None, worker_resume=None):
    lock = WindowsControlMutex("Global\\PVPBOT2_DESK_SESSION_V1")
    lock.acquire()
    key = "practice_" + uuid.uuid4().hex[:12]
    folder = HOME / key
    state = dict(
        session=key,
        desk_job=co.desk_job,
        phase="核验双机",
        started=time.time(),
        pid=os.getpid(),
        target=opts["rounds"],
        completed=0,
        results=[],
        deadline=co.deadline,
        recording=choice=="recorded",
    )

    def update(**fields):
        state.update(updated=time.time(), **fields)
        d.save(folder / "session.json", state)
        d.save(CURRENT, state)

    try:
        ctl = d.legacy()
        if clicked_stop is not None:
            s.resume_clicked_stop(co, clicked_stop)
        if worker_resume is not None:
            s.resume_stopped_worker(co, worker_resume)
        co.guard()
        prior = d.read(s.CURRENT)
        if (
            not prior.get("ended")
            or d.read(d.ROOT / "runs/当前状态.json").get("automatic_training_hold")
            or d.selected_weapons() != [d.MIRROR, d.MIRROR]
        ):
            raise RuntimeError("请先结束双机自训并确认小刺内战配置")
        resume = getattr(co,"practice_resume_sha",None)
        if resume and (choice != "recorded" or not d.read(LAST).get("recording")):
            raise ValueError("只能续接已保存的录制陪练分支")
        source, v, digest = source_for("practice" if resume else choice)
        expected = resume or getattr(co,"practice_source_sha",None)
        if expected and digest != expected:
            raise ValueError("人工陪练版本已变化")
        info = ctl.verify_checkpoint(source)
        if info["policy_version"] != v or (digest and info["manifest_sha256"] != digest):
            raise ValueError("起始版本校验失败")
        course = d.read(mirror.SELFPLAY)
        if resume and co.deadline and co.deadline-time.time() <= 14*60:
            # Bound exposure to another disconnect in a short, resumed practice.
            course = dict(course, steps_per_batch=min(4096,course["steps_per_batch"]))
            update(recovery_steps_per_batch=course["steps_per_batch"])
        co.expected_max_hp = course["expected_max_hp"]
        outcomes = getattr(co, "practice_outcomes", False)
        paired = course.get("paired_sampling") is True and not outcomes
        if outcomes and not state["recording"]:
            raise ValueError("双侧收益训练需要双端记录")
        co.ds_recovery_enabled = opts["ds_fault"]
        update(model=v, source=str(source), initial=v, initial_sha256=info["manifest_sha256"],
               branch=key, automatic_promotion=False, learning_demonstrations=paired,
               bilateral_outcomes=outcomes)
        ctl.assert_no_local_controller()
        ctl.authenticated_peer()
        series = None
        if outcomes:
            from .desk_human_outcomes import Series
            series = Series(co,folder,update)
            if getattr(co,'outcome_bootstrap',None):
                prior = d.read(LAST)
                if (not prior.get('bilateral_outcomes') or prior['run']!=co.outcome_bootstrap
                        or prior['manifest_sha256']!=resume or prior['automatic_promotion']):
                    raise ValueError('首批人工陪练已变化')
                prior['parent_sha256']=ctl.verify_checkpoint(Path(prior['parent']))['manifest_sha256']
                nxt = series.after(prior)
                d.save(LAST,series.training_parent)
                source, v = Path(nxt['checkpoint']), nxt['version']
                update(initial_ppo=prior,model=v,source=str(source))
            course = dict(course,steps_per_batch=min(4096,course["steps_per_batch"]))
            update(block_steps=course['steps_per_batch'])
        if cold:
            from scripts.desk.room import Room

            update(phase="重开双机并入房")
            Room(co).prepare()
        for number in range(1, state["target"] + 1):
            co.guard()
            if number > 1 and co.deadline and time.time()+100 >= co.deadline:
                update(boundary_stop="剩余时间不足以准备新一轮，已在本轮结算后收尾")
                break
            if reason := co.boundary_stop():
                update(boundary_stop=reason)
                break
            if shutil.disk_usage(d.ROOT).free < s.MIN_FREE_GIB * 2**30:
                raise RuntimeError("D 盘低于训练预留值")
            out = d.ROOT / "runs/live" / f"{key}_r{number:03}"
            update(round=number, phase="核验双机", games=0, wins=0, losses=0, steps=0, live_run=str(out),
                   model=v,source=str(source))
            for attempt in range(3):
                co.guard()
                try:
                    suffix = "" if attempt==0 else f"_retry{attempt}"
                    s.ready(co, folder / f"ready_{number}{suffix}")
                    break
                except RuntimeError as error:
                    if str(error)!="game_environment_probe_relative_position_mismatch" or attempt>=2:
                        raise
                    update(phase="重新核验双机位置",position_retry=attempt+1)
            co.guard()
            if reason := co.boundary_stop():
                update(boundary_stop=reason)
                break
            cmd = command(source, out, course, recording=state["recording"])
            if outcomes:
                cmd.append("--export-first-rollout-diagnostics")
            env = dict(os.environ, PVPBOT_DESK_NOTIFICATIONS="managed")
            # Match the mechanical trainer's scheduling class during live play.
            # Keep an explicit override and the normal process teardown.
            env.setdefault("PVPBOT2_TRAINER_PRIORITY", "above_normal")
            env["PVPBOT2_HUMAN_SAMPLE_HANDOFF"] = "1"
            env.pop("PVPBOT_HUMAN_DEMONSTRATION",None)
            if paired or outcomes:
                env["PVPBOT_HUMAN_DEMONSTRATION"]="1"
            env.pop("PVPBOT_HUMAN_FINISH_AT",None)
            if co.deadline:
                env["PVPBOT_HUMAN_FINISH_AT"] = str(co.deadline)
            env.pop("PVPBOT_TRAINING_ALTERNATE_FROZEN_BUNDLE", None)
            env.pop("PVPBOT_TRAINING_START_DISTANCES_M", None)
            with (folder / f"{number}.log").open("w", encoding="utf-8") as log:
                child = subprocess.Popen(
                    cmd,
                    cwd=d.ROOT,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
                try:
                    while child.poll() is None:
                        co.guard()
                        if shutil.disk_usage(d.ROOT).free < s.MIN_FREE_GIB * 2**30:
                            raise RuntimeError("D 盘余量不足")
                        stream = out/"transitions.jsonl"
                        update(
                            phase="人工陪练中" if stream.exists() and stream.stat().st_size else "等待开局提示音",
                            **tally(out),
                        )
                        time.sleep(1)
                finally:
                    if child.poll() is None:
                        (d.ROOT / "runs/STOP").touch(exist_ok=True)
                        child.wait()
            co.guard()
            ctl.assert_local_release(out)
            ctl.authenticated_peer(out)
            if child.returncode:
                raise RuntimeError("人工陪练中断，请检查 " + str(d.ROOT / "runs/jobs" / out.name))
            record = check_update(out, v, recording=state["recording"])
            if outcomes:
                record.update(bilateral_outcomes=True,outcome_status="pending",
                              parent_sha256=ctl.verify_checkpoint(source)['manifest_sha256'])
            if paired:
                d.save(out/'host_only.json',record)
                record=merge_demonstration(co,out,record,update,folder/f"{number}_demonstration.log")
                co.guard()
            record.update(branch=key, parent=str(source), parent_version=v,
                          recording=state["recording"], automatic_promotion=False)
            if outcomes:
                d.save(out/'host_only.json',record)
                nxt = series.after(record)
                d.save(LAST,series.training_parent)
                source, v = Path(nxt['checkpoint']), nxt['version']
            else:
                d.save(LAST,record)
                source, v = Path(record["checkpoint"]), record["version"]
            state["results"].append(record)
            update(phase="本轮结算", completed=number, model=v, **tally(out))
            if opts["ds_round"]:
                event = dict(
                    event="人工陪练完成",
                    轮次=number,
                    对局模型=record['parent_version'],
                    主机更新版本=record['version'],
                    下轮起点=v,
                    场数=record["games"],
                    主机胜=record["wins"],
                    主机负=record["losses"],
                )
                if outcomes:
                    meta=d.read(Path(record['paired_file']).with_suffix('.json'))
                    event.update(学习方式="按双侧换血结果评估合法选择，不使用克隆标签",
                                 双侧归档局数=meta['games'],收益留出局数=meta['validation_games'],
                                 真人侧原始可选样本数=sum(row['choices'] for row in meta['samples_by_game']
                                                           if row['side']==1 and not row['validation']))
                elif paired:
                    event['真人示范步数']=record.get('demo_rows',0)
                try:
                    advice = d.desk_assistant.advise(d.KEY, event, ["report"])
                except Exception as error:
                    advice = dict(error=d.desk_assistant.failure_reason(error))
                co.note(dict(event="人工陪练监查", **advice))
                update(last_advice=advice)
        update(phase="已完成", ended=time.time())
        if opts["push_done"]:
            s.push("人工陪练完成", f"已更新 {state['completed']} 轮，人工分支 v{v}")
        return state
    except Exception as exc:
        stopped = isinstance(exc, InterruptedError) or d.legacy().stop_reason(d.ROOT)
        update(phase="已停止" if stopped else "训练异常", error=str(exc), ended=time.time())
        if not stopped:
            if opts["ds_fault"]:
                co.ask(dict(event="人工陪练中断", 原因=str(exc)[:180]), ["report"], "report")
            if opts["push_fault"]:
                s.push("人工陪练中断", str(exc)[:180])
        raise
    finally:
        lock.close()
