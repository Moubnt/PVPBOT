"""Score closed real bouts. Runs only after both input controllers have exited."""
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--prior", type=Path, nargs="*", default=[])
    p.add_argument("--replay-manifest", type=Path)
    p.add_argument("--archive-only", action="store_true")
    args = p.parse_args()
    from scripts.desk.human_outcome_data import build_batch
    from scripts.desk.experience_data import read, require, sha
    from scripts.desk.outcome_estimates import dataset, prepare, save
    run = args.run.resolve()
    work = run / "outcome_fit"
    data = work / "pair.npz"
    summary = read(run / "run_summary.json")
    require(Path(summary["latest_recoverable_candidate"]).resolve() == args.parent.resolve(),
            "the PPO parent belongs to another run")
    if not data.is_file():
        build_batch(run, args.source, data)
    meta = read(data.with_suffix(".json"))
    require(meta["run"] == str(run) and meta["source_sha256"] == sha(args.source/"manifest.json")
            and meta["sha256"] == sha(data), "changed human capture")
    if args.archive_only:
        return
    from pvpbot2.practice_pacing import preference
    plan=preference(run)
    if plan.get('defer_auxiliary'):
        save(work/"deferred.json",dict(reason="human_prefers_continuous_play",
             source=str(args.source),parent=str(args.parent),pair=str(data),
             prior=[str(x) for x in args.prior],session=plan['session']))
        return
    paths = [x.resolve() for x in args.prior] + [data]
    if args.replay_manifest:
        from scripts.desk.human_review_pool import review_sources
        paths = review_sources(args.replay_manifest, paths, work, ROOT)
    from scripts.desk.human_transfer import prepare_views
    paths = prepare_views(paths, work)
    schema = read(args.parent / "manifest.json")["normalization"]["config"]["schema"]
    estimate_paths=paths
    if args.replay_manifest:
        from scripts.desk.human_review_pool import add_exam_returns
        estimate_paths=add_exam_returns(args.replay_manifest,paths,ROOT)
    d = dataset(estimate_paths, schema)
    train = ~d["validation"]
    games = len(set(d["game_id"][train]))
    if games < 6 or not d["validation"].any():
        save(work/"deferred.json", dict(training_games=games, reason="await_more_closed_games"))
        return
    if set(d["side"][train]) != {0, 1} or not (d["origin"][train] == "physical_edge").any():
        save(work/"deferred.json", dict(training_games=games, reason="no_verified_physical_actions"))
        return
    ptx = ROOT / "runs/analysis/mirror_ab_1218/kernel/rbf.ptx"
    if args.replay_manifest:
        from scripts.desk import host_outcome_choices
        cache=args.replay_manifest.resolve().parent/'host_cache'
        cache.mkdir(exist_ok=True)
        host_outcome_choices.build(paths,work,cache=cache)
    prepare(d, work, ptx, local_only=bool(args.replay_manifest))
    from scripts.desk.outcome_candidate import build
    # Only a timed practice session with signed exchanges on both sides may
    # opt into the same source balancing as the December 21 offline trial.
    power = plan.get('balance_power', 0.)
    if type(power) not in (int, float) or not 0 <= power <= 1 or (power and not args.replay_manifest):
        raise ValueError("invalid bilateral balance setting")
    try:
        build(args.parent.resolve(), work, run/"outcome_candidate", balance_power=power)
    except ValueError as exc:
        if str(exc) not in ("insufficient distinct supported choices",
                            "no admissible small auxiliary improvement"):
            raise
        save(work/"deferred.json", dict(training_games=games, reason=str(exc)))


if __name__ == "__main__":
    main()
