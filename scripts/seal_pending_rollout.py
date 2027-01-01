"""Offline seal/verify tool. --help imports no model, node or input code."""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    seal = modes.add_parser("seal", help="Explicitly audit-convert complete, never-updated D episodes into a new artifact")
    seal.add_argument("--source-run", required=True, type=Path)
    seal.add_argument("--peer-events", required=True, type=Path)
    seal.add_argument("--output", required=True, type=Path)
    seal.add_argument("--audit-diagnostic-conversion", required=True, action="store_true")
    seal.add_argument("--interruption-dir", type=Path)
    seal.add_argument("--checkpoint", type=Path)
    seal.add_argument("--pre-batch-checkpoint", type=Path,
                      help="Required for a later interrupted batch; exact immediately preceding completed update save")
    verify = modes.add_parser("verify", help="Check artifact and original-source hashes; no training or state mutation")
    verify.add_argument("artifact", type=Path)
    verify.add_argument("--checkpoint", type=Path)
    verify.add_argument("--expected-semantics", type=Path, help="JSON containing the exact consumer semantic contract")
    args = parser.parse_args(argv)
    from pvpbot2.pending_rollout import seal_pending_rollout, verify_pending_rollout
    if args.command == "seal":
        result = seal_pending_rollout(args.source_run, args.output, peer_events=args.peer_events,
            audit_diagnostic_conversion=args.audit_diagnostic_conversion,
            interruption_dir=args.interruption_dir, checkpoint=args.checkpoint, pre_batch_checkpoint=args.pre_batch_checkpoint)
        target = args.output
    else:
        expected = None if args.expected_semantics is None else json.loads(args.expected_semantics.read_text(encoding="utf-8"))
        result = verify_pending_rollout(args.artifact, checkpoint=args.checkpoint, expected_semantics=expected)
        target = args.artifact
    print(json.dumps(dict(artifact=str(target.resolve()), state=result["state"], batch_id=result["batch_id"],
        complete_episodes=len(result["closed_episodes"]), steps=result["steps"], dropped_partial_steps=result["dropped_partial_steps"],
        policy_version=result["identity"]["policy_version"], this_command_performed_training=False,
        artifact_optimizer_committed=result["state"] == "consumed",
        source_markers_unchanged=True), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
