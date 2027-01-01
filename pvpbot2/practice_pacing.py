"""Opt-in pacing override for an individual, timed human practice session."""
import json
from pathlib import Path
import re
import time

ROOT=Path(__file__).resolve().parents[1]


def preference(run, root=ROOT):
    if not run:
        return {}
    run=Path(run).resolve()
    match=re.fullmatch(r'(practice_[a-f0-9]{12})_r([0-9]{3,})',run.name)
    if not match or run.parent!=root/'runs/live':
        return {}
    path=root/'runs/training_desk/human_practice'/match[1]/'pacing.json'
    if not path.is_file():
        return {}
    spec=json.loads(path.read_text('utf8'))
    if (spec['session']!=match[1] or int(match[2])<spec['first_round']
            or time.time()>=spec['until']):
        return {}
    if spec['steps'] not in (4096,8192,12288,16384):
        raise ValueError('unsupported human block size')
    return spec


def apply(args, finish_at):
    if (not args.live_human_ppo or not args.record_human_ppo or not finish_at
            or not args.export_first_rollout_diagnostics or args.batches!=1):
        return
    plan=preference(args.output)
    if plan and abs(float(finish_at)-plan['until'])<1.:
        args.steps_per_batch=plan['steps']
        args.human_pacing=plan
