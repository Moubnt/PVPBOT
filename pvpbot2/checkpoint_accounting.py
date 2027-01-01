"""Resolve a fully saved post-update checkpoint, including refresh interruption."""
import hashlib
import json
from pathlib import Path


def completed_training_checkpoint(run, candidate, version):
    run, candidate = Path(run).resolve(), Path(candidate).resolve()
    read = lambda p: json.loads(p.read_text(encoding='utf-8-sig'))
    matches = [p for p in (run/'candidates').glob('*_batch_*')
               if read(p/'manifest.json')['manifest']['policy_version'] == version]
    if len(matches) == 1:
        return matches[0]
    if matches:
        raise ValueError('ambiguous completed training checkpoint')
    # PPO may finish before environment refresh observes F10. In that case
    # train_live saves the complete state as interrupted_N, without batch_N.
    if candidate.parent != run/'candidates' or '_interrupted_' not in candidate.name:
        raise ValueError('missing completed batch checkpoint')
    meta = read(candidate/'manifest.json')
    if (meta['manifest']['policy_version'] != version
            or meta.get('resume_boundary') != 'new_episode_required'
            or not {'model.zip','extra_state.pkl','rng.pkl'} <= set(meta['files'])):
        raise ValueError('interrupted checkpoint is not the completed policy')
    for name, expected in meta['files'].items():
        if Path(name).name != name or hashlib.sha256((candidate/name).read_bytes()).hexdigest() != expected:
            raise ValueError('interrupted checkpoint file mismatch')
    return candidate
