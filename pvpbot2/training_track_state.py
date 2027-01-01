"""Separate accounting for sequential learners; global stop remains authoritative."""
import os
from pathlib import Path


def state_path(root):
    root = Path(root).resolve()
    value = os.environ.get('PVPBOT_TRAINING_TRACK_STATE')
    if not value:
        return root / 'runs/当前状态.json'
    path = Path(value).resolve()
    if not path.is_relative_to(root / 'runs/training_tracks') or path.name != 'state.json':
        raise ValueError('training track state must be runs/training_tracks/.../state.json')
    return path
