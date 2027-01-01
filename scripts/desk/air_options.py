"""Replay legal airborne alternatives. No issued inputs or labelled game actions."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts.desk.experience_data import read


def observe_options(run, cases):
    """Check whether a controller that did not press R1 early can still use it.

    Use observed pre-attack states only. Recompute history without the early
    physical press. The resulting proposals never enter a PPO transition, a
    human action log or the return estimator as executed actions.
    """
    if not cases:
        return {}
    import sys
    from pvpbot2.full_pvp_env import FullPVPBackend
    from scripts.desk.human_outcome_data import _reconstruct
    from scripts.desk.experience_data import ROOT
    from scripts.audit_human_capture import physical_edge
    sys.path.insert(0,str(ROOT/'scripts'))
    try:
        from scripts import build_human_clone_dataset as replay
    finally:
        sys.path.pop(0)
    original = FullPVPBackend.action_masks
    load = replay.lines
    shots = {e['light_sequence']:e for e in cases}
    clicks = {(e['round'],e['click_at']) for e in cases}
    found = {}

    def inputs(path):
        rows = load(path)
        if Path(path).name != 'human_inputs.jsonl':
            return rows
        return [e for e in rows if not ((e.get('round'),e['at']) in clicks
                                       and physical_edge(e)==('mouse_left',True))]

    def inspect(self):
        mask=original(self)
        row=self.local.row
        seq=row['sequence']
        e=shots.get(seq)
        if e and mask[14] and row['input']['human_round']==e['round'] and (
                row['read_ended']==e['light_available_at']<e['attack_at']
                and row['slots'][0].get('animation_internal_id')==10202030
                and 'light' not in row['input']['held'] and mask[9]):
            held=frozenset(row['input']['held']) & {'w','a','s','d'}
            direction=replay.DIRECTION_FROM_HELD.get(held)
            if direction is not None and mask[direction]:
                found[seq]=(self.current.observation.copy(),mask.copy(),[direction,0,2])
        return mask

    meta=read(run/'outcome_fit/pair.json')
    with TemporaryDirectory() as tmp, patch.object(FullPVPBackend,'action_masks',inspect), patch.object(replay,'lines',inputs):
        _reconstruct(Path(meta['source']),run/'human_partner',Path(tmp)/'labels',list(range(1,meta['games']+1)))
    return found
