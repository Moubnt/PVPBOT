"""Continuous running across same-animation phase wraps. Optional advice only."""
from .ground30_v10 import *
from . import ground30_v10 as v10


def stride_contract():
    parent = initiative_contract()
    return dict(version='mirror_ground30_v11', base=parent['base'],
                source=sha256(Path(__file__).read_bytes() + bytes.fromhex(parent['source'])).hexdigest())


class StrideAdapter(InitiativeAdapter):
    def _scenes(self, x):
        result = super()._scenes(x)
        # The engine can restart a looping sprint without a new sprint input.
        # When that happens the current phase alone cannot identify entry.
        # Retain the older history-based run classification for just that bin.
        wraps = [k for k, hint in enumerate(result) if hint[7] and x[k, -1] == 1]
        if wraps:
            prior = ReachAdapter._scenes(self, x[wraps, :-2])
            for k, old in zip(wraps, prior):
                hint = result[k]
                result[k] = (*hint[:7], old[7], hint[8])
        return result


class GroundTiming(v10.GroundTiming):
    def __init__(self, schema, config):
        if config['ground30'] != stride_contract():
            super().__init__(schema, config)
            return
        parent = dict(config, ground30=initiative_contract())
        parent['sha256'] = digest(parent)
        super().__init__(schema, parent)
        self.config = config
        self.edges = StrideAdapter(schema, config['pursuit70'])
