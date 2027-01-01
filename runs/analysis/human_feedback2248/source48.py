"""V2248 offline replay loader. Delegates earlier versions to source31 unchanged.

In the next build/data script import this module as src instead of source31.
For a replay backend call sync_replay(model, meta, backend) after make_backend.
"""
from runs.analysis.human_feedback2248 import registry48 as registry


def _source():
    from runs.analysis.human_feedback2231 import source31
    return source31


def __getattr__(name):
    if name.startswith('__'):
        raise AttributeError(name)
    return getattr(_source(),name)


def get(v=2248,generators=None):
    model,meta,extra=_source().get(v,generators)
    if v==2248:
        if not registry.verified_model(model,meta['manifest']):
            raise ValueError('invalid V2248 replay model')
        if getattr(model.policy,'_guard_mix_prior',None) is None:
            raise ValueError('V2248 replay requires calibrated reset probabilities')
    return model,meta,extra


sync_replay=registry.sync_replay
