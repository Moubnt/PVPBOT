"""V2251 offline replay loader. Delegates earlier versions to source50 unchanged.

In the next build/data script import this module as src instead of source50.
For a replay backend call sync_replay(model, meta, backend) after make_backend.
"""
from runs.analysis.human_feedback2251 import registry51 as registry


def _source():
    from runs.analysis.human_feedback2250 import source50
    return source50


def __getattr__(name):
    if name.startswith('__'):
        raise AttributeError(name)
    return getattr(_source(),name)


def get(v=2251,generators=None):
    model,meta,extra=_source().get(v,generators)
    if v==2251:
        if not registry.verified_model(model,meta['manifest']):
            raise ValueError('invalid V2251 replay model')
        if getattr(model.policy,'_guard_mix_prior',None) is None:
            raise ValueError('V2251 replay requires calibrated reset probabilities')
    return model,meta,extra


sync_replay=registry.sync_replay
