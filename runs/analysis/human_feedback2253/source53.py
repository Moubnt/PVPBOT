"""V2253 offline replay loader. Delegates earlier versions to source52 unchanged.

In the next build/data script import this module as src instead of source52.
For a replay backend call sync_replay(model, meta, backend) after make_backend.
"""
from runs.analysis.human_feedback2253 import registry53 as registry


def _source():
    from runs.analysis.human_feedback2252 import source52
    return source52


def __getattr__(name):
    if name.startswith('__'):
        raise AttributeError(name)
    return getattr(_source(),name)


def get(v=2253,generators=None):
    model,meta,extra=_source().get(v,generators)
    if v==2253:
        if not registry.verified_model(model,meta['manifest']):
            raise ValueError('invalid V2253 replay model')
        if getattr(model.policy,'_guard_mix_prior',None) is None:
            raise ValueError('V2253 replay requires calibrated reset probabilities')
    return model,meta,extra


sync_replay=registry.sync_replay
