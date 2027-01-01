"""The optional fit is confined to eligible neutral stop-light choices."""
from copy import deepcopy

import pytest
import torch

from pvpbot2.animation_categories import AnimationVocabulary
from pvpbot2.punish_light_exploration import TimingPrior, digest, validate_config
from pvpbot2.stop_spacing import VERSION, validate_fit
from tests.test_punish_first_active272 import setup, inputs


def config(setup):
    cfg = deepcopy(setup[1])
    cfg['stop_spacing'] = dict(version=VERSION, source_sha='a'*64, begin=4.5, end=5.5, offset=-1.5)
    cfg['sha256'] = digest(cfg)
    return cfg


def test_receipt(setup):
    cfg = config(setup)
    assert validate_config(cfg) == cfg
    cfg['stop_spacing']['offset'] = -1.
    with pytest.raises(ValueError):
        validate_config(cfg)
    for key, val in [('begin', 6), ('end', 4.5), ('source_sha','x'*64),
                     ('offset', 1.), ('offset', float('nan')), ('offset', -9.)]:
        with pytest.raises(ValueError):
            validate_fit({**cfg['stop_spacing'], key:val})


@pytest.mark.parametrize('body', [10000000, 10020210, 5000, 27110, 27032000])
def test_timing_and_distance_scope(setup, body):
    schema,_ = setup
    old, original = inputs(setup, body, .09, sprint=False)
    q = TimingPrior(schema,config(setup))
    vocab = AnimationVocabulary.from_manifest(schema['prefix_schema']['vocabulary'])
    x = original[:1].repeat(11, 1)
    x[:, q.indices['position_valid']] = x[:, q.indices['velocity_valid']] = 1.
    x[:, q.indices['distance_over_20']] = .3
    x[:, q.indices['forward_over_20']] = .3
    token = q.cat['animation_history_30_enemy_animation_internal_id_token']
    x[:, token] = vocab.token(10000000)
    x[1, q.indices['distance_over_20']] = .25
    x[2, q.indices['distance_over_20']] = .2
    x[3, q.indices['relative_forward_speed_over_15']] = -10./15
    x[4, q.indices['velocity_valid']] = 0
    x[5, q.indices['position_valid']] = 0
    x[6, q.indices['enemy_age_over_1']] = .08
    x[7, q.indices['relative_forward_speed_over_15']] = float('nan')
    for j,v in enumerate([10020210,27032000,27032210],8):
        x[j, token] = vocab.token(v)
    before, after = old.context(x), q.context(x)
    for k in before:
        assert torch.equal(before[k], after[k])
    expect = [-1.5, -.75] + [0.]*9 if body in (10000000,10020210) else [0.]*11
    delta = after['stop_light_delta']
    assert torch.allclose(delta, torch.tensor(expect))
    assert torch.allclose(delta,torch.cat([q.context(row[None])['stop_light_delta'] for row in x]))
