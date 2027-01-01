"""Already-stopping locomotion is optional and must not admit hit/attack states."""
from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from pvpbot2.punish_light_exploration import TimingPrior, digest, validate_config
from pvpbot2.stop_light_execution import TRANSITION_VERSION, validate_source
from tests.test_punish_first_active272 import setup, inputs
from tests.test_stop_light_execution264 import runtime, prepare, observe, light_presses
from tests.test_input_runtime import until


def enabled(setup):
    schema, original = setup
    cfg = deepcopy(original)
    cfg['ready_stop_transition'] = dict(animation_ids=[10026020,10026030], minimum_phase_s=.1,
        source_to_animation_s=.09, evidence='mechanical calibration required before deployment')
    cfg['source_ids'] = sorted(cfg['source_ids'] + [10026020,10026030])
    cfg['sha256'] = digest(cfg)
    return schema, cfg


@pytest.mark.parametrize('body,phase,allowed', [(10026030,.05,False),
    (10026030,.099,False),(10026030,.1,True),(10026030,.2,True),
    (10026020,.2,True),(10022100,.2,False),(5000,.2,False),
    (27032000,.5,False),(27110,.2,False)])
def test_source_is_opt_in_and_past_cancel_lead(setup, body, phase, allowed):
    p, x = inputs(enabled(setup), body, .08)
    x[:, p.indices['self_frame_phase_s_over_3']] = phase / 3
    for result in (p.context(x), p.context(x.cuda()) if torch.cuda.is_available() else p.context(x)):
        assert result['stop_light_source'].tolist() == [allowed] * 3
        assert result['punish_opportunity'].tolist() == [allowed] * 3
    assert p.single_context(x[0].numpy())['stop_light_source'] == allowed
    legacy = TimingPrior(setup[0], setup[1])
    assert not legacy.context(x)['stop_light_source'].any()


def test_ready_transition_uses_its_own_delay_and_replay_agrees(setup):
    p, x = inputs(enabled(setup), 10026030, 0.)
    batch = x[:1].repeat(501, 1)
    batch[:, p.indices['enemy_frame_phase_s_over_3']] = torch.linspace(0, .5, 501) / 3
    scalar = [p.single_context(r.numpy()) for r in batch]
    for values in (batch, batch.cuda() if torch.cuda.is_available() else batch):
        result = p.context(values)
        assert result['punish_opportunity'].tolist() == [r['punish_opportunity'] for r in scalar]
        torch.testing.assert_close(result['punish_strength'].cpu(), torch.tensor([r['punish_strength'] for r in scalar]), atol=2e-6, rtol=1e-5)
    # At .20 enemy phase, the already-stopping .09 delay fits; full run .23 does not.
    x[:, p.indices['enemy_frame_phase_s_over_3']] = .20 / 3
    assert p.context(x)['punish_opportunity'].all()


def test_stale_unknown_or_pending_sources_remain_closed(setup):
    p, x = inputs(enabled(setup), 10026030, .08)
    for name, value in [('self_frame_phase_known',0),('pending_light',1),
                        ('self_age_over_1',.2),('maintenance_active',1),('held_shift',1)]:
        bad = x.clone(); bad[:, p.indices[name]] = value
        assert not p.context(bad)['stop_light_source'].any()


def test_new_request_fires_once_and_legacy_request_rejects_transition(runtime):
    rt = runtime
    action = prepare(rt, body=10026030, held=('space',))
    with pytest.raises(ValueError): validate_source(action.stop_light_source)
    proof = {**action.stop_light_source, 'version': TRANSITION_VERSION}
    action = replace(action, stop_light_source=proof)
    rt.submit(action)
    until(lambda: rt.snapshot()['stop_light_pending'] is not None)
    observe(rt, 10026030, sequence=11, advance=1/30,
            defect=lambda r:r['slots'][0].update(animation_elapsed_seconds=.133334))
    until(lambda: len(light_presses(rt)) == 1)
    assert rt.snapshot()['held'] == ['light','space']


def test_new_request_before_cancel_lead_is_rejected(runtime):
    rt = runtime
    action = prepare(rt, body=10026030, held=('space',))
    observe(rt, 10026030, sequence=11, defect=lambda r:r['slots'][0].update(animation_elapsed_seconds=.05))
    action = replace(action, stop_light_source={**action.stop_light_source,'version':TRANSITION_VERSION})
    rt.submit(action)
    until(lambda:any(e.get('cancel_reason') == 'transition_source_before_light_cancel_lead' for e in rt._audit))
    assert not light_presses(rt)


def test_config_cannot_silently_expand_source_set(setup):
    _, cfg = enabled(setup)
    cfg['ready_stop_transition']['animation_ids'].append(5000)
    cfg['source_ids'].append(5000); cfg['sha256'] = digest(cfg)
    with pytest.raises(ValueError): validate_config(cfg)
