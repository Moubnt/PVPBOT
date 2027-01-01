from types import SimpleNamespace
import pytest
from scripts.train_live import validate_target_kl_override, apply_target_kl_override


def test_target_kl_is_opt_in_native_attribute_only():
    sentinel = object()
    model = SimpleNamespace(target_kl=.02, policy=sentinel)
    assert apply_target_kl_override(model, None)['after'] == .02
    result = apply_target_kl_override(model, .03)
    assert result['before'] == .02 and model.target_kl == .03
    assert model.policy is sentinel


@pytest.mark.parametrize('mode,value', [('evaluate',.03),('train',0),('train',-1),('train',float('nan')),('train',True)])
def test_invalid_kl_setting_rejected_before_live_start(mode,value):
    with pytest.raises(ValueError):
        validate_target_kl_override(mode,value)
