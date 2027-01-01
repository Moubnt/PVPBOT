from copy import deepcopy
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from pvpbot2 import full_tactic_policy as policy
from tests.test_sprint_attack_distribution import _schema


@pytest.fixture(scope="module")
def schema():
    return policy.make_full_tactic_schema(_schema(),
        [policy.REQUIRED_FEATURE, policy.GUARD_RESET_FEATURE, "signed_value", "valid"],
        feature_bounds=[[0., 1.], [0., 1.], [-.25, .75], [0., 1.]])


def values():
    return {policy.REQUIRED_FEATURE: 1., policy.GUARD_RESET_FEATURE: 0.,
            "signed_value": .25, "valid": 1.}


def test_compiled_transport_matches_public_exactly(schema):
    compiled = policy.CompiledFullTacticObservation(schema)
    rng = np.random.default_rng(8197)
    for i in range(16):
        prefix = rng.uniform(-1, 1, 8433).astype(np.float32)
        features = values()
        features[policy.REQUIRED_FEATURE] = i % 2
        features[policy.GUARD_RESET_FEATURE] = (i // 2) % 2
        features["signed_value"] = rng.uniform(-.25, .75)
        original = policy.append_full_tactic_observation(prefix, features, schema)
        actual = compiled.append(prefix, features)
        assert actual.dtype == original.dtype == np.float32
        assert actual.tobytes() == original.tobytes()
        assert not np.shares_memory(actual, prefix)


@pytest.mark.parametrize("case", ["missing", "extra", "not_dict", "nan", "inf", "low",
    "high", "w_half", "guard_half", "prefix_shape", "prefix_dtype"])
def test_compiled_retains_every_dynamic_rejection(schema, case):
    compiled = policy.CompiledFullTacticObservation(schema)
    prefix = np.zeros(8433, dtype=np.float32)
    features = values()
    if case == "missing": del features["valid"]
    elif case == "extra": features["unexpected"] = 0.
    elif case == "not_dict": features = tuple(features)
    elif case in ("nan", "inf", "low", "high"):
        features["signed_value"] = {"nan": float("nan"), "inf": float("inf"),
                                     "low": -.251, "high": .751}[case]
    elif case == "w_half": features[policy.REQUIRED_FEATURE] = .5
    elif case == "guard_half": features[policy.GUARD_RESET_FEATURE] = .5
    elif case == "prefix_shape": prefix = prefix[None, :]
    elif case == "prefix_dtype": prefix = prefix.astype(np.float64)
    with pytest.raises(ValueError) as original:
        policy.append_full_tactic_observation(prefix, features, schema)
    with pytest.raises(ValueError) as actual:
        compiled.append(prefix, features)
    assert str(actual.value) == str(original.value)


def test_constructor_validates_once_hot_path_does_not_revalidate(schema, monkeypatch):
    validate = policy.validate_full_tactic_schema
    calls = []
    def counted(value):
        calls.append(value)
        return validate(value)
    monkeypatch.setattr(policy, "validate_full_tactic_schema", counted)
    compiled = policy.CompiledFullTacticObservation(schema)
    assert len(calls) == 1
    for _ in range(3): compiled.append(np.zeros(8433, np.float32), values())
    assert len(calls) == 1
    policy.append_full_tactic_observation(np.zeros(8433, np.float32), values(), schema)
    assert len(calls) == 2
    changed = deepcopy(schema); changed["sha256"] = "wrong"
    with pytest.raises(ValueError, match="fingerprint"):
        policy.CompiledFullTacticObservation(changed)


def test_compiled_layout_is_detached_and_immutable_public_transport_stays_strict(schema):
    external = deepcopy(schema)
    compiled = policy.CompiledFullTacticObservation(external)
    prefix = np.zeros(8433, np.float32)
    expected = compiled.append(prefix, values())
    external["appended_names"][2] = "changed"
    external["feature_bounds"][0][1] = 9.
    assert np.array_equal(expected, compiled.append(prefix, values()))
    with pytest.raises(FrozenInstanceError): compiled.names = ("changed",)
    with pytest.raises(ValueError): compiled.bounds[0, 1] = 9.
    with pytest.raises(ValueError): compiled.bounds.setflags(write=True)
    with pytest.raises(ValueError, match="fingerprint"):
        policy.append_full_tactic_observation(prefix, values(), external)
