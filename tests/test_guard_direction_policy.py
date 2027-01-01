"""Synthetic data only. No live capture, registration or policy update."""
from copy import deepcopy
import json
import math
from types import SimpleNamespace

import pytest

from pvpbot2.guard_direction_policy import (
    FORWARD, MAX_CHANGE, GuardDirectionPolicy, context,
)
from pvpbot2.guard_reset_execution import BLOCK_PHASES
from pvpbot2.guard_reset_option import GuardResetOption, INTENT_VERSION


LIGHT = 27032000


def row(source=LIGHT, distance=2., enemy=27111):
    common = dict(valid=True, sample_ended=10., hp=2000, animation_clock_observed=True,
                  animation_duration_seconds=2., animation_speed=1., position_x=0., facing_x=0.)
    own = dict(common, local_id=1, position_z=0., facing_z=1., locked=True,
               lock_target_observed=True, lock_target_handle=2, animation_internal_id=source,
               animation_elapsed_seconds=BLOCK_PHASES[source]-.03)
    foe = dict(common, local_id=2, position_z=distance, facing_z=-1.,
               animation_internal_id=enemy, animation_elapsed_seconds=.4)
    return dict(slots=[own, foe], read_ended=10., sequence=999,
                input=dict(held=["w"], enabled=True), external_gap=False)


def demo(direction=7, game=1, sample=1, source=LIGHT):
    return dict(direction=direction, game=game, sample=sample, x=list(context(row(source), source)))


def policy(d=7, source=LIGHT, seed=99):
    examples = [demo(d, g, source=source) for g in (1, 2, 3)]
    return GuardDirectionPolicy.from_records(examples, seed=seed)


@pytest.mark.parametrize("source", BLOCK_PHASES)
@pytest.mark.parametrize("d", range(1, 9))
def test_all_four_sources_eight_directions_default_and_corroborated(source, d):
    sample = row(source)
    assert GuardDirectionPolicy().choose(sample, source) == (1, FORWARD)
    p = policy(d, source).probabilities(sample, source)
    assert sum(p) == pytest.approx(1.) and p[0] == 0
    assert p[1] >= 1.-MAX_CHANGE and p[d] > 0
    if d == 1:
        assert p == FORWARD
    else:
        assert p[1] < 1 and not any(v for i, v in enumerate(p) if i not in (d, 1))
    other = next(a for a in BLOCK_PHASES if a != source)
    assert policy(d, source).choose(row(other), other) == (1, FORWARD)


def test_single_game_is_local_and_duplicate_frames_add_no_weight():
    examples = [demo(4, 2, sample=s) for s in range(1, 31)] + [demo(7, 1)]
    single = GuardDirectionPolicy.from_records(examples)
    p = single.probabilities(row(), LIGHT)
    assert 0 < p[4] == p[7] < .023
    assert single.probabilities(row(distance=2.6), LIGHT) == FORWARD
    assert single.probabilities(row(enemy=27110), LIGHT) == FORWARD
    examples.append(demo(4, 3))
    observed = GuardDirectionPolicy.from_records(examples).probabilities(row(), LIGHT)
    reference = GuardDirectionPolicy.from_records([examples[0], *examples[-2:]]).probabilities(row(), LIGHT)
    assert observed == reference and observed[4] > observed[7] > 0


def test_multiple_directions_share_limited_mass():
    examples = [demo(d, g, sample=d) for d in (2, 3, 7, 8) for g in range(1, 25)]
    p = GuardDirectionPolicy.from_records(examples).probabilities(row(), LIGHT)
    assert 0 < sum(p[2:]) <= MAX_CHANGE
    assert p[2] == p[3] == p[7] == p[8]
    assert p[4] == p[5] == p[6] == 0


def test_no_directional_tail_on_distant_or_unrelated_opponent():
    model = policy()
    assert model.probabilities(row(distance=2.3), LIGHT)[7] > 0
    assert model.probabilities(row(distance=7.), LIGHT) == FORWARD
    assert model.probabilities(row(enemy=5001), LIGHT) == FORWARD
    turned = row()
    turned["slots"][0]["facing_z"] = -1.
    assert model.probabilities(turned, LIGHT) == FORWARD
    late = row()
    late["slots"][1]["animation_elapsed_seconds"] = .79
    assert model.probabilities(late, LIGHT) == FORWARD


@pytest.mark.parametrize("target,field,value", [
    ("row", "read_ended", 10.1), ("row", "external_gap", True), ("row", "missed_slots", 1),
    ("own", "locked", False), ("own", "lock_target_observed", False),
    ("own", "lock_target_handle", 42), ("own", "animation_speed", .3),
    ("own", "animation_clock_companion", {"animation_id": 10019001}),
    ("own", "animation_elapsed_seconds", .1), ("own", "animation_elapsed_seconds", .9),
    ("own", "animation_clock_observed", False), ("own", "animation_internal_id", 27032010),
    ("foe", "hp", 0), ("foe", "valid", False), ("foe", "position_z", 0),
    ("foe", "position_x", float("nan")), ("foe", "facing_x", None),
    ("foe", "animation_internal_id", None), ("foe", "read_errors", {"animation": "gap"}),
])
def test_bad_or_late_evidence_falls_back(target, field, value):
    r = row()
    dict(row=r, own=r["slots"][0], foe=r["slots"][1])[target][field] = value
    assert context(r, LIGHT) is None
    assert policy().choose(r, LIGHT) == (1, FORWARD)


def test_no_dependence_on_input_history_or_future_labels_and_no_mutation():
    r = row()
    original = deepcopy(r)
    before = policy().probabilities(r, LIGHT)
    assert r == original
    r.update(outcome="loss", reward=-10, next_animation=0, sequence=10000)
    r["input"].update(held=["a", "guard"], human_os_held=["d", "s"], human_round=5)
    assert policy().probabilities(r, LIGHT) == before


def test_load_integration_and_same_seed_replay(tmp_path):
    current = policy()
    path = tmp_path/"guard.json"
    path.write_text(json.dumps(current.export()), encoding="utf8")
    loaded = GuardDirectionPolicy.load(path, seed=99)
    execution = SimpleNamespace(wait=None, allow_directional=False)
    runtime = SimpleNamespace(_guard_reset_execution=execution)
    local = SimpleNamespace(runtime=runtime)
    manager = SimpleNamespace(backend=SimpleNamespace(local=local),
                              sampled_guard_reset_source=lambda sample=None, row=None: None)
    option = GuardResetOption(manager, version=INTENT_VERSION)
    option.enable_direction_policy(loaded)
    assert execution.allow_directional
    observed = []
    for _ in range(100):
        d, p = option._choose_direction(row(), LIGHT)
        assert (d, tuple(p)) == current.choose(row(), LIGHT)
        assert math.isclose(sum(p), 1.) and p[d] > 0
        observed.append(d)
    assert set(observed) == {1, 7}


def test_schema_digest_duplicate_and_unsupported_labels(tmp_path):
    artifact = policy().export()
    artifact["records"][0]["direction"] = 5
    path = tmp_path/"guard.json"
    path.write_text(json.dumps(artifact), encoding="utf8")
    with pytest.raises(ValueError):
        GuardDirectionPolicy.load(path)
    with pytest.raises(ValueError):
        GuardDirectionPolicy.from_records([demo(), demo()])
    for item in (demo(0), demo(9), demo(True), demo(game=25), dict(demo(), future=1),
                 dict(demo(), x=[1]), dict(demo(), x=[LIGHT, 3, .5, float("nan"), 0, 0])):
        with pytest.raises(ValueError):
            GuardDirectionPolicy.from_records([item])
