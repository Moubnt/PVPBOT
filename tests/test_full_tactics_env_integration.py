"""Device-free contract tests for the opt-in full-tactic environment hooks.

The manager is a fixture here: its frame-table rules have separate unit tests.
These tests exercise actual environment sampling, dispatch and HP transitions.
"""

from copy import deepcopy
import sys
from types import ModuleType
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import pytest

from pvpbot2.frame_data import FrameData
from pvpbot2.attack_facing_gate import GUARD_ORIGIN_RULE
from pvpbot2.tactic_actions import TACTICS, Tactic
from tests import test_full_pvp_env as env_fixtures


class FixtureFullTactics:
    tactic_count = 15

    def __init__(self, backend, config):
        self.backend = backend
        self.config = deepcopy(config)
        self.attack_ids = set(config.get('verified_attack_animation_ids', ()))
        self.riposte_attack_ids = frozenset()
        self.riposte_receiver_ids = frozenset()
        # This fixture exercises the current manager's joint admission hook;
        # mathematical facing rules are tested with the real manager elsewhere.
        self.attack_facing_rule = deepcopy(GUARD_ORIGIN_RULE)
        self.resets = 0
        self.observations = []
        self.samples = []
        self.submissions = []
        self.masks = []
        self.scope_calls = []
        self.preference_reads = 0
        self.preference_clears = 0
        self.controls = False
        self.constructed_after_base = (
            backend.stage == "D_pvp" and backend.schema is backend._normalization["schema"])
        size = backend.observation_space.shape[0]
        backend.observation_space = gym.spaces.Box(-1, 1, shape=(size + 3,), dtype=np.float32)
        backend.action_space = gym.spaces.MultiDiscrete([9, 3, len(TACTICS)])
        backend._normalization = deepcopy(backend._normalization)
        backend._normalization["schema"]["full_tactics_fixture"] = True
        backend.schema = backend._normalization["schema"]

    def reset(self):
        self.resets += 1
        self.controls = False

    def observe(self, row, control_available):
        self.observations.append((row["sequence"], control_available))
        self.controls = control_available

    def append(self, vector, row):
        assert self.observations[-1][0] == row["sequence"]
        return np.concatenate((vector, np.asarray([.1, .2, .3], dtype=np.float32)))

    def observed_light_candidate(self, own, *, now, control):
        # No measured candidate extension is supplied by this wiring fixture.
        return None

    def sampled_guard_reset_source(self, sample=None, *, row=None):
        return None

    def mask(self, legacy):
        assert len(legacy) == 16
        self.masks.append(legacy.copy())
        # Deliberately aggressive fixture: environment safety must prevent
        # this hook ever running while maintenance/death drain owns control.
        return np.concatenate((legacy[:12], np.ones(15, dtype=bool)))

    def record_sample(self, sample):
        self.samples.append(sample)

    def submit(self, sample, submitted_at):
        self.submissions.append((sample, submitted_at))

    def scope_reason(self, identity, original_reason):
        self.scope_calls.append((identity, original_reason))
        return None if identity in self.config.get("scope_ids", []) else original_reason

    def public_configuration(self):
        return {"fixture": True, **self.config}

    def verify_evidence(self):
        pass

    def preference_context(self):
        self.preference_reads += 1
        return {"confirmed_attacks": (), "verified_attack_animation_ids": ()}

    def clear_preference_confirmations(self):
        self.preference_clears += 1

    def emitted_effect_proof(self):
        return {'clear': True, 'pending': []}


@pytest.fixture(scope="module")
def frames():
    return FrameData.load()


@pytest.fixture
def backend_factory(monkeypatch, frames):
    module = ModuleType("pvpbot2.full_tactics")
    module.FullTactics = FixtureFullTactics
    monkeypatch.setitem(sys.modules, "pvpbot2.full_tactics", module)
    harness = env_fixtures.FullPVPTests()
    harness.frames = frames

    def make(**kwargs):
        return harness.backend(env_fixtures.rows(enemy_death=None), **kwargs)

    yield make
    harness.doCleanups()


def sampled_step(backend, action):
    mask = backend.action_masks()
    backend.record_policy_sample(np.array(action), -.7, .2, mask, "frozen", backend.current.sampled_at + .001)
    return backend.step(np.array(action))


def test_hurt_cleanup_input_is_used_before_frame_and_manager_without_rewriting_raw_row(backend_factory):
    backend=backend_factory(full_tactics_config={})
    manager=backend.full_tactic_manager
    manager.hurt_interrupt_release_version='observed_new_hurt_releases_old_tactics_v1'
    raw=env_fixtures.rows(enemy_death=None)[1]
    raw['input'].update(held=['skill','space'],pending={'skill':'old'})
    original=deepcopy(raw)
    calls=[]
    def cleanup(row,*,control_available):
        calls.append(('cleanup',control_available))
        return {**row,'input':dict(enabled=True,held=['space'],pending={})}
    manager.prepare_hurt_interrupt=cleanup
    observe=manager.observe
    def observed(row,control_available):
        calls.append(('manager',deepcopy(row['input'])))
        return observe(row,control_available)
    manager.observe=observed
    build=backend.observer.build
    def observed_build(*args,**kwargs):
        calls.append(('observer',kwargs['control']))
        return build(*args,**kwargs)
    backend.observer.build=observed_build
    frame=backend._frame(raw)
    assert raw==original and frame.sampled_at==raw['read_ended']
    assert [name for name,_ in calls]==['cleanup','manager','observer']
    assert calls[1][1]['held']==['space'] and not calls[1][1]['pending']
    assert calls[2][1].held_keys==frozenset(['space']) and not calls[2][1].pending


def test_default_is_unchanged_and_explicit_config_appends_after_preserved_prefix(backend_factory):
    legacy = backend_factory()
    full = backend_factory(full_tactics_config={"fixture_config": 1})
    assert legacy.full_tactics is False
    assert legacy.full_tactic_manager is None
    assert legacy.action_space.nvec.tolist() == [9, 3, 4]
    assert legacy.action_masks().shape == (16,)
    manager = full.full_tactic_manager
    assert manager.constructed_after_base
    assert manager.resets == 1
    assert full.action_space.nvec.tolist() == [9, 3, 15]
    assert full.action_masks().shape == (27,)
    np.testing.assert_array_equal(full.current.observation[:-3], legacy.current.observation)
    assert full.observation_space.shape[0] == legacy.observation_space.shape[0] + 3
    assert full.public_configuration()["full_tactics"] == {"fixture": True, "fixture_config": 1}
    assert full.public_configuration()["D_execution"]["tactics"] == list(TACTICS)


@pytest.mark.parametrize("tactic", range(1, 15))
def test_expanded_tactic_reaches_runtime_without_wait_mapping_or_legacy_relabel(backend_factory, tactic):
    backend = backend_factory(full_tactics_config={})
    sampled_step(backend, (0, 0, tactic))
    actual = backend.local.runtime.submissions
    assert len(actual) == 1
    assert actual[0].tactic == tactic
    manager = backend.full_tactic_manager
    assert len(manager.samples) == len(manager.submissions) == 1
    assert manager.samples[0].sampled_action == (0, 0, tactic)
    assert manager.samples[0].action_dimensions == (9, 3, 15)
    assert manager.submissions[0][0] is manager.samples[0]
    assert backend.last_tactic == TACTICS[tactic]
    assert backend.episode_stats[TACTICS[tactic] + "_requests"] == 1
    dispatch = next(row for row in backend.events if row["event"] == "actuator_decision")
    assert dispatch["physical_action"][2] == tactic
    assert dispatch["wait_light_mapping"] is None
    assert dispatch["primitive_direction_only"] == (tactic >= 4)
    assert dispatch["primitive_tactic_input"] == (tactic if tactic < 4 else 0)
    # The real ledger must retain the full original label and full mask.
    assert backend.ledger.transitions[-1].action.sampled_action == (0, 0, tactic)
    assert len(backend.ledger.transitions[-1].action.actual_mask) == 27


@pytest.mark.parametrize("unavailable", ["input", "maintenance", "tail"])
def test_disabled_control_keeps_exactly_three_none_choices_without_extension_override(backend_factory, unavailable):
    backend = backend_factory(full_tactics_config={})
    if unavailable == "input":
        backend.local.row["input"]["enabled"] = False
    elif unavailable == "maintenance":
        backend._learner_recovery = {"fixture": True}
    else:
        backend._tail_active = True
    mask = backend.action_masks()
    assert mask.shape == (27,)
    assert np.flatnonzero(mask).tolist() == [0, 9, 12]
    assert backend.full_tactic_manager.masks == []


def test_disabled_none_preserves_continuous_hp_without_runtime_submission(backend_factory):
    backend = backend_factory(full_tactics_config={})
    backend.local.runtime.state["enabled"] = False
    backend.local.row["input"]["enabled"] = False
    sampled_step(backend, (0, 0, 0))
    assert not backend.local.runtime.submissions
    assert not backend.full_tactic_manager.submissions
    assert backend.full_tactic_manager.observations[-1][1] is False
    assert backend.ledger.transitions[-1].action.sampled_action == (0, 0, 0)


def test_scope_manager_only_handles_existing_rejections_and_does_not_open_unknowns(backend_factory):
    candidate = 987654321
    backend = backend_factory(full_tactics_config={"scope_ids": [candidate]})
    manager = backend.full_tactic_manager
    assert backend._scope_reason(10000000) is None
    assert manager.scope_calls == []
    assert backend._legacy_scope_reason(candidate) == "animation_not_in_verified_table"
    assert backend._scope_reason(candidate) is None
    assert manager.scope_calls == [(candidate, "animation_not_in_verified_table")]
    assert backend._scope_reason(candidate + 1) == "animation_not_in_verified_table"
    assert backend._scope_reason(None) == "animation_identity_unknown"


def test_new_mode_uses_manager_sample_gate_instead_of_legacy_sprint_proof(backend_factory):
    backend = backend_factory(full_tactics_config={})
    backend.sprint_attack_direction_gate = True
    # A deliberately absent old proof would raise if the legacy validation ran.
    backend._sprint_attack_proof = None
    mask = backend.action_masks()
    backend.record_policy_sample(np.array((0, 0, Tactic.HEAVY_TAP)), -.7, .2, mask,
                                 "frozen", backend.current.sampled_at + .001)
    assert len(backend.full_tactic_manager.samples) == 1
    assert not any(row["event"] == "sprint_attack_direction_decision" for row in backend.events)


@pytest.mark.parametrize("tactic", [Tactic.ROLL, Tactic.LIGHT, Tactic.HEAVY_TAP,
                                    Tactic.HEAVY_HOLD, Tactic.GUARD_HOLD])
def test_legacy_confirmation_only_owns_roll_and_light_once(backend_factory, tactic):
    backend = backend_factory(full_tactics_config={}, control_profile="mobile_defense_light",
                              start_protocol="armed_commit_v2", movement_decision_seconds=.25,
                              sprint_decision_seconds=.6, animation_action_contract=True)
    tracker = backend.tactic_confirmation
    with patch.object(tracker, "submit", wraps=tracker.submit) as legacy_submit:
        sampled_step(backend, (0, 0, tactic))
    assert legacy_submit.call_count == int(tactic in (Tactic.ROLL, Tactic.LIGHT))
    assert len(backend.full_tactic_manager.submissions) == 1


def test_full_preference_context_is_consumed_once_after_successful_hp_edge(backend_factory):
    backend = backend_factory(full_tactics_config={}, control_profile="mobile_defense_light",
                              start_protocol="armed_commit_v2", movement_decision_seconds=.25,
                              sprint_decision_seconds=.6, animation_action_contract=True,
                              attack_whiff_cost_hp=50.)
    sampled_step(backend, (0, 0, Tactic.HEAVY_HOLD))
    manager = backend.full_tactic_manager
    assert manager.preference_reads == manager.preference_clears == 1
    assert backend.ledger.transitions[-1].hp_events == ()
    assert backend.ledger.transitions[-1].combat_preference_cost_applied == 0


def test_round_reset_and_stop_clear_new_component_even_when_diagnostic_write_fails(backend_factory):
    backend = backend_factory(full_tactics_config={})
    manager = backend.full_tactic_manager
    backend._clear_round_state()
    assert manager.resets == 2
    with patch.object(backend, "_stop_diagnostics", side_effect=OSError("journal failed")):
        with pytest.raises(OSError, match="journal failed"):
            backend.stop("fixture_failure")
    assert backend.local.stop_reason == "fixture_failure"
    assert not backend.local.runtime.state["enabled"]
    assert manager.resets == 3
