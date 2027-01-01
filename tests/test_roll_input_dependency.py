"""Pure provenance/perturbation boundaries; no model inference or optimization."""
import unittest
import json
from pathlib import Path
import tempfile

import numpy as np

from scripts.audit_roll_input_dependency import (control_from_row, fixed_trial_permutation,
    permute_enemy_history, update_last_request, EpisodePrimitiveReplay, selected_execution_events,
    replay_actuator_configuration, SUPPORTED_LIVE_ENV, SUPPORTED_LIVE_ENV_V2, digest, ROOT)
from pvpbot2.roll_primitive import FixedForwardRollPrimitive


class RollInputDependencyTests(unittest.TestCase):
    @staticmethod
    def execution(action_id='e:1:a0', *, sampled=.99, submitted=1., producer=None, action=(0, 0, 1)):
        producer = producer or FixedForwardRollPrimitive()
        sample = dict(action_id=action_id, sampled_action=list(action), sampled_at=sampled,
                      actual_mask=[True]*16, log_probability=-.4)
        event = dict(event='actuator_decision', at=submitted+.001, submitted_at=submitted,
                     actuator_version=producer.actuator_version, **{k:sample[k] for k in
                     ('action_id','sampled_action','actual_mask','log_probability')},
                     primitive=producer.resolve(action[0], action[2], now=submitted).as_dict())
        return sample, event

    def test_v2_pending_uses_prior_execution_and_never_a_future_start(self):
        replay = EpisodePrimitiveReplay(FixedForwardRollPrimitive().configuration())
        row = dict(read_ended=.98, input=dict(enabled=True, held=[], pending={}))
        self.assertNotIn('roll', control_from_row(row, primitive=replay.state).pending)
        action, event = self.execution()
        replay.consume(action, event)
        self.assertNotIn('roll', control_from_row(row, primitive=replay.state).pending)
        row['read_ended'] = 1.05
        self.assertIn('roll', control_from_row(row, primitive=replay.state).pending)
        row['read_ended'] = 1.1
        self.assertNotIn('roll', control_from_row(row, primitive=replay.state).pending)

    def test_v2_terminal_control_precedes_pause_and_next_trial_reset(self):
        replay = EpisodePrimitiveReplay(FixedForwardRollPrimitive().configuration())
        action, event = self.execution()
        replay.consume(action, event)
        terminal = dict(read_ended=1.05, input=dict(enabled=True, held=['w'], pending={}))
        final = control_from_row(terminal, primitive=replay.state)
        replay.close_after_final()
        self.assertIn('roll', final.pending)
        next_trial = dict(read_ended=1.06, input=dict(enabled=True, held=[], pending={}))
        self.assertNotIn('roll', control_from_row(next_trial, primitive=replay.state).pending)
        self.assertIsNone(replay.last_event_id)

    def test_v2_requires_actual_matching_evidence_and_does_not_guess(self):
        action, event = self.execution()
        for change in (None, {'actual_mask': [False]*16}, {'actuator_version': 'unknown'},
                       {'submitted_at': .98}, {'primitive': {**event['primitive'], 'deadline': 2.}}):
            replay = EpisodePrimitiveReplay(FixedForwardRollPrimitive().configuration())
            bad = None if change is None else {**event, **change}
            with self.subTest(change=change), self.assertRaises(ValueError):
                replay.consume(action, bad)

    def test_policy_mode_is_available_before_evaluation_summary_is_written(self):
        with tempfile.TemporaryDirectory() as temp:
            rows = [dict(event='execution_mode', mode='evaluation', policy_kind='noop'),
                    dict(event='episode_started', episode_id='e:1'),
                    dict(event='execution_mode', mode='training'),
                    dict(event='episode_started', episode_id='e:2')]
            (Path(temp)/'events.jsonl').write_text('\n'.join(json.dumps(row) for row in rows), encoding='utf8')
            _, kinds, _ = selected_execution_events(temp, {'e:1','e:2'})
            self.assertEqual(kinds, {'e:1':'noop', 'e:2':'model'})

    def test_actual_configuration_must_belong_to_current_run_not_resume_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = dict(run_id='current', code_sha256={'pvpbot2/live_env.py':SUPPORTED_LIVE_ENV_V2,
                'pvpbot2/roll_primitive.py':digest(ROOT/'pvpbot2/roll_primitive.py')})
            (root/'configuration.json').write_text(json.dumps(config), encoding='utf8')
            path = root/'candidates'/'initial'/'manifest.json';path.parent.mkdir(parents=True)
            metadata = {**config, 'run_id':'old_resume_source', 'actual_live_configuration':{
                'actuator':FixedForwardRollPrimitive().configuration() | {'enabled':True}}}
            path.write_text(json.dumps({'manifest':metadata}), encoding='utf8')
            with self.assertRaisesRegex(ValueError, 'Missing current-run'):
                replay_actuator_configuration(root, config)
            metadata['run_id'] = 'current'
            path.write_text(json.dumps({'manifest':metadata}), encoding='utf8')
            actual, source = replay_actuator_configuration(root, config)
            self.assertEqual(actual['hold_s'], .1)
            self.assertEqual(source['sha256'], digest(path))
            self.assertEqual(replay_actuator_configuration(root,
                {'code_sha256':{'pvpbot2/live_env.py':SUPPORTED_LIVE_ENV}}), (None,None))

    def test_control_mapping_and_none_preserve_original_request_clock(self):
        row = {"read_ended": 10.5, "input": {"held": ["light", "heavy", "w"],
                "pending": {"space": {}}, "enabled": True}}
        control = control_from_row(row, "roll", 10.2)
        self.assertEqual(control.held_keys, frozenset({"mouse_left", "shift", "w"}))
        self.assertEqual(control.pending, frozenset({"roll"}))
        self.assertAlmostEqual(control.last_action_age_s, .3)
        self.assertTrue(control.control_available)
        self.assertFalse(control.maintenance_active)
        self.assertEqual(update_last_request({"sampled_action": [0, 0, 0], "sampled_at": 10.4},
                                            "roll", 10.2), ("roll", 10.2))
        self.assertEqual(update_last_request({"sampled_action": [0, 0, 1], "sampled_at": 10.4},
                                            None, None), ("roll", 10.4))
        baseline = control_from_row(row)
        self.assertIsNone(baseline.last_tactic)
        self.assertIsNone(baseline.last_action_age_s)

    def test_trial_permutation_is_fixed_and_never_uses_another_trial(self):
        records = [{"episode_id": "a"}] * 5 + [{"episode_id": "b"}] * 6 + [{"episode_id": "singleton"}]
        donor = fixed_trial_permutation(records, 51)
        np.testing.assert_array_equal(donor, fixed_trial_permutation(records, 51))
        for index, source in enumerate(donor):
            self.assertEqual(records[index]["episode_id"], records[source]["episode_id"])
            if index < 11:
                self.assertNotEqual(index, source)
        self.assertEqual(donor[-1], 11)

    def test_only_enemy_animation_history_changes_and_source_mapping_is_consistent(self):
        schema = {"short_shape": [3, 6], "short_names": ["sample_present", "age_fraction",
            "self_frame_phase", "enemy_frame_phase", "enemy_hp_fraction", "enemy_animation_changed"]}
        history = np.asarray([[-1, -1, 0], [-1, 0, 1], [0, 1, 2], [1, 2, 3]])
        observations = np.zeros((4, 21), dtype=np.float32)
        for index, sources in enumerate(history):
            for slot, source in enumerate(sources):
                if source >= 0:
                    observations[index, slot * 6:slot * 6 + 6] = [1, (index - source) / 10, 100 + source,
                                                                                200 + source, .8, 300 + source]
            observations[index, 18:] = [401 + index, 502 + index, 603 + index]
        donor = np.asarray([2, 3, 0, 1])
        changed = permute_enemy_history(observations, history, schema, donor)
        permitted = np.zeros_like(observations, dtype=bool)
        for index, sources in enumerate(history):
            for slot, source in enumerate(sources):
                if source >= 0:
                    permitted[index, slot * 6 + np.asarray([3, 5])] = True
                    self.assertEqual(changed[index, slot * 6 + 3], 200 + donor[source])
                    self.assertEqual(changed[index, slot * 6 + 5], 300 + donor[source])
        np.testing.assert_array_equal(observations[~permitted], changed[~permitted])
        self.assertTrue(np.all(observations[permitted] != changed[permitted]))


if __name__ == "__main__":
    unittest.main()
