"""Pure probe decisions; no runtime/device imports, threads, or frame table."""
import json
import unittest

from scripts.p0_worker import RollBufferProbe


def row(sequence, identity=10000000, phase=0., *, observed=True):
    own=dict(valid=True,hp=2470,stamina_raw=148,max_stamina=148,
        animation_internal_id=identity,animation_elapsed_seconds=phase,
        animation_clock_observed=observed,animation_a=identity,animation_b=identity,
        position_x=0.,position_y=0.,position_z=0.)
    return dict(sequence=sequence,read_ended=sequence*.05,external_gap=False,
                slots=[own,{**own,'hp':2375,'position_x':1.}])


class RollBufferProbeTests(unittest.TestCase):
    def advance(self, probe, sample):
        now=sample['read_ended']+.005
        result=probe.observe(sample,now=now)
        probe.submitted(result[0],started_at=now+.001,returned_at=now+.002)
        return result

    def beginning(self, phase=.30):
        probe=RollBufferProbe(row(0),now=.005,second_phase_s=phase)
        actions=[self.advance(probe,row(i)) for i in range(1,5)]
        return probe,actions

    def test_only_two_requests_and_observed_phase_saved_without_rewriting(self):
        probe,actions=self.beginning()
        for i in range(5,19):
            actions.append(self.advance(probe,row(i,27110,.033+(i-5)*.05)))
        for i in range(19,31):
            actions.append(self.advance(probe,row(i,27110,(i-19)*.05)))
        for i in range(31,61):
            actions.append(self.advance(probe,row(i)))
        self.assertEqual([a[2] for a in actions].count(1),2)
        self.assertEqual(len(probe.requests),2)
        second=probe.requests[1]
        self.assertEqual(second['target_phase_s'],.30)
        self.assertAlmostEqual(second['observed']['phase_s'],.333)
        self.assertAlmostEqual(second['observation_age_s'],.005)
        self.assertEqual(second['action'],[1,0,1])
        self.assertGreater(second['submit_started_at'],second['observed']['read_ended'])
        self.assertEqual(probe.roll_instances[1]['kind'],'same_id_phase_restart')
        report=probe.summary()
        self.assertTrue(report['first_roll_confirmed'])
        self.assertTrue(report['additional_roll_after_second_request_observed'])
        self.assertEqual(report['optimizer_steps'],0)
        self.assertFalse(report['actuator']['changes_training_mask'])
        self.assertEqual(actions[-1][1:],(0,0))
        json.dumps(report,allow_nan=False)

    def test_direction_release_uses_actual_submit_deadline_and_next_control_row(self):
        probe,actions=self.beginning()
        request=probe.requests[0]
        self.assertAlmostEqual(probe.hold_deadline,request['submit_started_at']+.1)
        actions.extend(self.advance(probe,row(i,27110,.033+(i-5)*.05)) for i in range(5,9))
        releases=[e for e in probe.events if e['event']=='roll_buffer_direction_release_decision']
        self.assertEqual(len(releases),1)
        self.assertGreaterEqual(releases[0]['at'],request['hold_deadline'])
        self.assertLessEqual(releases[0]['at']-request['hold_deadline'],.05)
        self.assertEqual(actions[-1][1:],(0,0))

    def test_phase_zero_can_overlap_direction_pulse_but_is_not_duplicate_spam(self):
        probe,actions=self.beginning(phase=0.)
        actions.extend(self.advance(probe,row(i,27110,.033+(i-5)*.05)) for i in range(5,15))
        self.assertEqual(sum(a[2]==1 for a in actions),2)
        self.assertTrue(probe.requests[1]['direction_hold_overlaps_prior'])
        self.assertEqual(len(probe.requests),2)

    def test_second_request_without_another_roll_is_reported_without_claiming_no_buffer(self):
        probe,actions=self.beginning()
        actions.extend(self.advance(probe,row(i,27110,.033+(i-5)*.05)) for i in range(5,23))
        actions.extend(self.advance(probe,row(i)) for i in range(23,61))
        report=probe.summary()
        self.assertTrue(report['phase_trial_valid'])
        self.assertFalse(report['additional_roll_after_second_request_observed'])
        self.assertEqual(report['outcome'],'no_additional_roll_observed_in_window')
        self.assertIn('not proof',report['claim_limit'])

    def test_first_roll_exit_before_target_prevents_late_second_request(self):
        probe,actions=self.beginning(phase=1.5)
        actions.extend(self.advance(probe,row(i,27110,.033+(i-5)*.05)) for i in range(5,20))
        actions.extend(self.advance(probe,row(i)) for i in range(20,61))
        self.assertEqual(sum(a[2]==1 for a in actions),1)
        self.assertFalse(probe.summary()['phase_trial_valid'])
        self.assertTrue(probe.summary()['first_roll_exited_before_late_request'])

    def test_missing_first_roll_is_inconclusive_and_never_retried(self):
        probe,actions=self.beginning()
        actions.extend(self.advance(probe,row(i)) for i in range(5,61))
        self.assertEqual(sum(a[2]==1 for a in actions),1)
        self.assertFalse(probe.summary()['first_roll_confirmed'])
        self.assertEqual(probe.summary()['outcome'],'second_request_not_tested')

    def test_unknown_clock_in_first_roll_prevents_a_delayed_phase_request(self):
        probe,actions=self.beginning()
        for i in range(5,19):
            actions.append(self.advance(probe,row(i,27110,.033+(i-5)*.05,observed=i!=8)))
        self.assertEqual(sum(a[2]==1 for a in actions),1)
        self.assertFalse(probe.summary()['first_clock_continuous'])
        self.assertEqual(len(probe.summary()['clock_unknown_observations']),1)

    def test_small_phase_jitter_does_not_count_new_roll(self):
        probe,_=self.beginning(phase=1.5)
        for i,phase in enumerate((.10,.09,.14,.13,.18),5):
            self.advance(probe,row(i,27110,phase))
        self.assertEqual(len(probe.roll_instances),1)

    def test_baseline_requires_observed_idle_and_positive_valid_raw_stamina(self):
        for name,change in {
            'roll':lambda r:r['slots'][0].update(animation_internal_id=27110),
            'unknown_clock':lambda r:r['slots'][0].update(animation_clock_observed=False),
            'negative_sp':lambda r:r['slots'][0].update(stamina_raw=-11),
            'zero_sp':lambda r:r['slots'][0].update(stamina_raw=0),
            'unknown_sp':lambda r:r['slots'][0].update(stamina_raw=None),
            'over_max_sp':lambda r:r['slots'][0].update(stamina_raw=149),
        }.items():
            with self.subTest(name=name):
                baseline=row(0);change(baseline)
                with self.assertRaisesRegex(RuntimeError,'baseline_requires'):
                    RollBufferProbe(baseline,now=.005,second_phase_s=.3)

    def test_discontinuity_or_death_cannot_be_counted_as_a_valid_probe(self):
        for name,change in {
            'gap':lambda r:r.update(external_gap=True),
            'skipped_sequence':lambda r:r.update(sequence=6),
            'death_hp':lambda r:r['slots'][0].update(hp=0),
            'death_animation':lambda r:r['slots'][0].update(animation_internal_id=60502),
        }.items():
            with self.subTest(name=name):
                probe,_=self.beginning();sample=row(5,27110,.033);change(sample)
                with self.assertRaises(RuntimeError):self.advance(probe,sample)
                self.assertEqual(len(probe.requests),1)

    def test_unrequested_early_roll_is_rejected(self):
        probe=RollBufferProbe(row(0),now=.005,second_phase_s=.3)
        with self.assertRaisesRegex(RuntimeError,'unexpected_roll_before_first_request'):
            self.advance(probe,row(1,27110,.033))

    def test_submitting_second_roll_twice_is_rejected(self):
        probe,_=self.beginning()
        for i in range(5,12):self.advance(probe,row(i,27110,.033+(i-5)*.05))
        with self.assertRaisesRegex(RuntimeError,'duplicate roll submission'):
            probe.submitted(probe.requests[1]['request_id'],started_at=.6,returned_at=.601)


if __name__=='__main__':unittest.main()
