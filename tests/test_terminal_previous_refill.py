"""Exact closed D failure replay and carried-remaining-life negative cases."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import unittest

from pvpbot2.trajectory import (CombatFrame, DeathBoundaryConfig, RewardConfig, SampledAction,
    TrajectoryRecorder, PREVIOUS_WINDOW_FLOOR_REFILL_MECHANISM)
from tests.test_trajectory import action

EVIDENCE=Path(__file__).resolve().parents[1]/"runs/analysis/lifecycle_d_pressure_fault_001/evidence.json"


def fixture():
    evidence=json.loads(EVIDENCE.read_text(encoding="utf-8"))
    prior,failed=evidence["preceding_transition"],evidence["failed_transition"]
    return evidence, [deepcopy(prior["before"]),deepcopy(prior["after"]),deepcopy(failed["after"])], [prior["action"],failed["action"]]


def replay(documents, actions, *, enabled=True, mechanism=PREVIOUS_WINDOW_FLOOR_REFILL_MECHANISM, skip_prefix=False):
    frames=[CombatFrame(**d) for d in documents]
    recorder=TrajectoryRecorder(max_gap_s=.075,
        reward=RewardConfig(verified_mod_terminal_settlement=enabled,mechanism_id=mechanism if enabled else None),
        death_boundary=DeathBoundaryConfig(mode="drain_original_lives",max_tail_s=20,threat_coverage_id="fixture"))
    recorder.begin_episode(frames[1 if skip_prefix else 0],policy_version=actions[0]["policy_version"])
    first=None if skip_prefix else recorder.record(SampledAction(**actions[0]),frames[1])
    if first is not None and not first.trainable:
        return first,first,recorder
    last=recorder.record(SampledAction(**actions[1]),frames[2])
    return first,last,recorder


class PreviousRefillTests(unittest.TestCase):
    def test_real_1440_1442_current_one_and_no_previous_relabel_or_bonus(self):
        evidence,docs,actions=fixture()
        raw=deepcopy(docs)
        first,last,recorder=replay(docs,actions)
        saved_first=first.to_dict()
        self.assertTrue(last.trainable)
        self.assertFalse(last.terminated or last.terminal_hp_incomplete)
        self.assertEqual(last.newly_dead,(False,True))
        self.assertEqual(last.boundary_pending,"death")
        self.assertEqual([(e.kind,e.amount,e.source)for e in first.hp_events],
                         [("damage",44,"hp_micro"),("healing",2374,"hp_micro")])
        self.assertEqual([(e.kind,e.amount,e.source)for e in last.hp_events],[("damage",1,"terminal_settlement")])
        self.assertAlmostEqual(first.reward+last.reward,45/2375)
        self.assertEqual(last.after.enemy_hp,2375)
        self.assertEqual(last.after.raw_full_hp[1],2375)
        proof=last.hp_events[0].proof
        self.assertEqual(proof["variant"],"death_floor_one_refilled_previous_window")
        self.assertEqual(proof["previously_recorded_transition"],first.transition_id)
        self.assertTrue(proof["prior_raw_healing_unchanged"])
        self.assertFalse(proof["observed_zero"])
        self.assertEqual(proof["raw_micro_event"]["event_seq"],28819)
        self.assertEqual(docs,raw)
        self.assertEqual(last.action.to_dict() if hasattr(last.action,"to_dict") else last.action,SampledAction(**actions[1]))
        # A later real row preserves dead latch; no second use of the old refill.
        row=next(r for r in evidence["raw_samples"]if r["sequence"]==1443)
        next_frame=CombatFrame.from_sample(row,episode_id=last.after.episode_id,mode="combat")
        third=recorder.record(action(last.after,maintenance=True,version=actions[0]["policy_version"]),next_frame)
        self.assertTrue(third.trainable)
        self.assertEqual(third.reward,0)
        self.assertFalse(any(e.source=="terminal_settlement" for e in third.hp_events))
        self.assertEqual(recorder.transitions[0].to_dict(),saved_first)

    def test_no_consumed_same_episode_previous_transition_cannot_settle(self):
        _,docs,actions=fixture()
        _,last,_=replay(docs,actions,skip_prefix=True)
        self.assertTrue(last.terminal_hp_incomplete)
        self.assertFalse(last.trainable)
        self.assertEqual(last.hp_events,())

    def test_disabled_or_different_verified_mechanism_cannot_enable_new_branch(self):
        for kwargs in ({"enabled":False},{"mechanism":"another_verified_mod"}):
            _,docs,actions=fixture()
            _,last,_=replay(docs,actions,**kwargs)
            self.assertFalse(last.trainable)
            self.assertTrue(last.terminal_hp_incomplete)

    def test_ordinary_floor_two_refill_and_current_new_life_damage_are_not_this_path(self):
        for variant in ("floor_two","current_damage"):
            _,docs,actions=fixture()
            if variant=="floor_two":
                docs[1]["hp_micro"]["events"][0]["new"]=2
                docs[1]["hp_micro"]["events"][1]["old"]=2
            else:
                micro=docs[2]["hp_micro"]
                at=micro["from_at"]+.01
                micro["events"]=[dict(actor="enemy",at=at,old=2375,new=2374,max_hp=2375,
                    identity=docs[2]["enemy_identity"],previous_sample_at=at-.005,sample_sequence=14412,
                    event_seq=28825,kind="damage",reliable_interval=True)]
                micro["end"]["enemy"]["hp"]=docs[2]["enemy_hp"]=2374
            _,last,_=replay(docs,actions)
            self.assertTrue(last.terminal_hp_incomplete)
            self.assertFalse(any(e.source=="terminal_settlement" for e in last.hp_events))

    def test_current_death_must_be_new_reliable_internal_not_only_a_or_b(self):
        for variant in ("a_only","b_only","old_phase","old_internal","speed"):
            _,docs,actions=fixture()
            clock=docs[2]["enemy_animation_clock"]
            if variant=="a_only":
                clock.update(internal_id=10000000,animation_a=60502)
            elif variant=="b_only":
                clock.update(internal_id=10000000)
                docs[2]["enemy_death_animation"]=False
            elif variant=="old_phase":clock["elapsed_s"]=.5
            elif variant=="old_internal":docs[1]["enemy_animation_clock"]["internal_id"]=60502
            else:clock["speed"]=2
            _,last,_=replay(docs,actions)
            self.assertFalse(any(e.source=="terminal_settlement" for e in last.hp_events),variant)

    def test_micro_gap_stream_and_identity_change_remain_external(self):
        for variant in ("prior_incomplete","current_gap","stream","identity"):
            _,docs,actions=fixture()
            if variant=="prior_incomplete":docs[1]["hp_micro"]["complete"]=False
            elif variant=="current_gap":docs[2]["external_gap"]=True
            elif variant=="stream":docs[2]["hp_micro"]["stream_id"]="other"
            else:docs[2]["hp_micro"]["end"]["enemy"]["identity"]+=1
            _,last,_=replay(docs,actions)
            self.assertFalse(last.trainable,variant)
            self.assertFalse(any(e.source=="terminal_settlement" for e in last.hp_events),variant)


if __name__=="__main__":
    unittest.main()
