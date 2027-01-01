"""Regression cases on the frozen mirror table, CPU only, no game files."""
from dataclasses import replace
import json
import math
import random
import unittest
from pvpbot2.space_table import SpaceTable, Scene, LIGHT, RUN, IDLE, RUN_H, RUN_L, ROLL_L


class SpaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tab = SpaceTable()

    def query(self,s):
        result = self.tab.evaluate(s)
        self.assertEqual(result['features'],self.tab.features(s))
        json.dumps(result,allow_nan=False)
        return result

    def test_unknown_and_no_nan(self):
        base=Scene(3,IDLE,LIGHT,0.,0.)
        for s in [None,replace(base,us=929292),replace(base,enemy=884040001),
                  replace(base,distance=math.inf),replace(base,our_f=-1),
                  replace(base,enemy_f=math.nan),replace(base,our_cos=1.1),
                  replace(base,enemy_start_mpf=math.nan),replace(base,back_room=-.1)]:
            q=self.query(s)
            self.assertFalse(q['valid'])
            self.assertFalse(any(q['features']))

    def test_clocks_and_binding(self):
        self.assertEqual(len(self.tab.digest),64)
        self.assertEqual(self.tab.digest,SpaceTable().digest)
        q=self.query(Scene(3.,LIGHT,RUN_H,16.5,17.))
        self.assertEqual(q['ours'],dict(attack=1.5,block=5.5,move=8.5,dodge=5.5,run=8.5))
        self.assertEqual(q['theirs'],dict(attack=16,block=16,move=21,dodge=15,run=16))
        self.assertEqual(q['own']['light']['id'],LIGHT+10)
        self.assertEqual(q['own']['reset_light']['id'],LIGHT)
        self.assertEqual(q['own']['reset_light']['start'],7.5)
        self.assertEqual(self.tab.gates(LIGHT,68)['attack'],None)

    def test_actual_motion(self):
        q=self.query(Scene(4,RUN,27110,0.,0.))
        self.assertEqual(q['own']['light']['start'],6.46)
        self.assertEqual(q['own']['run_light']['start'],2)
        self.assertEqual(q['own']['run_light']['id'],RUN_L)
        self.assertEqual(q['own']['run_heavy']['start'],2)
        for i in (ROLL_L,RUN_L):
            self.assertEqual(self.query(Scene(3,i,LIGHT,2.,0.))['own']['light']['id'],LIGHT+10)
        self.assertEqual(self.query(Scene(3,27111,LIGHT,19.,0.))['own']['light']['id'],ROLL_L)

    def test_roll_direction_and_deadline(self):
        s=Scene(4.,IDLE,27110,0.,0.)
        v=self.query(s)['roll']
        self.assertEqual((v['from_f'],v['strict_end'],v['until_f']),(16.,20.,21.))
        self.assertTrue(v['light']['now'])
        self.assertGreater(max(w['strict'] for w in v['light']['windows']),0)
        self.assertFalse(self.query(replace(s,enemy=27111))['roll']['light']['windows'])
        self.assertFalse(self.query(replace(s,enemy_f=21))['roll']['light']['windows'])
        for i in (27112,27113):
            self.assertTrue(self.query(replace(s,distance=1.5,enemy=i))['roll']['light']['now'])
        rear=Scene(1.5,RUN,27111,0.,0.)
        self.assertTrue(self.query(rear)['roll']['run_heavy']['now'])
        self.assertFalse(self.query(replace(rear,us=IDLE))['roll']['run_heavy']['windows'])

    def test_retreat_safe_does_not_mean_can_punish(self):
        s=Scene(3,IDLE,LIGHT,0.,0.)
        t=self.query(s)['threat']
        self.assertFalse(t['outside'])
        self.assertTrue(t['can_retreat'])
        self.assertFalse(t['light']['windows'])
        self.assertTrue(t['if_no_cancel']['light']['windows'])
        for v in [replace(s,back_room=.15),replace(s,delay=15),replace(s,distance=1.)]:
            self.assertFalse(self.query(v)['threat']['can_retreat'])
        t=self.query(replace(s,distance=3.5))['threat']
        self.assertTrue(t['light']['windows'])
        self.assertFalse(t['light']['now'])
        self.assertGreater(t['light']['windows'][0]['back_m'],0.)
        t=self.query(replace(s,distance=5.))['threat']
        self.assertTrue(t['outside'])
        self.assertTrue(t['light']['now'])

    def test_retreat_during_advantage(self):
        s=Scene(2.2,RUN_H,5204,17.,0.)
        q=self.query(s)
        self.assertEqual(q['theirs']['dodge'],0.)
        self.assertEqual(q['second']['roll']['at'],25.)
        self.assertEqual(len(q['second']['roll']['directions']),4)
        early=q['second']['light']
        self.assertFalse(early['wait']['can_retreat'])
        self.assertTrue(early['back']['can_retreat'])
        self.assertAlmostEqual(early['back_m'],.3582)
        self.assertEqual(self.query(replace(s,back_room=0))['second']['light']['back_m'],0)
        self.assertEqual(self.query(replace(s,our_f=0.))['second']['light']['back_m'],0)
        self.assertEqual(self.query(replace(s,buffered_roll_f=12.5))['second']['roll']['at'],12.5)
        committed=self.query(replace(s,committed=True))
        self.assertFalse(committed['second'])
        self.assertFalse(any(committed['features']))
        self.assertEqual(set(committed['own']),{'reset_light'})
        self.assertEqual(committed['own']['reset_light']['start'],18.)

    def test_turn_and_contact(self):
        s=Scene(3.5,IDLE,LIGHT,0.,0.,enemy_cos=-.96)
        d=self.query(s)
        self.assertTrue(d['threat']['outside'])
        self.assertFalse(d['turn_in']['outside'])
        self.assertNotEqual(self.query(replace(s,enemy_start_mpf=.12))['threat']['incoming_margin'],
                            self.query(replace(s,enemy_start_mpf=-.12))['threat']['incoming_margin'])
        k=self.query(Scene(3.5,IDLE,IDLE,0.,0.))['own']['light']
        self.assertTrue(k['still'])
        self.assertFalse(k['retreat'])
        self.assertTrue(k['dodge'])
        self.assertLess(k['fast_escape_margin'],k['escape_margin'])
        self.assertTrue(self.query(Scene(3.5,RUN,LIGHT,0.,0.))['own']['run_heavy']['intercept'])

    def test_no_jump_landing_invention(self):
        s=Scene(4.,IDLE,27033050,0.,3.)
        q=self.query(s)
        self.assertIsNone(q['theirs']['dodge'])
        self.assertFalse(q['threat']['light']['windows'])
        self.assertNotEqual(self.query(replace(s,enemy=27033070))['theirs']['dodge'],None)

    def test_batch_equivalence(self):
        rng=random.Random(156)
        ids=sorted(set(self.tab.a)|{5001,5204,5304,IDLE,RUN,*self.tab.rolls})
        for i in range(480):
            s=Scene(rng.uniform(.4,8),rng.choice(ids),rng.choice(ids),
                    rng.uniform(0,26),rng.uniform(0,19),rng.uniform(-1,1),
                    rng.uniform(-1,1),rng.uniform(-.2,.2),rng.uniform(-.2,.2),
                    delay=rng.random()*5,committed=i%19==0)
            q=self.query(s)
            self.assertEqual(len(q['features']),len(self.tab.feature_names))
            self.assertTrue(all(0<=v<=1 for v in q['features']))


if __name__=='__main__':
    unittest.main()
