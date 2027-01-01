from dataclasses import replace
import unittest
from pvpbot2.space_followup import FollowupTable, MeasuredScene
from pvpbot2.space_table import SpaceTable,Scene,IDLE,RUN,LIGHT


class FollowupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t=FollowupTable()
        cls.base=SpaceTable()

    def test_separate_binding(self):
        self.assertNotEqual(self.base.digest,self.t.digest)
        self.assertNotIn(self.t.flame,self.base.rows)
        self.assertEqual(self.t.gates(self.t.flame,28)['attack'],1.)
        self.assertEqual(self.t.gates(self.t.flame,28)['dodge'],3.)

    def test_edge_is_not_assured(self):
        s=Scene(.87,LIGHT,27111,17.,3.5,enemy_cos=.8)
        row=self.t.evaluate(s)
        a=row['roll']['light']
        self.assertTrue(a['edge_now'])
        self.assertFalse(a['now'])
        self.assertEqual(a['windows'],[])
        self.assertGreater(a['edge_windows'][0]['gap'],0.)
        v=self.t.features(s)
        self.assertEqual(v,row['features'])
        self.assertTrue(v[-1])
        self.assertFalse(v[self.t.feature_names.index('light_catch')])
        self.assertFalse(v[self.t.feature_names.index('light_short')])

    def test_room_is_not_assumed(self):
        s=MeasuredScene(1.04,self.t.flame,27111,28,4.,enemy_cos=.95)
        self.assertFalse(self.t.evaluate(s)['roll']['light']['now'])
        self.assertTrue(self.t.evaluate(replace(s,remaining_roll_room=.5))['roll']['light']['now'])
        self.assertFalse(self.t.evaluate(replace(s,remaining_roll_room=-1))['valid'])
        for z in (replace(s,our_f=3.),replace(s,enemy=IDLE),replace(s,us=IDLE,enemy=self.t.flame)):
            self.assertFalse(self.t.evaluate(z)['valid'])
            self.assertFalse(any(self.t.features(z)))

    def test_strict_and_fast_agree(self):
        for i in (IDLE,LIGHT,RUN,self.t.flame):
            for f in (0.,1.,2.5,4.,6.,11.,17.,20.):
                for enemy in (27110,27111,27112,27113,5204,LIGHT):
                    s=Scene(2.,i,enemy,28. if i==self.t.flame else 18.,f)
                    v=self.t.evaluate(s)
                    self.assertEqual(v['features'],self.t.features(s))
                    self.assertEqual(len(v['features']),len(self.t.feature_names))
                    if v['valid'] and v['roll']:
                        row=v['roll'].get('light',{})
                        if v['features'][self.t.feature_names.index('light_catch')]:
                            self.assertTrue(any(w['request']==0. and w['strict']>0 for w in row['windows']))
