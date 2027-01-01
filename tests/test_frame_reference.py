import numpy as np
from pvpbot2.frame_reference import FrameRollReference


class Frames:
    def __init__(self, start):
        self.start = start

    def describe(self, identity, phase):
        return {'attack_windows': ([] if identity == 0 or phase > self.start+.1 else
                [dict(time_to_start=self.start-phase, time_to_end=self.start+.1-phase)])}


def row(identity, phase, now):
    return dict(valid=True, animation_clock_observed=True, animation_internal_id=identity,
                animation_elapsed_seconds=phase, sample_ended=now)


def test_reference_tracks_changed_attack_frame_without_weapon_specific_time():
    mask = np.zeros(16, bool); mask[[0,9,12,13]] = True
    for start in (.4, .8):
        reference = FrameRollReference(Frames(start), .15)
        observed = []
        for i in range(24):
            phase = i*.05
            a, proof = reference.act(row(7,phase,10+phase), mask, now=10+phase)
            if a[2]: observed.append((phase,proof))
        assert len(observed) == 1
        assert abs(observed[0][0]-(start-.15)) < .051
        assert observed[0][1]['training_action'] is False


def test_reference_respects_unknowns_masks_and_blank_without_private_schedule():
    ref = FrameRollReference(Frames(.4), .15)
    mask=np.zeros(16,bool);mask[[0,9,12]]=True
    assert not ref.act(row(7,.3,1),mask,now=1)[0][2]
    mask[13]=True
    assert not ref.act(row(0,.3,1),mask,now=1)[0][2]
    assert not ref.act(row(7,.3,1),mask,now=2)[0][2]
    assert ref.act(row(7,.3,2),mask,now=2)[0][2] == 1
