from pathlib import Path
import sys

HERE=Path(__file__).resolve().parents[1]/'runs/analysis/full_tactics_001/spacing163'
sys.path.insert(0,str(HERE))
from run_long265 import opponent_segment_arguments, segment_position
import pytest


def test_rotation_keeps_same_opponent_on_segment_retry_and_exam():
    base=['--opponent-style','stationary_light_roll_v1','--batches','4']
    rotation=('frame_coverage_v1','frozen_model','stationary_light_roll_distance_stamina_v3')
    for segment,expected in [(1,rotation[0]),(2,rotation[1]),(3,rotation[2]),(4,rotation[0])]:
        result=opponent_segment_arguments(base,segment=segment,rotation=rotation,bundle='bundle.json')
        assert result[1]==expected
        assert ('--frozen-opponent-bundle' in result)==(expected!=rotation[2])
        assert result==opponent_segment_arguments(base,segment=segment,rotation=rotation,bundle='bundle.json')
    assert base[1]=='stationary_light_roll_v1'


def test_legacy_supervisor_arguments_are_unchanged():
    base=['--opponent-style','stationary_light_roll_v1']
    assert opponent_segment_arguments(base,segment=3)==base


def test_four_strong_one_coverage_retry_and_exam_boundaries():
    budgets=[4,1,4,1]
    assert [segment_position(n,budgets) for n in range(11)]==[
        (1,4),(1,3),(1,2),(1,1),(2,1),(3,4),(3,3),(3,2),(3,1),(4,1),(5,0)]
    for n in [-1,11]:
        with pytest.raises(ValueError):segment_position(n,budgets)
    base=['--opponent-style','stationary_light_roll_v1','--opponent-opening-flame-spear','--post-opening-spacing']
    for seg,style in [(1,'frozen_model'),(2,'frame_coverage_v1'),(3,'frozen_model'),(4,'frame_coverage_v1')]:
        a=opponent_segment_arguments(base,segment=seg,rotation=('frozen_model','frame_coverage_v1'),
            bundle='fixed836.json',opening_flame_spear=False)
        assert a[1]==style
        assert '--opponent-opening-flame-spear' not in a and '--post-opening-spacing' not in a
        assert '--frozen-opponent-bundle' in a
