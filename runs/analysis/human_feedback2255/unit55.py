from pathlib import Path
import pytest,sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from runs.analysis.human_feedback2249.build.offline49 import offline_only
def main():
    offline_only()
    names="""full_tactic_contract full_tactic_hurt_release full_tactic_air_jump full_tactic_jump_successor full_tactic_policy full_tactic_runtime full_tactics_manager full_tactics_env_integration full_tactic_observation_compiled guard_direction_option guard_direction_policy directional_guard_runtime ground_reaction roll_turn_sequence roll_turn_option roll_timing_gate action_window_gate attack_animation_gate sprint_attack_gate spacing_light_readout defense_roll_readout defense_roll_readout_policy distance_local_light_readout distance_local_roll_readout sprint_tactic_residual tactic_only_residual running_heavy_guide roll_request_cost rolling_roll_request_cost direction_exploration tactic_confirmation""".split()
    paths=[str(ROOT/'tests'/('test_'+n+'.py')) for n in names]
    assert all(Path(p).is_file() for p in paths)
    return pytest.main(['-q','--tb=short','-p','no:cacheprovider',*paths])
if __name__=='__main__':raise SystemExit(main())
