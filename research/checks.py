"""Portable offline tests requiring Python dependencies but no game, model or local frame catalog."""
import sys
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SUITES = """
full_tactic_policy full_tactic_runtime full_tactic_observation_compiled
guard_direction_policy directional_guard_runtime ground_reaction
roll_turn_sequence roll_turn_option spacing_light_readout
defense_roll_readout defense_roll_readout_policy distance_local_light_readout
distance_local_roll_readout sprint_tactic_residual tactic_only_residual
running_heavy_guide roll_request_cost direction_exploration tactic_confirmation
""".split()

if __name__ == "__main__":
    subprocess.run([sys.executable,"-B","research/audit.py"],cwd=ROOT,check=True)
    paths=["tests/test_"+name+".py" for name in SUITES]
    raise SystemExit(subprocess.call([sys.executable,"-B","-m","pytest","-q","--tb=short","-p","no:cacheprovider",*paths],cwd=ROOT))
