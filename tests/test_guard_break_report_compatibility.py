"""Actual recorded GuardBreak cost is restored explicitly, never as HP damage."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT=Path(__file__).resolve().parents[1]
FIXTURE=ROOT/'runs/analysis/symmetric_combat_001/_summarize_frozen_fixture_007/run'
SCRIPT=ROOT/'runs/analysis/symmetric_combat_001/summarize_frozen.py'


@pytest.mark.parametrize('enabled',[False,True])
def test_legacy_summary_preserves_HP_and_exposes_new_recorded_cost(tmp_path,enabled):
    config=json.loads((FIXTURE/'configuration.json').read_text(encoding='utf-8'))
    summary=json.loads((FIXTURE/'run_summary.json').read_text(encoding='utf-8'))
    original=summary['evaluations'][0]['results'][0]['rows'][0]
    cost=1500/2612 if enabled else 0.
    original_return=original['return']
    if enabled:
        config['arguments']['guard_break_cost_hp']=1500.
        original['return']-=cost
        original['actual_metrics'].update(guard_break_cost_total=cost,guard_break_onsets=1,
                                         guard_break_equivalent_hp_total=1500.)
    run=tmp_path/'run';run.mkdir()
    (run/'configuration.json').write_text(json.dumps(config),encoding='utf-8')
    (run/'run_summary.json').write_text(json.dumps(summary),encoding='utf-8')
    output=tmp_path/'result'
    result=subprocess.run([sys.executable,str(SCRIPT),'--run',str(run),'--output',str(output)],
                          capture_output=True,text=True,encoding='utf-8')
    assert result.returncode==0,result.stderr
    report=json.loads((output/'summary.json').read_text(encoding='utf-8'))
    actual=report['groups'][0]['rows'][0]
    assert actual['guard_break_cost']==cost
    assert actual['guard_break_onsets']==int(enabled)
    assert actual['raw_net']==80
    assert actual['normalized_hp_net']==pytest.approx(original_return+.1+50/2612+.06)
    assert actual['shaped_episode_return']==original_return-cost


def test_current_node_bundle_has_new_pure_transitive_dependency():
    from pvpbot2.reactive_assets import CODE_PATHS as reactive
    from pvpbot2.frozen_model_assets import CODE_PATHS as frozen
    for paths in (reactive,frozen):
        assert 'pvpbot2/guard_break_cost.py' in paths
        assert 'pvpbot2/tactic_confirmation.py' in paths
