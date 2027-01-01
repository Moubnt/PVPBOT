"""Audit only. The two local round numbers are never fused before exclusion."""
from pathlib import Path
import json,sys
D=Path(__file__).resolve().parent
CORE=D.parents[1]/'human_feedback2247/stop'
sys.path.insert(0,str(CORE))
from quarantine import audit_run
def reports():
    assert __debug__
    audited=[audit_run(D.parents[2]/'live'/f'human_restart_v2248_next_v2248_0{i}') for i in (1,2)]
    assert [s['run_id'] for s in audited]==['live_20261231T070402_087328Z','live_20261231T071141_823131Z']
    assert [s['exclude_human_rounds'] for s in audited]==[[2],[]]
    assert [s['candidate_human_rounds'] for s in audited]==[[1],list(range(1,12))]
    assert [s['human_micro_gap_rounds'] for s in audited]==[[],[]]
    assert audited[0]['evidence_by_round']=={'2':[{'source':'episodes','flags':['not_settled']}]}
    return audited
if __name__=='__main__':
    report=reports()
    assert json.loads((D.parent/'quarantine.json').read_bytes())==report
    print('Reconciled both segments, excluding only uncompleted segment 1 episode 2.')
