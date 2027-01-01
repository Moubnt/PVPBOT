"""Last local verification, used before the authorized single notification."""
from pathlib import Path
import hashlib,json
T=Path(__file__).resolve().parent
R=T.parents[2]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def main():
    s=read(R/'runs/当前状态.json')
    h=read(T/'handoff.json')
    a=s['current_human_trial_recommendation']
    assert a['version']==2249 and not a['active'] and not a['release']
    assert h['status']=='offline_verified_pending_human_trial' and h['recommended_for_human']=='2249'
    assert not h['publication_changed'] and not h['human_opponent_started'] and h['live_rounds']==0
    ref=s['human_release_candidate']
    assert ref==read(R/h['previous_state_backup'])['human_release_candidate']
    assert ref['version']==2241 and not ref['published']
    assert digest(R/ref['candidate'])==ref['sha256']==digest(T/'backup/candidate_v2241.json')
    assert digest(R/ref['checkpoint']/'manifest.json')==ref['manifest_sha256']
    assert h['paired_actions']==dict(host=84612,human=3915)
    assert digest(R/a['checkpoint']/'manifest.json')==a['manifest_sha256']==read(T/'preflight.json')['manifest_sha']
    for k,v in h['checksums'].items():
        p=(T/k).resolve()
        assert p.is_relative_to(T) and digest(p)==v,k
    for k in ['试打通知.md','报告.md','数据与验收.md','openers.json','opener_review.json','review/trial_plan.json','review/terminal.md','stability_joint.json','stability_robust.json']:
        assert k in h['checksums'],k
    assert read(T/'review/trial_plan.json')['live']==False
    print('verified',len(h['checksums']),'files, recommendation',a['version'],'release unchanged')
if __name__=='__main__':main()
