"""Run once after the new 12 human games close and both machines release."""
import json,sys,hashlib
from pathlib import Path as P
from collections import Counter
D=P('runs/analysis/human_restart/human')/'next_v2230_01'
L=P('runs/live')/('human_restart_v2230_'+D.name)
sys.path.insert(0,str(P('runs/analysis/human2231').resolve()))
import health_check as hc
def read(p):return json.loads(p.read_bytes())
A=read(D/'result.json')
C=read(L/'human_partner/collection.json')
R=read(D/'release.json')
assert C['raw_data_verified'] and A['run_id']==C['run_id']==R['peer']['run_id']
assert R['returncode']==0 and R['host'] and R['peer']['peer_processes_quiet'] and not R['errors'] and not R['abort']
assert A['updates']==0 and A['source']['weights_version']==2230 and A['source']['learning']==False
assert A['source']['checkpoint_sha256']==read(P('runs/analysis/human_feedback2230/handoff.json'))['variants']['2230']['manifest_sha256']
E=[json.loads(line) for line in (L/'episodes.jsonl').open('rb') if line.strip()]
assert len(E)==12 and len({e['episode_id'] for e in E})==12 and all(e['terminal'] and not e['truncated'] and e['policy_version']==2230 for e in E)
print('verified',A['run_id'], A['human_trial_from_model_side'], A['updates'])
h=hc.extract(L/'learner/samples.jsonl','combat');p=hc.extract(L/'human_partner/samples.jsonl','opponent')
print('Segments',len(h),len(p))
S=Counter();games=[]
for i,(e,u,v)in enumerate(zip(E,h,p,strict=True),1):
 o=e['outcome']
 a=hc.tally(u['self'],o!='win');b=hc.tally(v['self'],o!='loss')
 hp=a['remaining']-b['remaining']
 assert hp==(e['final_hp'][0] if o=='win' else -e['final_hp'][1] if o=='loss'else 0)
 diff=b['damage']-a['damage']
 raw=int(e['damage_dealt']-e['damage_taken'])
 assert hp==diff+a['recovery']-b['recovery']
 score=dict(net=diff,dealt=b['damage'],taken=a['damage'],host_recovery=a['recovery'],player_recovery=b['recovery'],margin=hp,host_log_net=raw)
 S.update(score)
 games.append(dict(n=i,result=o,score=score,host=a,player=b))
 print(i,o,score)

print('total',dict(S))
obj=dict(run_id=A['run_id'],version=2230,frozen=True,verified_dual_capture=True,released=True,total=dict(S),games=games)
path=D/'health_review.json'
if path.exists():assert read(path)==obj
else:
 with path.open('x',encoding='utf8') as f:json.dump(obj,f,indent=2)
print('verified',read(path)==obj)