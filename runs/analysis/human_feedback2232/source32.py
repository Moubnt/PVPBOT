"""Closed V2231b human games only. No live device or network operations."""
from pathlib import Path
import sys,json,hashlib,os,psutil,torch
from unittest.mock import patch
from collections import Counter,defaultdict
T=Path(__file__).resolve().parent
C=T.parent/'continue2226';H=T.parent/'human_restart';ROOT=T.parents[2];PRE=T.parent/'human_feedback2231'
sys.path[:0]=[str(C),str(ROOT),str(ROOT/'scripts')]
import source26 as s
from source26 import read,sha,bind,n,rows,need,np
from runs.analysis.human_feedback2231 import branch,jump_policy as jp
V=2232;BASE=2231;VERSIONS=(1,)
NAME='next_v2231b_01'
RUN=ROOT/'runs/live'/('human_restart_v2231b_'+NAME)
PR=H/'human'/NAME
SPEC=bind.identity(BASE,True,jump_branch=True)
M,W=branch.checked()
def write(p,data):
    p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(json.dumps(data,ensure_ascii=False,indent=1,allow_nan=False)+'\n',encoding='utf8',newline='\n')
def tag(v=1):
    assert v==1
    return NAME
def trial(v=1):
    assert v==1 and __debug__
    profile=read(RUN/'profile_restart.json')
    assert profile==SPEC==read(PR/'plan.json')['profile']==read(PRE/'preflight_b.json')['profile']
    assert profile['branch']=='V2231b' and not profile['learning'] and not profile['jump_only']
    cc=read(RUN/'configuration.json');rid=cc['run_id'];flags=cc['arguments']
    assert rid==read(PRE/'deploy01/started.json')['run_id']
    assert flags['mode']=='evaluate' and flags['opponent_styles']==['human335_v1'] and not flags['live_human_ppo']
    assert Path(flags['resume']).resolve()==bind.actor(BASE)[0] and flags['cpu_stochastic_evaluation'] and not flags['deterministic_evaluation']
    result=read(PR/'result.json');rel=read(PR/'release.json');remote=read(RUN/'human_partner/collection.json')
    assert remote['raw_data_verified']and rid==result['run_id']==rel['peer']['run_id']==remote['run_id']
    assert rel['host']and rel['peer_verified'] and not rel['errors']and not rel['abort']and rel['peer']['phase']=='stopped'
    assert result['updates']==0 and rel['returncode']==0 and not read(RUN/'run_summary.json')['training_batches']
    assert not read(RUN/'journal_close.json')['errors'] and read(ROOT/'runs/jobs'/RUN.name/'completion.json')['returncode']==0
    eps=list(rows(RUN/'episodes.jsonl'))
    assert len(eps)==flags['eval_episodes']==12 and result['outcomes']==[e['outcome'] for e in eps]
    for i,e in enumerate(eps,1):
        assert e['episode_id']==rid+':D_pvp:'+str(i) and e['terminal'] and not e['truncated'] and e['policy_version']==BASE
        assert e['initial_hp']==[2612]*2 and e['opponent_style']=='human335_v1'
    return RUN,eps
def get(v=BASE,generators=None):
    ck,digest,sig=bind.actor(v)
    with patch.object(s,'V',v),patch.object(s,'BASE',ck),patch.object(s,'DIGEST',digest):
        return s.actor(generators)
def pin(core):
    p=psutil.Process()
    if core in p.cpu_affinity() or core in range(psutil.cpu_count()):p.cpu_affinity([core])
    torch.set_num_threads(1)
if __name__=='__main__':
    pin(2);run,eps=trial()
    active={}
    for l in (run/'events.jsonl').open('rb'):
        if b'v2231b_mixture' in l:
            r=json.loads(l)
            if r['event']!='full_tactic_decision':continue
            z=r['gates']['v2231b_mixture']
            assert z['source'] not in active
            active[z['source']]=dict(**z,sampled=r['action'],lp=r['log_probability'])
    obs=Counter();moves=Counter()
    for r in rows(run/'transitions.jsonl'):
        if r['event']!='transition':continue
        a=r['action'];ids=r['before']['sample_id']
        if a['actual_mask'][24]:assert ids in active and active[ids]['action']==[0,0,12]
        if ids in active:assert active[ids]['sampled']==a['sampled_action'] and active[ids]['lp']==a['log_probability']
        moves[a['sampled_action'][2]]+=1
    for r in rows(run/'human_partner/events.jsonl'):obs[r['event']]+=1
    assert obs['round_closed']==obs['death_draining_started']==12
    data=dict(name=NAME,checkpoint=SPEC,episodes=[dict(episode=e['episode_id'],outcome=e['outcome'],dealt=e['damage_dealt'],taken=e['damage_taken'])for e in eps],updates=0,both_released=True,remote=obs,mixed=active,tactics=moves)
    write(T/'trials.json',data);print(moves,active)
