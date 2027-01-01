"""Two signed sections, exactly 12 full V2230 games. No live I/O."""
from pathlib import Path
import sys,json,hashlib
from unittest.mock import patch
T=Path(__file__).resolve().parent
C=T.parent/'continue2226';H=T.parent/'human_restart';ROOT=T.parents[2]
A=T.parent/'human_feedback2230';I=A/'incident01'
sys.path.insert(0,str(C))
import source26 as s
from source26 import read,sha,bind,n,rows,need,np
import torch,psutil
from collections import Counter
VERSIONS=(1,2)
V=2231;BASE=2230
def write(p,data):
    p.write_text(json.dumps(data,ensure_ascii=False,indent=1,allow_nan=False)+'\n',encoding='utf8',newline='\n')
def tag(v):
    assert v in VERSIONS
    return f'next_v2230_0{v}'
def trial(v):
    ident=tag(v)
    verified=read(I/'series.json')
    group=verified['groups'][v-1]
    assert __debug__ and group['tag']==ident and group['release_checked'] and group['raw_data_verified'] and verified['closed']==12
    log=ROOT/group['live'];spec=bind.identity(BASE,True); ck,digest,sig=bind.actor(BASE)
    assert digest==verified['checkpoint'] and read(log/'profile_restart.json')==spec==read(H/'human'/ident/'plan.json')['profile']
    assert not spec['learning'] and spec['peer']=='human' and spec['jump_only']
    cfg=read(log/'configuration.json');flags=cfg['arguments']
    assert group['run_id']==cfg['run_id']==read(log/'human_partner/collection.json')['run_id']
    assert flags['mode']=='evaluate' and flags['opponent_styles']==['human335_v1'] and not flags['live_human_ppo']
    assert Path(flags['resume']).resolve()==ck and flags['cpu_stochastic_evaluation'] and not flags['deterministic_evaluation']
    eps=list(rows(log/'episodes.jsonl'))
    assert [e['episode_id']for e in eps]==group['kept_episode_ids'] and len(eps)==(3 if v==1 else 9)
    for i,(e,proof) in enumerate(zip(eps,[r for r in verified['games']if r['group']==ident],strict=True),1):
        assert e['episode_id']==proof['episode'] and e['terminal'] and not e['truncated'] and e['policy_version']==BASE
        assert e['initial_hp']==[2612]*2 and e['opponent_style']=='human335_v1' and proof['result']==e['outcome']
        assert proof['score']['net']==e['damage_dealt']-e['damage_taken']
    return log,eps
def get(v=BASE,generators=None):
    ck,digest,sig=bind.actor(v)
    with patch.object(s,'V',v),patch.object(s,'BASE',ck),patch.object(s,'DIGEST',digest):
        return s.actor(generators)
def reconstruct(v):
    log,eps=trial(v)
    ck,digest,sig=bind.actor(BASE)
    origin=s.replay.rows;skipped=Counter()
    def closed(path):
        for t in origin(path):
            if Path(path).name=='transitions.jsonl' and t.get('event')=='transition' and t['before']['episode_id']not in {e['episode_id']for e in eps}:
                assert v==1 and t['before']['episode_id']==eps[0]['episode_id'][:-1]+'4'
                skipped[t['before']['episode_id']]+=1
                continue
            yield t
    with patch.object(s,'V',BASE),patch.object(s,'BASE',ck),patch.object(s,'DIGEST',digest),patch.object(s.replay,'rows',closed):
        s.replay_rows(log,eps,T/'replay'/tag(v),tag(v))
    write(T/'replay'/tag(v)/'interrupted_excluded.json',dict(skipped))
if __name__=='__main__':
    torch.set_num_threads(1)
    for v in map(int,sys.argv[1:]):
        psutil.Process().cpu_affinity([2*v])
        print('reconstruct',v,flush=True)
        reconstruct(v)
