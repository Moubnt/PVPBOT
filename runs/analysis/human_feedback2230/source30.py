"""Reconstruct the 12 closed human bouts from their logging actors. No live I/O."""
from pathlib import Path
import sys,json,hashlib
from unittest.mock import patch
T=Path(__file__).resolve().parent
C=T.parent/'continue2226'
H=T.parent/'human_restart'
ROOT=T.parents[2]
sys.path.insert(0,str(C))
import source26 as s
from source26 import read,sha,bind,n,rows,need,np
import torch
from collections import Counter
VERSIONS=(2229,2227)
V=2230
def write(p,data):
    p.write_text(json.dumps(data,ensure_ascii=False,indent=1,allow_nan=False)+'\n',encoding='utf8',newline='\n')
def tag(v):
    assert v in VERSIONS
    return f'next_v{v}_01'
def trial(v):
    assert __debug__
    ident=tag(v)
    folder=H/'human'/ident
    spec=bind.identity(v,True)
    ck,digest,sig=bind.actor(v)
    hand=read(C/'handoff.json')['variants'][str(v)]
    assert digest==hand['manifest_sha256']==spec['checkpoint_sha256'] and hand['model_sha256']==spec['weights_sha256']
    log=ROOT/'runs/live'/f'human_restart_v{v}_{ident}'
    cfg=read(log/'configuration.json')
    flags=cfg['arguments']
    result=read(folder/'result.json')
    plan=read(folder/'plan.json')
    release=read(folder/'release.json')
    score=read(folder/'health_review.json')
    actual=read(log/'run_summary.json')
    peer=read(log/'human_partner/collection.json')
    rid=cfg['run_id']
    assert read(log/'profile_restart.json')==spec==plan['profile']==result['source']
    assert not spec['learning'] and spec['peer']=='human' and spec['jump_only']
    assert rid==result['run_id']==release['peer']['run_id']==score['run_id']==actual['run_id']==peer['run_id']
    assert not plan['training'] and not actual['training_batches'] and not result['updates'] and peer['raw_data_verified']
    assert release['host'] and release['peer_verified'] and not release['errors'] and not release['abort'] and not release['returncode']
    assert release['peer']['phase']=='stopped' and not read(log/'journal_close.json')['errors']
    assert flags['mode']=='evaluate' and flags['opponent_styles']==['human335_v1'] and not flags['live_human_ppo']
    assert Path(flags['resume']).resolve()==ck and flags['cpu_stochastic_evaluation'] and not flags['deterministic_evaluation']
    eps=list(rows(log/'episodes.jsonl'))
    assert len(eps)==plan['episodes']==6==len(score['games'])==flags['eval_episodes']
    for i,(e,proof) in enumerate(zip(eps,score['games'],strict=True),1):
        assert e['episode_id']==rid+':D_pvp:'+str(i) and e['terminal'] and not e['truncated'] and e['policy_version']==v
        assert e['initial_hp']==[2612]*2 and e['opponent_style']=='human335_v1' and proof['result']==e['outcome']
        assert proof['score']['net']==e['damage_dealt']-e['damage_taken']
    return log,eps
def get(v=2229,generators=None):
    ck,digest,sig=bind.actor(v)
    with patch.object(s,'V',v),patch.object(s,'BASE',ck),patch.object(s,'DIGEST',digest):
        return s.actor(generators)
def reconstruct(v):
    log,eps=trial(v)
    ck,digest,sig=bind.actor(v)
    with patch.object(s,'V',v),patch.object(s,'BASE',ck),patch.object(s,'DIGEST',digest):
        s.replay_rows(log,eps,T/'replay'/tag(v),tag(v))
if __name__=='__main__':
    torch.set_num_threads(1)
    for v in map(int,sys.argv[1:]):
        print('reconstruct',v,flush=True)
        reconstruct(v)
