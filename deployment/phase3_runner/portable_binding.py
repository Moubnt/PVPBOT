"""One verified, frozen, data-only actor per runner process."""
from contextvars import ContextVar
import hashlib
import json
import os
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parent
if sys.platform=='win32' and (ROOT/'runtime').is_dir():
    _dll=os.add_dll_directory(str(ROOT/'runtime/Lib/site-packages/pywin32_system32'))
from release_ids import VERSIONS, COMMON
proof=ContextVar("exported_proof")

def checked(path,digest):
    blob=path.read_bytes()
    if hashlib.sha256(blob).hexdigest()!=digest:raise ValueError(f'内容校验失败 · {path.name}')
    return blob

def validate_actor(v):
    if type(v) is not int or v not in VERSIONS:raise ValueError('未选择有效的模型版本')
    folder=ROOT/f'models/V{v}'
    index=json.loads(checked(folder/'index.json',VERSIONS[v]))
    if (index['version']!=v or index['source']['policy_version']!=v or set(index['files'])!=
            {'guard.json','jump.json','turn.json','weights.npz','model.json','calibration48.json'}):
        raise ValueError('版本或模型组件不匹配')
    if not (ROOT/'data/frame_data/1.17/catalog.json.gz').is_file():
        raise ValueError('缺少帧表。请先运行 import_frames.cmd 导入有权使用的本地数据。')
    for name,h in COMMON.items():checked(ROOT/name,h)
    for name,h in index['files'].items():checked(folder/name,h)
    return index

def load_actor(v, *, seed=None):
    import numpy as np
    import torch
    from pvpbot2.full_opponent_backend import FullOpponentBackend
    from pvpbot2.neutral_light_readout import NeutralLightPolicy
    from pvpbot2.roll_turn_option import RollTurnOption
    from pvpbot2.guard_direction_policy import GuardDirectionPolicy
    import jump_policy
    import calibration48
    from probe_policy import verify
    index=validate_actor(v)
    folder=ROOT/f'models/V{v}'
    def payload(name):return json.loads(checked(folder/name,index['files'][name]))
    meta=payload('model.json')
    if index['source']!=meta['source']:raise ValueError('版本标识不一致')
    torch.set_num_threads(1)
    class ClientAdapter(FullOpponentBackend):
        def reset(self,*args,**kwargs):
            super().reset(*args,**kwargs)
            self.backend.full_tactic_manager.guard_reset_option.enable_direction_policy(self.directions)
            if not self.runtime._guard_reset_execution.allow_directional:raise ValueError('方向分支未启用')
    token=proof.set(meta['proof'])
    try:
        actor=ClientAdapter(ROOT,ROOT/'runs/adapter',meta)
    finally:
        proof.reset(token)
    b=actor.backend
    if (b.observation_space.shape!=(8822,) or list(b.action_space.nvec)!=[9,3,16]
            or abs(actor.period_s-1/30)>1e-7):
        raise ValueError('模型输入、动作或决策周期不一致')
    policy=NeutralLightPolicy(b.observation_space,b.action_space,lambda _:1e-4,**meta['policy_kwargs'])
    with np.load(folder/'weights.npz',allow_pickle=False) as arrays:
        policy.load_state_dict({key:torch.from_numpy(arrays[key]) for key in arrays},strict=True)
    policy.eval().requires_grad_(False)
    policy.frozen_human_native_roll=True
    manager=b.full_tactic_manager
    if manager.config['guard_reset_exploration']!=policy.guard_reset_exploration:
        raise ValueError('重置分支配置不一致')
    manager.guard_mix_prior=calibration48.attach(policy,payload('calibration48.json'))
    # Independent, run-scoped streams for the two auxiliary policies.
    actor.stream_id = os.urandom(16).hex() if seed is None else str(seed)
    def stream(label):
        name = f'V{v}/{label}/{actor.stream_id}'.encode()
        return int.from_bytes(hashlib.sha256(name).digest()[:4], 'big')
    b.roll_turn_option=RollTurnOption.load(folder/'turn.json',seed=stream('turn'))
    actor.directions=GuardDirectionPolicy.load(folder/'guard.json',seed=stream('guard'))
    actor.evaluation_seed = int.from_bytes(os.urandom(4),'big')
    actor.trial = 0
    b.rng = np.random.default_rng(actor.evaluation_seed)
    b.jump_policy_v2231b=jump=jump_policy.Adapter(b,payload('jump.json'))
    verify(policy,jump,meta['reference'],VERSIONS[v])
    actor.policy=lambda tensor,*,deterministic,action_masks:jump.infer(policy,tensor,action_masks,deterministic)
    actor.version=v
    return actor

class Session:
    def __init__(self,v,code,first):
        if (v not in VERSIONS or not re.fullmatch('[A-Z0-9]{6,12}',code)
                or type(first)!=int or not 1<=first<=9999):
            raise ValueError('内部会话编号或模型版本无效')
        self.version,self.code,self.next=v,code,first

    def allocate(self):
        if self.next>9999:raise ValueError('请重新载入模型以开始新会话')
        key={'round':self.next,'session_code':self.code}
        self.next+=1
        return key

def outcome(hp):
    if not hp or len(hp)!=2 or min(hp)!=0:return '未判定'
    return '同归' if max(hp)==0 else ('模型胜' if hp[0] else '玩家胜')
