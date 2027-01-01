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

def locate_pool(files, modules):
    """Match complete relative paths, not just module names or desktop folders."""
    roots=set()
    loaded=[Path(p) for p in modules]
    for item in files:
        if not item['require_loaded']:
            continue
        rel=Path(item['path'])
        if not rel.parts or rel.anchor or '..' in rel.parts:
            raise ValueError('泳池组件清单路径异常')
        matches=[p for p in loaded if p.is_absolute() and p.name == rel.name]
        if len(matches)!=1 or Path(*matches[0].parts[-len(rel.parts):]) != rel:
            raise ValueError('未识别到完整的泳池组件，请确认已用匹配的泳池启动游戏')
        roots.add(matches[0].parents[len(rel.parts)-1])
    if len(roots)!=1:
        raise ValueError('泳池组件来自不同目录，请检查游戏启动版本')
    return roots.pop()

def configure_pool(pid):
    from pvpbot2 import game_semantics, practice_pool
    # A restarted process must never inherit the previous installation.
    practice_pool.pool_home=None
    game_semantics.active_profile=practice_pool.active_profile=None
    loaded=game_semantics._running_game_modules()
    if loaded['pid']!=pid or Path(loaded['executable_path']).name.casefold()!='eldenring.exe':
        raise ValueError('游戏进程已变化，请等待重新识别')
    data=json.loads(checked(ROOT/'configs/pool_files.json',COMMON['configs/pool_files.json']))
    folder=locate_pool(data['files'],loaded['module_paths']).resolve(strict=True)
    if not (folder/'ModFiles').is_dir() or not (folder/'Play Mod.bat').is_file():
        raise ValueError('未找到完整的泳池安装，请检查原版泳池文件')
    # The second verified 2.0.3 installation also loads this stock extension.
    # Keep every existing check, including the exact generated training TOML.
    ext = practice_pool.DEN / 'mod_files' / 'EldenRingScriptExtender.dll'
    matches = [Path(p) for p in loaded['module_paths'] if Path(p).name.casefold() == ext.name.casefold()]
    if matches:
        if len(matches) != 1 or matches[0].resolve(strict=True) != (folder / ext).resolve(strict=True):
            raise ValueError('泳池扩展的加载路径不符或存在多个同名模块')
        if not any(Path(row['path']) == ext for row in data['files']):
            data['files'].append(dict(path=ext.as_posix(), require_loaded=True,
                sha256='090c0d6d763daa1287c24f97b1e1056025961a3269764d997f4c95abf5bb9861'))
    for item in data['files']:
        file=(folder/item['path']).resolve(strict=True)
        if not file.is_relative_to(folder) or not file.is_file():
            raise ValueError('泳池组件路径有误')
        item['path']=os.fspath(file)
    practice_pool.pool_home=folder
    game_semantics.active_profile=practice_pool.active_profile=data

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
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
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
    b.roll_turn_option=RollTurnOption.load(folder/'turn.json',seed=seed)
    actor.directions=GuardDirectionPolicy.load(folder/'guard.json',seed=seed)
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
