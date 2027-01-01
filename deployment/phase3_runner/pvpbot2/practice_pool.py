"""A separate Mod Engine data overlay for the 2.0.3 private training pool."""
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import tomllib

BASE_HASH='9b677f613a88a345ec988ad14baff1b8ad938347ed80773a8a747dd73d7bb348'
BASE_CONFIG_HASH='3a73768622260133f383c85a39895f24afe55b97542df8bdbc7341589368d976'
TABLE_HASH='58dbb4b7e5ff1535ed7268b8b986fd97a116e9e70d7fa27b2cd12e89ad819e9e'
NAME='PVPBOT 泳池训练版 2.0.3'
DEN=Path('ModFiles/DenMaps/1.7.0-beta19')
ENGINE=Path('ModFiles/ModEngine/v2.1.0')
DATA=DEN/'mod_files/file_modding'
OVERLAY='pvpbot_crab_override'
CONFIG='pvpbot_training.toml'
SELECTOR=Path('configs/local/training_desk/pool_edition.json')

pool_home = None
active_profile = None

def base_launcher():
    if pool_home is None:
        raise ValueError("尚未识别当前泳池")
    return pool_home / 'Play Mod.bat'

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def configuration(root,base):
    config=tomllib.loads((base/DEN/'config_DenMaps_1.7.0-beta19.toml').read_text(encoding='utf-8-sig'))
    profile=active_profile
    loaded={Path(row['path']).resolve() for row in profile['files'] if row['require_loaded']}
    registered=[(base/DEN/dll).resolve() for dll in config['modengine']['external_dlls']]
    dlls=[p for p in registered if p in loaded]
    if not {'ersc.dll','ermerchant.dll','eldenring_alt_saves.dll'}<={p.name for p in dlls}:
        raise ValueError('原版已验证的联机、存档与商店组件不全')
    if any(p.name not in ('DEN-Maps.dll','EldenRingScriptExtender.dll') for p in set(registered)-set(dlls)):
        raise ValueError('原版扩展清单已改变')
    quoted=lambda p:json.dumps(p.as_posix(),ensure_ascii=False)
    return ('[modengine]\ndebug = false\nexternal_dlls = ['+', '.join(quoted(p) for p in dlls)+']\n'
            '[extension.mod_loader]\nenabled = true\nmods = [\n'
            '  {enabled=true, name="PVPBOT-crab", path="'+OVERLAY+'"},\n'
            '  {enabled=true, name="original-den-pool", path='+quoted(base/DATA)+'}\n]\n').encode('utf8')

def verify_duel_pool(root,started):
    """Allow the stock private pool for manual lock-on only, never for training."""
    base=base_launcher().parent.resolve(strict=True)
    logs=base/ENGINE/'modengine2/logs'
    log=max(logs.glob('modengine_*.log'),key=lambda p:p.name)
    lines=log.read_bytes().splitlines()
    start=max((i for i,line in enumerate(lines) if b'Attempting to load global config at' in line),default=-1)
    if start<0:
        raise ValueError('未读到本次泳池启动记录')
    block=lines[start:]
    stamp=datetime.strptime(block[0][1:24].decode('ascii'),'%Y-%m-%d %H:%M:%S.%f').timestamp()
    configs=[line.split(b'mod settings config at ',1)[1].strip() for line in block
             if b'mod settings config at ' in line]
    paths=[line.split(b'Resolved mod path to ',1)[1].strip() for line in block
           if b'Resolved mod path to ' in line]
    if not -1<=stamp-started<=45 or len(configs)!=1:
        raise ValueError('泳池启动时间或配置记录不符')
    if configs[0].lower().endswith(CONFIG.encode('ascii')):
        return verify(root,started)
    # Windows emits the settings path in the local codepage and the mod path in UTF-8.
    def matches(raw,expected):
        for enc in ('utf-8','gbk'):
            try:
                if Path(raw.decode(enc)).resolve(strict=True)==expected.resolve(strict=True):
                    return True
            except (UnicodeError,ValueError,OSError):
                continue
        return False
    conf=base/DEN/'config_DenMaps_1.7.0-beta19.toml'
    table=base/DATA/'regulation.bin'
    if (len(paths)!=1 or not matches(configs[0],conf) or not matches(paths[0],base/DATA)
            or digest(conf)!=BASE_CONFIG_HASH or digest(table)!=BASE_HASH):
        raise ValueError('普通泳池 2.0.3 启动路径、配置或参数包不符')
    return dict(edition='pool_203_standard',base_table_sha256=BASE_HASH,table_sha256=BASE_HASH,
                configuration_sha256=BASE_CONFIG_HASH,process_started=started,log=str(log))

def verify(root,started):
    base=base_launcher().parent
    dest=base.parent/NAME
    tab=dest/OVERLAY/'regulation.bin'
    if (sorted(p.name for p in tab.parent.iterdir())!=['regulation.bin']
            or digest(tab)!=TABLE_HASH or (dest/CONFIG).read_bytes()!=configuration(root,base)):
        raise ValueError('训练专版参数包或 Mod Engine 配置不符')
    logs=base/ENGINE/'modengine2/logs'
    log=max(logs.glob('modengine_*.log'),key=lambda p:p.name)
    lines=log.read_bytes().decode('utf-8',errors='replace').splitlines()
    start=max((i for i,line in enumerate(lines) if 'Attempting to load global config at' in line),default=-1)
    if start<0:raise ValueError('未读到本次 Mod Engine 启动记录')
    block=lines[start:]
    ts=datetime.strptime(block[0][1:24],'%Y-%m-%d %H:%M:%S.%f').timestamp()
    paths=[line.replace('\\','/').rstrip().lower() for line in block if 'Resolved mod path to' in line]
    if (not -1<=ts-started<=45 or not any('mod settings config at' in line and CONFIG in line for line in block)
            or len(paths)!=2 or not paths[0].endswith('/'+OVERLAY) or not paths[1].endswith('/mod_files/file_modding')):
        raise ValueError('当前游戏未核实按训练版配置加载螃蟹参数和原版地图')
    return dict(edition='pool_203_crab_v1',base_table_sha256=BASE_HASH,table_sha256=TABLE_HASH,
                configuration_sha256=digest(dest/CONFIG),process_started=started,log=str(log))
