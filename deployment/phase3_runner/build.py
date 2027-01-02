"""Assemble the offline client from the sealed research tree. No game IO here."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import shutil
import zipfile
from export_model import ROOT, sha, read, copy

SRC=Path(__file__).resolve().parent

def replace(s,old,new):
    if s.count(old)!=1:raise ValueError('Unexpected source revision at '+old[:80])
    return s.replace(old,new)

def span(s,before,after,new):
    a=s.index(before)
    b=s.index(after,a+1)
    return s[:a]+new+s[b:]

def adapt(name,s):
    if name=='practice_pool':
        s=span(s,'def base_launcher():','def digest(path):',"""pool_home = None
active_profile = None

def base_launcher():
    if pool_home is None:
        raise ValueError("尚未识别当前泳池")
    return pool_home / 'Play Mod.bat'

""")
        s=replace(s,"profile=json.loads((root/'configs/local/game_semantics.json').read_text(encoding='utf-8-sig'))","profile=active_profile")
        s=span(s,'def install(root):','def verify_duel_pool(root,started):','')
    elif name=='game_semantics':
        s=replace(s,'if not profile_path.exists():','if not globals().get("active_profile"):')
        s=replace(s,'raw = profile_path.read_bytes()','raw = json.dumps(active_profile).encode("utf-8")')
    elif name=='frame_data':
        s=replace(s,'root / "animations.json"','root / "events.json"')
        s=replace(s,'weapons=json.loads((root / "EquipParamWeapon.json").read_bytes())','weapons=[]')
    elif name=='full_pvp_env':
        s=replace(s,'from .full_tactics import FullTactics','from .portable_evidence import FullTactics')
    elif name=='backroll_light':
        s=span(s,'        self.ranges={};self.evidence=[]','        self.reset()',"""        # Exported only after the original evidence and Space/R1 events passed.
        from portable_binding import proof
        measured = proof.get()
        if config != measured['backroll'] or frames.manifest['catalog']['sha256'] != measured['catalog']:
            raise ValueError('calibration source mismatch')
        self.evidence = list(config['evidence'])
        self.ranges = {(tuple(k[0]),k[1],k[2]):tuple(v) for k,v in measured['ranges']}
        if not self.ranges: raise ValueError('empty measured ranges')
""")
    elif name=='full_tactics':
        s=replace(s,"""        for relative, expected in self.config['evidence_sha256'].items():
            if hashlib.sha256((self.backend.root/relative).read_bytes()).hexdigest()!=expected:
                raise ValueError('full tactic evidence changed: '+relative)""","""        # The distribution pins the calibrated summary instead of the private replays.
        from portable_binding import proof
        if self.config['evidence_sha256'] != proof.get()['evidence']:
            raise ValueError('full tactic evidence identity mismatch')""")
    elif name=='duel_recording':
        s=replace(s,'schema="duel_local_v1"','schema="duel_local_v2", side="host", session_code=stats["session_code"], round=stats["round"], t_us=0')
        s=replace(s,'started=stats["started"], hz=30','hz=30')
        s=replace(s,'self.path = self.root / f\'{stamp}_{stats["session"]}.jsonl.gz\'',
                  '''self.path = self.root / f'{stats["session_code"]}_{stats["round"]:04d}_host_{stats["session"][:10]}.jsonl.gz' ''')
        s=replace(s,'            self.items.put_nowait(data)','''            data["t_us"] = round(data["t"] * 1_000_000)
            self.items.put_nowait(data)''')
        s=replace(s,'            event = dict(kind="frame"','''            if not self.frames:
                self.origin = row["monotonic"]
            event = dict(kind="frame"''')
        s=replace(s,'        if not stats.get("released") or self.frames','''        self.footer.update(t_us=round(self.footer["t"]*1_000_000), result=stats.get("outcome","未判定"))
        if not stats.get("released") or self.frames''')
    elif name in ('live_io','duel_assist', 'stop_light_execution', 'input_runtime'):
        # Use the same hotkey, lock and execution timing path as rebuild.py.
        return (SRC/'pvpbot2'/f'{name}.py').read_text(encoding='utf8')
    return s

def place(path,text):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.suffix=='.py':compile(text,str(path),'exec')
    path.write_text(text,encoding='utf8',newline='\n')

def stage(dest,export,versions):
    versions=list(dict.fromkeys(versions))
    if not versions:raise ValueError('choose at least one candidate')
    for n in ('scripts/hp_micro_worker.py','pvpbot2/input_event_journal.py','pvpbot2/hp_micro.py','pvpbot2/duel_local.py','pvpbot2/duel_core.py'):
        copy(SRC/n,dest/n)
    for n in (SRC/'runtime_modules.txt').read_text().splitlines():
        path=Path('pvpbot2',n+'.py')
        src=(ROOT/path).read_text(encoding='utf8')
        updated=adapt(n,src)
        if n=='full_tactics':
            code=updated[updated.index('    def verify_evidence('):]
            code=code[:code.index('\n    def ',1)]
            place(dest/'pvpbot2/portable_evidence.py',
                  'from .full_tactics import *\n\nclass FullTactics(FullTactics):\n'+code)
            updated=src
        if src==updated:copy(ROOT/path,dest/path)
        else:place(dest/path,updated)
    for n in ['__init__.py','memory/__init__.py','input/__init__.py','memory/elden_ring.py','input/action_executor.py']:
        path=Path('pvpbot',n)
        if n=='memory/elden_ring.py':
            s=(ROOT/path).read_text(encoding='utf8')
            s=re.sub(r'当前实测 slot 0=.*?。','',s)
            s=span(s,'    In the current validation run slot 0','    """\n\n    def __init__','')
            place(dest/path,s)
        else:copy(ROOT/path,dest/path)
    copy(ROOT/'runs/analysis/human_feedback2248/calibration48.py',dest/'calibration48.py')
    jump=ROOT/'runs/analysis/human_feedback2231'
    context=(jump/'contexts.py').read_text(encoding='utf8')
    ctx=context[context.index('def context('):context.index('def make(')].strip()
    place(dest/'jump_policy.py',replace((jump/'jump_policy.py').read_text(encoding='utf8'),'from .contexts import context',ctx))
    for n in ('guard.json','turn.json','jump.json','calibration48.json','weights.npz','model.json','index.json'):
        for v in versions:
            path=Path(f'models/V{v}',n)
            copy(export/path,dest/path)
    for folder in ('data','configs'):
        for f in (export/folder).rglob('*'):
            if f.is_file(): copy(f,dest/f.relative_to(export))
    for n in ('portable_binding.py','probe_policy.py','panel.py','duel_keys.py','ui_language.py','runner_keys.py','selftest.py','README.md','MODEL_LICENSE.md','import_frames.py','import_frames.cmd','rebuild.py','run.cmd','test.cmd'):
        if (SRC/n).exists():copy(SRC/n,dest/n)
    copy(ROOT/'data/frame_data/legacy/build_v5_frame_catalog.py',dest/'data/frame_data/legacy/build_v5_frame_catalog.py')
    vlist={v:sha(dest/f'models/V{v}/index.json') for v in versions}
    common={f.relative_to(dest).as_posix():sha(f) for folder in ('configs','data')
            for f in sorted((dest/folder).rglob('*')) if f.is_file() and f.name!='build_v5_frame_catalog.py'}
    place(dest/'release_ids.py','VERSIONS='+repr(vlist)+'\nCOMMON='+repr(common)+'\n')
    print(vlist)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest',type=Path)
    p.add_argument('export',type=Path)
    p.add_argument('versions',nargs='+',type=int)
    a=p.parse_args()
    stage(a.dest,a.export,a.versions)
