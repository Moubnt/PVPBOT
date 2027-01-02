"""Build offline from a public source checkout and extracted Windows distribution."""
import argparse
import hashlib
from pathlib import Path
import json
import re
import zipfile

HERE=Path(__file__).resolve().parent

def digest(f):
    with f.open('rb') as io:return hashlib.file_digest(io,'sha256').hexdigest()

def files(src):
    yield 'scripts/hp_micro_worker.py',src/'scripts/hp_micro_worker.py'
    for folder in ('configs','data','pvpbot','pvpbot2'):
        for f in sorted((src/folder).rglob('*')):
            if f.is_file() and f.suffix in ('.py','.json','.toml','.gz') and 'local' not in f.parts:
                yield f.relative_to(src).as_posix(),f
    for n in ('calibration48.py','jump_policy.py','portable_binding.py','probe_policy.py','panel.py','duel_keys.py','ui_language.py','runner_keys.py',
              'selftest.py','run.cmd','test.cmd','README.md','MODEL_LICENSE.md','import_frames.py','import_frames.cmd','runtime.json','rebuild.py','release_ids.py'):
        yield n,src/n

def make_package(src,bundle,out,*,only=None):
    # Do not import any module from a possibly modified distribution.
    import ast
    declarations=ast.parse((src/'release_ids.py').read_text(encoding='utf8'))
    values={s.targets[0].id:ast.literal_eval(s.value) for s in declarations.body}
    versions=values['VERSIONS']
    choices=versions if only is None else {only:versions[only]}
    common=values['COMMON']
    for path,h in common.items():
        if path.startswith('data/frame_data/1.17/'):continue
        origin=src/path
        if not origin.resolve().is_relative_to(src.resolve()) or digest(origin)!=h:raise ValueError(f'Invalid common asset {path}')
    if digest(bundle/'runtime.json')!=digest(src/'runtime.json'):raise ValueError('Runtime mismatch')
    inventory=dict(files(src))
    inventory={n:f for n,f in inventory.items() if not n.startswith('data/frame_data/1.17/')}
    builder='data/frame_data/legacy/build_v5_frame_catalog.py'
    if builder not in inventory:
        inventory[builder]=src.parents[1]/builder
    if not inventory[builder].is_file():raise ValueError('Missing offline frame converter')
    for v,expected in choices.items():
        d=bundle/'models'/f'V{v}'
        manifest=d/'index.json'
        if digest(manifest)!=expected:raise ValueError(f'Manifest mismatch V{v}')
        index=json.loads(manifest.read_bytes())
        if index['version']!=v or index['source']['policy_version']!=v:raise ValueError('Model mismatch')
        inventory[manifest.relative_to(bundle).as_posix()]=manifest
        for name,h in index['files'].items():
            f=d/name
            if Path(name).name!=name or digest(f)!=h:raise ValueError(f'Invalid model asset {v} {name}')
            inventory[f.relative_to(bundle).as_posix()]=f
    for py in inventory.values():
        if py.suffix=='.py':compile(py.read_bytes(),py.name,'exec')
    inventory['代打面板.cmd']=src/'run.cmd'
    for f in sorted((bundle/'runtime').rglob('*')):
        if not f.is_file() or '__pycache__' in f.parts or f.suffix in ('.pyc','.pyo'):continue
        rel=f.relative_to(bundle).as_posix()
        if f.is_symlink() or not f.resolve().is_relative_to(bundle.resolve()/'runtime'):
            raise ValueError(f'Unexpected link {rel}')
        inventory[rel]=f
    if 'runtime/python.exe' not in inventory:raise ValueError('Missing portable Python')
    out.parent.mkdir(parents=True,exist_ok=True)
    prefix='PVPBOT-Runner/'
    with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=False) as z:
        for name,path in sorted(inventory.items()):
            if not name.startswith('runtime/') and path.suffix in ('.json','.toml','.py','.md','.cmd'):
                text=path.read_text('utf8')
                if re.search(r'(?i)\b[a-z]:[\\/]|192\.168\.\d+\.|[a-z]:(?:/|\\)users(?:/|\\)|BEGIN [A-Z ]*PRIVATE KEY',text):
                    raise ValueError('Review private fields '+name)
            if name=='release_ids.py':
                z.writestr(prefix+name,'VERSIONS='+repr(choices)+'\nCOMMON='+repr(common)+'\n')
            else:z.write(path,prefix+name)
    if out.stat().st_size>=2**31:raise ValueError('Release ZIP exceeds size limit')
    with zipfile.ZipFile(out) as z:
        bad=z.testzip()
        if bad:raise ValueError('Corrupt ZIP member '+bad)
    print(json.dumps(dict(versions=list(choices),sha256=digest(out),size=out.stat().st_size,
                          files=len(inventory),filename=out.name),indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('bundle',type=Path,help='Extracted official package with runtime/ and models/')
    parser.add_argument('out',type=Path,help='A new ZIP file')
    parser.add_argument('--only',type=int,help='Include only this available version')
    args=parser.parse_args()
    make_package(HERE,args.bundle.resolve(),args.out.resolve(),only=args.only)
