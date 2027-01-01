"""Assemble a private CPython 3.12 runtime from an installed, locked toolchain and a CPU wheel."""
import argparse
from pathlib import Path
import json,shutil,sys,zipfile,hashlib,csv,base64,io
from importlib import metadata

TORCH_SHA='0bc887068772233f532b51a3e8c8cfc682ae62bef74bf4e0c53526c8b9e4138f'
def copydir(src,dst,*,extra=()):
    ignore=shutil.ignore_patterns('__pycache__','*.pyc','*.pyo','test','tests','*.pdb','*.lib','*.exp','*.ipynb','*.chm','*.lnk',*extra)
    shutil.copytree(src,dst,ignore=ignore,dirs_exist_ok=True)

def build(dest,wheel):
    assert sys.version_info[:2]==(3,12) and sys.platform=='win32'
    assert wheel.name=='torch-2.7.1+cpu-cp312-cp312-win_amd64.whl'
    assert hashlib.file_digest(wheel.open('rb'),'sha256').hexdigest()==TORCH_SHA
    rt=dest/'runtime'
    if rt.exists():raise FileExistsError(rt)
    rt.mkdir(parents=True)
    base=Path(sys.base_prefix)
    for f in ('LICENSE.txt','python.exe','pythonw.exe','python312.dll','python3.dll','vcruntime140.dll','vcruntime140_1.dll'):
        shutil.copy2(base/f,rt/f)
    for nm in ('DLLs','Lib','tcl'):
        copydir(base/nm,rt/nm,extra=('site-packages','idlelib','ensurepip','turtledemo'))
    sp=rt/'Lib/site-packages'
    sp.mkdir(exist_ok=True)
    venv=Path(sys.prefix)/'Lib/site-packages'
    modules='PIL cloudpickle colorama cv2 cycler dateutil farama_notifications filelock fontTools gymnasium kiwisolver matplotlib mpl_toolkits mpmath networkx numpy numpy.libs packaging pandas pandas.libs psutil pyparsing sb3_contrib stable_baselines3 sympy win32 win32com win32comext pywin32_system32 pymem pynput six.py typing_extensions.py fsspec jinja2 markupsafe tzdata contourpy pythoncom.py windows_capture'.split()
    for name in modules:
        path=venv/name
        if path.is_dir():
            copydir(path,sp/name,extra=('Demos','demos','cache','gen_py'))
        elif path.is_file():
            shutil.copy2(path,sp/name)
        elif name not in ('pandas.libs',):
            raise FileNotFoundError(path)
    records={'python':sys.version,'torch':'2.7.1+cpu'}
    for d in metadata.distributions(path=[str(venv)]):
        top={f.parts[0] for f in d.files or []}
        if not top.intersection(modules):continue
        name=d.metadata['Name']
        records[name]=d.version
        info=d._path
        copydir(info,sp/info.name,extra=('direct_url.json','RECORD','REQUESTED','INSTALLER'))
    print('runtime',len(records),flush=True)
    with zipfile.ZipFile(wheel) as z:
        for name in z.namelist():
            if name.endswith('/') or name.startswith(('torch/include/','torch/test/')) or name.endswith(('.lib','.pdb','.pyc','.exp','.h')):continue
            if '..' in Path(name).parts or Path(name).is_absolute():raise ValueError(name)
            z.extract(name,sp)
    # No ambient PYTHONPATH, local-user packages, sitecustomize or executable .pth files.
    (rt/'python312._pth').write_text('.\nDLLs\nLib\nLib/site-packages\nLib/site-packages/win32\nLib/site-packages/win32/lib\nLib/site-packages/pywin32_system32\n..\n',encoding='ascii')
    (dest/'runtime.json').write_text(json.dumps(records,indent=2),encoding='utf8')
    print('built',rt,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest',type=Path)
    p.add_argument('wheel',type=Path)
    a=p.parse_args()
    build(a.dest,a.wheel)
