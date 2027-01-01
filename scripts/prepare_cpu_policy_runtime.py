"""Explicit dependency preparation for the paired frozen CPU policy, no input."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--install',action='store_true');p.add_argument('--wheel-parts-manifest',type=Path)
    p.add_argument('--wheelhouse',type=Path)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    required={'torch':'2.7.1','stable-baselines3':'2.7.1','sb3-contrib':'2.7.1','gymnasium':'1.2.3','numpy':'2.2.6'}
    before={}
    for name in required:
        try:before[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:before[name]=None
    if a.install:
        with (a.output/'install.log').open('w',encoding='utf-8') as log:
            if before['torch'] is None or before['torch'].split('+')[0]!=required['torch']:
                if a.wheel_parts_manifest:
                    root=Path(__file__).resolve().parents[1]
                    manifest=json.loads(a.wheel_parts_manifest.read_text(encoding='utf-8'))
                    target=(root/manifest['path']).resolve()
                    if not target.is_relative_to(root/'runs/dependencies'):raise ValueError('wheel target outside dependencies')
                    digest=hashlib.sha256()
                    with target.open('wb') as wheel:
                        for part in manifest['parts']:
                            source=(root/part['path']).resolve()
                            if not source.is_relative_to(root/'runs/dependencies'):raise ValueError('part outside dependencies')
                            data=source.read_bytes()
                            if hashlib.sha256(data).hexdigest()!=part['sha256']:raise ValueError('wheel part mismatch')
                            digest.update(data);wheel.write(data)
                    if digest.hexdigest()!=manifest['sha256']:raise ValueError('assembled wheel mismatch')
                    install=[str(target)]
                else:install=['torch==2.7.1','--index-url','https://download.pytorch.org/whl/cpu']
                offline=[] if a.wheelhouse is None else ['--no-index','--find-links',str(a.wheelhouse)]
                subprocess.run([sys.executable,'-m','pip','install',*offline,*install],
                    stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1200)
            missing=[f'{k}=={v}' for k,v in required.items() if k!='torch' and before[k]!=v]
            offline=[] if a.wheelhouse is None else ['--no-index','--find-links',str(a.wheelhouse)]
            if missing:subprocess.run([sys.executable,'-m','pip','install',*offline,*missing],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1200)
    versions={k:importlib.metadata.version(k) for k in required}
    import torch
    import sb3_contrib
    torch.set_num_threads(1)
    (a.output/'completion.json').write_text(json.dumps(dict(before=before,versions=versions,
        torch_cpu_test=float((torch.ones(4,device='cpu')*2).sum()),input_control_used=False,
        python=sys.executable),indent=2),encoding='utf-8')

if __name__=='__main__':main()
