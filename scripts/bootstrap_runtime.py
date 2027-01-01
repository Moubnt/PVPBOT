"""Install an isolated runtime inside this node; never creates a node or inputs."""
from pathlib import Path
import importlib.metadata
import json
import subprocess
import sys
import venv

ROOT=Path(__file__).resolve().parents[1]


def main():
    python=ROOT/'.venv/Scripts/python.exe'
    if not python.exists():
        venv.EnvBuilder(with_pip=True).create(ROOT/'.venv')
    psutil_wheel=ROOT/'dependencies/psutil-7.0.0-cp37-abi3-win_amd64.whl'
    requirements=['Pymem==1.14.0','pynput==1.8.2','pywin32==312',
                  str(psutil_wheel) if psutil_wheel.is_file() else 'psutil==7.0.0']
    if '--capture' in sys.argv:
        requirements+=['numpy==2.2.6','windows-capture==2.0.0','bettercam==1.0.0','opencv-python==5.0.0.93']
    subprocess.run([str(python),'-m','pip','install','--timeout','60','--retries','5',*requirements],check=True)
    result=subprocess.run([str(python),'-m','pip','freeze'],check=True,capture_output=True,text=True)
    out=ROOT/'runs/takeover';out.mkdir(parents=True,exist_ok=True)
    (out/'runtime-lock.txt').write_text(result.stdout,encoding='utf-8')
    print(json.dumps({'complete':True,'python':str(python),'input_sent':False}))


if __name__=='__main__': main()
