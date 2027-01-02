"""Build the offline Windows folder and ZIP using stock x64 CPython 3.12."""
from __future__ import annotations
import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
NAME="PVPBOT-PlayerCollector-1.1-win-x64"
APP=("player_panel.py","duel_data.py","duel_session.py","pair_review.py","check_portable.py")
SHARED=("pvpbot/__init__.py","pvpbot/memory/__init__.py","pvpbot/memory/elden_ring.py",
        "pvpbot2/__init__.py","pvpbot2/duel_target.py","pvpbot2/primary_clock.py")
RUNTIME=("LICENSE.txt","python.exe","pythonw.exe","python312.dll","python3.dll","vcruntime140.dll","vcruntime140_1.dll")
MODULES=("_bz2.pyd","_ctypes.pyd","_decimal.pyd","_hashlib.pyd","_lzma.pyd","_queue.pyd","_tkinter.pyd",
         "_uuid.pyd","_wmi.pyd","libcrypto-3.dll","libffi-8.dll","pyexpat.pyd","select.pyd","tcl86t.dll",
         "tk86t.dll","unicodedata.pyd","zlib1.dll")
def copy(root,dest,files):
    for name in files:
        path=dest/name
        path.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(root/name,path)

def sha(p):
    with p.open("rb")as f:return hashlib.file_digest(f,"sha256").hexdigest()

def bundle(dest):
    if sys.platform!="win32" or sys.version_info[:2]!=(3,12) or sys.maxsize<2**32:
        raise RuntimeError("Windows x64 CPython 3.12 required")
    base=Path(sys.base_prefix)
    runtime=dest/"runtime";app=dest/"app"
    copy(base,runtime,RUNTIME)
    copy(base/"DLLs",runtime/"DLLs",MODULES)
    # Only the stock library and named dependencies. Never include the user's packages or local settings.
    std=base/"Lib"
    safe=(p for p in sorted(std.rglob("*.py")) if not set(p.relative_to(std).parts).intersection(
              {"site-packages","__pycache__","test","tests","ensurepip","distutils","idlelib","turtledemo","venv","lib2to3"}))
    with zipfile.ZipFile(runtime/"python312.zip","w",compression=zipfile.ZIP_DEFLATED)as z:
        for p in safe:
            if p.name.casefold() in ("sitecustomize.py","usercustomize.py"):continue
            z.write(p,p.relative_to(std).as_posix())
    for folder in ("tcl8","tcl8.6","tk8.6"):
        shutil.copytree(base/"tcl"/folder,runtime/"tcl"/folder,
            ignore=shutil.ignore_patterns("demos","tests","*.pyc","*.pdb","*.lib","*.exp"))
    (runtime/"python312._pth").write_text(".\nDLLs\npython312.zip\nvendor\n../app\n",encoding="ascii")
    copy(HERE,app,APP)
    copy(HERE.parent/"phase3_runner",app,["duel_keys.py","ui_language.py"])
    copy(ROOT,app,SHARED)
    # Older source checkouts include two example character names in the reader's
    # field description and class docstring. Keep those examples out of public files.
    reader=app/"pvpbot/memory/elden_ring.py"
    source=reader.read_text(encoding="utf-8")
    source=re.sub(r"玩家名，UTF-16-LE。当前实测 slot [^\n\x22]+","玩家名，UTF-16-LE。",source)
    source=re.sub(r"In the current validation run slot [^\n]+\n    .+?because matches can contain",
                  "Keep slots configurable because matches can contain",source)
    reader.write_text(source,encoding="utf-8",newline="\n")
    pymem=metadata.distribution("Pymem")
    if pymem.version!="1.14.0":raise RuntimeError("Pymem==1.14.0 required")
    vendor=runtime/"vendor"
    files=[p for p in pymem.files if p.parts[0]=="pymem" and p.suffix==".py" or
           p.parts[0].endswith(".dist-info") and p.name in ("LICENSE","AUTHORS","METADATA")]
    copy(Path(pymem.locate_file("")),vendor,files)
    assert any(vendor.glob("*.dist-info/LICENSE"))
    launcher=dest/"玩家对战采集器.cmd"
    launcher.write_text((HERE/"start.cmd").read_text(encoding="ascii"),encoding="ascii",newline="\r\n")
    shutil.copy2(launcher,dest/"run.cmd")
    shutil.copy2(HERE/"使用说明.md",dest/"请先阅读.txt")
    shutil.copy2(HERE/"依赖说明.md",dest/"第三方说明.txt")
    files={p.relative_to(dest).as_posix():sha(p) for p in sorted(dest.rglob("*")) if p.is_file()}
    (dest/"contents.json").write_text(json.dumps(dict(files=files,python=sys.version.split()[0],pymem=pymem.version),indent=2),encoding="utf8")

def verify(dest):
    runtime=dest/"runtime"
    check=[str(runtime/"python.exe"),"-I","-B","-X","utf8"]
    # Offline isolated tests use the exact packaged modules, no project import path or live game.
    for script in ("test_collector.py","check_portable.py"):
        result=subprocess.run(check+[str(HERE/script)],cwd=dest,
                       capture_output=True,encoding='utf8',errors='replace',creationflags=subprocess.CREATE_NO_WINDOW)
        print(result.stdout, result.stderr,flush=True)
        result.check_returncode()
    subprocess.run([os.environ["COMSPEC"],"/d","/c","玩家对战采集器.cmd","--self-test"],cwd=dest,timeout=30,
                   check=True,creationflags=subprocess.CREATE_NO_WINDOW)
    manifest=json.loads((dest/"contents.json").read_bytes())["files"]
    files={p.relative_to(dest).as_posix():sha(p) for p in sorted(dest.rglob("*")) if p.is_file() and p.name!="contents.json"}
    assert files==manifest
    for name in files:
        if any(x in name.casefold()for x in ("configs/local","__pycache__","recordings/",".pyc",".jsonl","token","secret")):
            raise RuntimeError("Unexpected file: "+name)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--work",required=True,type=Path)
    args=parser.parse_args()
    out=args.out.resolve()
    temp=args.work.resolve()
    for p in (out,temp):p.mkdir(exist_ok=True,parents=True)
    final=out/(NAME+".zip")
    if final.exists():raise FileExistsError(final)
    with TemporaryDirectory(dir=temp,prefix="build_")as tmp:
        target=Path(tmp)/NAME
        bundle(target)
        verify(target)
        archive=Path(tmp)/(NAME+".zip")
        with zipfile.ZipFile(archive,"x",zipfile.ZIP_DEFLATED,compresslevel=6)as z:
            for p in sorted(target.rglob("*")):
                if p.is_file():z.write(p,p.relative_to(Path(tmp)).as_posix())
        with zipfile.ZipFile(archive)as z:
            assert z.testzip() is None
            restored=Path(tmp)/"复测 含空格"
            z.extractall(restored)
        verify(restored/NAME)
        with archive.open("rb")as src,final.open("xb")as dst:shutil.copyfileobj(src,dst)
        assert sha(final)==sha(archive)
        print(json.dumps(dict(bundle=final.name,bytes=final.stat().st_size,sha256=sha(final),verified=True)))
if __name__=="__main__":main()
