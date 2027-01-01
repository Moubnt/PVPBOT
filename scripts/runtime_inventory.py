"""Record bounded local runtime/game evidence; no inputs or account secrets."""
from pathlib import Path
import ctypes
import hashlib
import json
import os
import platform
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def main():
    flags=getattr(subprocess,'CREATE_NO_WINDOW',0)
    command="Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'eldenring.exe' } | Select-Object ProcessId,ExecutablePath | ConvertTo-Json -Compress"
    r=subprocess.run(['powershell','-NoProfile','-Command',command],capture_output=True,text=True,creationflags=flags,check=True)
    game=json.loads(r.stdout)
    exe=Path(game['ExecutablePath'])
    evidence={name:hashlib.sha256((exe.parent/name).read_bytes()).hexdigest() for name in ['eldenring.exe','regulation.bin'] if (exe.parent/name).exists()}
    vcommand="(Get-Item -LiteralPath '"+str(exe).replace("'","''")+"').VersionInfo | Select-Object FileVersion,ProductVersion | ConvertTo-Json -Compress"
    versions=subprocess.run(['powershell','-NoProfile','-Command',vcommand],capture_output=True,text=True,creationflags=flags,check=True)
    result=dict(hostname=platform.node(),admin=bool(ctypes.windll.shell32.IsUserAnAdmin()),game=game,
                hashes=evidence,version_resource=json.loads(versions.stdout),
                gameplay_regulation_version='unknown_pending_runtime_validation',python=sys.version)
    out=ROOT/'runs/takeover';out.mkdir(parents=True,exist_ok=True)
    (out/'runtime_inventory.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=True))


if __name__=='__main__': main()
