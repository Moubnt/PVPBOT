"""Read-only check of the game controls after a recorded human worker has exited."""
from pathlib import Path
import json
import hashlib
import re
import sys
import time


def main(token, rid):
    import win32api
    if not re.fullmatch('[0-9a-f]{32}',token) or not re.fullmatch(r'live_[a-zA-Z0-9_]+',rid):
        raise ValueError('invalid probe token')
    state=Path('runs')/rid/'partner/status.json'
    digest=hashlib.sha256(state.read_bytes()).hexdigest()
    keys=(0x57,0x41,0x53,0x44,0x20,1,2,0x25,0x27,0x45,0x51,0x46,0x10,0x52,0x31,0x32,0x33,0x34)
    since=None
    end=time.monotonic()+7
    while time.monotonic()<end:
        if win32api.GetAsyncKeyState(0x79)&0x8000:
            raise RuntimeError('F10')
        if any(win32api.GetAsyncKeyState(k)&0x8000 for k in keys):
            since=None
        elif since is None:
            since=time.monotonic()
        elif time.monotonic()-since>=.4:
            path=Path('runs')/'practice_idle'/(token+'.json')
            path.parent.mkdir(exist_ok=True,parents=True)
            proof=dict(token=token,run_id=rid,status_sha256=digest,os_keys=[],quiet_seconds=time.monotonic()-since)
            with path.open('x') as f:
                json.dump(proof,f)
            current=path.with_suffix('.tmp')
            current.write_text(json.dumps(proof))
            current.replace(path.with_name(rid+'.json'))
            return
        time.sleep(.025)
    raise RuntimeError('game keys in use')


if __name__=='__main__':
    main(sys.argv[1],sys.argv[2])
