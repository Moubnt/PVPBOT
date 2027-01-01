# All offline consumers run in isolated processes and initially verify every
# named file. Reuse hashes only while the exact file identity is unchanged.
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import sys
@lru_cache(maxsize=65536)
def digest(p,t):
    return sha256(p.read_bytes()).hexdigest()
def token(p):
    st=p.stat()
    return (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)
def checked(path):
    p=Path(path)
    if not p.is_absolute(): p=p.absolute()
    stamp=token(p)
    value=digest(p,stamp)
    if stamp!=token(p):raise RuntimeError(f'input changed {p}')
    return value
def offline_only():
    for name,lib in tuple(sys.modules.items()):
        if name.startswith('runs.analysis.human_feedback') and '.registry' in name and hasattr(lib,'sha'):
            lib.sha=checked
