"""Identical-file digest memoization for offline validation within a single process."""
from pathlib import Path
import sys,runpy
t=Path(__file__).resolve().parent
sys.path[:0]=[str(t/'build'),str(t.parent/'human_restart'),str(t.parents[2])]
from offline48 import offline_only
from runs.analysis.human_feedback2248 import registry48
offline_only()
assert __debug__
mode,*args=sys.argv[1:]
if mode=='pytest':
    import pytest
    assert not args
    sys.exit(pytest.main(['-q',str(t.parent/'human_restart/test_restart.py')]))
assert (mode,tuple(args)) in {('package48',()),('package48',('--install',)),('preflight48',('--write',)),('handoff48',())}
path=t/(mode+'.py')
sys.argv=[str(path),*args]
runpy.run_path(str(path),run_name='__main__')
