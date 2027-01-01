"""Process-local read cache for offline checks only. Live mode is intentionally unavailable."""
from pathlib import Path
import runpy
import sys
import time
t=Path(__file__).resolve().parent
sys.path[:0]=[str(t/'build'),str(t.parent/'human_restart'),str(t.parents[2])]


def main():
    if not __debug__:
        raise RuntimeError('offline checks require assertions')
    mode,*args=sys.argv[1:]
    allowed={('pytest',()), ('history',()), ('package49',()), ('package49',('--install',)),
             ('preflight49',('--write',)),('handoff49',())}
    if (mode,tuple(args)) not in allowed:
        raise ValueError('unsupported offline validation command')
    from offline49 import offline_only
    from runs.analysis.human_feedback2249 import registry49
    offline_only()
    if mode=='pytest':
        import pytest
        raise SystemExit(pytest.main(['-q','-p','no:cacheprovider',str(t.parent/'human_restart/test_restart.py')]))
    if mode=='history':
        from contextlib import redirect_stdout
        from runs.analysis.human_restart import human
        from runs.analysis.human_feedback2249.source_check49 import check
        with (t/'source_check49.log').open('w',encoding='utf-8') as f,redirect_stdout(f):
            check()
        for v in range(2248,2236,-1):
            start=time.perf_counter()
            sys.argv=[str(t.parent/'human_restart/human.py'),'--version',str(v),'--episodes','12']
            out=t/f'launch{v%100}.log'
            with out.open('w',encoding='utf-8') as f,redirect_stdout(f):
                human.main()
            first=out.read_text(encoding='utf-8').splitlines()[0]
            assert first==f'Validated profile {v} v{v}_paired'
            print(first,round(time.perf_counter()-start,2),flush=True)
        return
    path=t/(mode+'.py')
    sys.argv=[str(path),*args]
    runpy.run_path(str(path),run_name='__main__')


if __name__=='__main__':
    main()
