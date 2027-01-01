"""Offline installation and acceptance checks. No game controls or notifications."""
import sys,json,os,subprocess,time,hashlib
from pathlib import Path
T=Path(__file__).resolve().parent
R=T.parents[2]
def sh(name):return hashlib.sha256((T/name).read_bytes()).hexdigest()
def run(name,cmd):
    print('starting',name,flush=True)
    with (T/(name+'.log')).open('wb') as o,(T/(name+'.err')).open('wb') as e:
        return subprocess.Popen([sys.executable,'-B','-u','-X','utf8',*cmd],env={**os.environ,'MKL_NUM_THREADS':'2','OMP_NUM_THREADS':'2'},cwd=R,stdout=o,stderr=e,creationflags=subprocess.CREATE_NO_WINDOW)
def verify():
    assert __debug__ and not (T/'trial01/sealed').exists()
    until=time.monotonic()+1000
    while not (T/'trial01/drift.json').exists():
        assert time.monotonic()<until and not (T/'fit.err').stat().st_size and not (T/'check.err').stat().st_size
        time.sleep(1)
    time.sleep(.5)
    drift=json.loads((T/'trial01/drift.json').read_bytes())
    assert drift['fit']==sh('trial01/fit.json') and drift['script']==sh('check51.py')
    for side,v in drift['result'].items():
        print(side,v['n'],v['mean_TV'],v['max_TV'],flush=True)
        assert v['fixed_jump'] and v['unchanged_support'] and v['same_values']
        assert v['mean_TV']<.02
    metrics=run('metrics',[T/'report_metrics.py'])
    assert run('seal',[T/'seal51.py']).wait()==0
    assert run('install',[T/'package51.py','--install']).wait()==0
    assert json.loads((T/'install.log').read_bytes())['installed']
    steps=[run('preflight',[T/'preflight51.py','--write']),
           run('restart_tests',['-m','pytest','-q','--tb=short','-p','no:cacheprovider',T/'registry_tests']),
           run('launch51',[T/'trial51.py','--version','2251','--tag','next_v2251_01','--episodes','6'])]
    for name,proc in zip(['metrics','preflight','restart_tests','launch51'],[metrics,*steps]):
        print('completed',name,proc.wait(),flush=True)
    assert all(p.returncode==0 for p in [metrics,*steps])
    print('trial verified',flush=True)
if __name__=='__main__':verify()
