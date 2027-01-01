"""Record test evidence binding the offline validation to the exact installed candidate."""
from pathlib import Path
import json
import re
import sys
T = Path(__file__).resolve().parent
R = T.parents[2]
sys.path.insert(0, str(R))
from runs.analysis.human_feedback2255 import registry55 as r
from runs.analysis.human_feedback2249.build.offline49 import offline_only

def check():
    assert __debug__
    offline_only()
    tests = {}
    for name in ('unit', 'staged', 'legacy55', 'entry_tests55'):
        log = (T/(name+'.log')).read_text(encoding='utf8')
        match = re.search(r'(?m)^(\d+) passed in ', log)
        assert match is not None and 'failed' not in log, name
        tests[name]=int(match[1])
    assert tests['unit']==779 and tests['legacy55']==119
    assert (T/'verify.log').read_text().splitlines()[-1].startswith('OK ')
    assert 'Validated profile 2255 v2255_paired' in (T/'trial55.log').read_text()
    p = r.read(T/'preflight.json')
    assert p['version']==2255 and p['loaded'] and p['actor_equals_fit'] and not p['training_enabled']
    assert p['trials_started']==0 and p['eligibility_checks']==2*sum(p['unique_rows'].values())
    assert p['manifest_sha']==r.EXPECTED and p['package']['components_sha']==r.COMPONENT_SHA
    assert p['package']==r.read(T/'package55.log')
    inputs=['train_live','binding','launcher','registry','script']
    sources=[R/'scripts/train_live.py',r.H/'binding.py',r.H/'human.py',T/'registry55.py',T/'preflight55.py']
    for path,k in zip(sources,inputs,strict=True):assert r.sha(path)==p[k],k
    # Compare all registered candidates without loading a game or modifying any status.
    profiles={}
    for reg in (r.prev.prev,r.prev,r):
        assert reg.verify_package(reg.FOLDER,reg.EXPECTED,reg.COMPONENT_SHA)
        profiles[reg.FOLDER.name]=dict(manifest=reg.EXPECTED,components=reg.COMPONENT_SHA)
    files=['cv.log','choose.log','staged.log','legacy55.log','entry_tests55.log','unit.log','trial55.log',
           'package55.log','refresh55.log','verify.log','preflight.json','comparison.json','resampling.json',
           'cross.json','trial01/fit.json','trial01/drift.json','refresh.json','registry55.py',
           'preflight55.py','trial55.py','verify_all55.py','post55.py','evidence55.py','integrity55.py']
    receipt=dict(schema=1,tests=tests,profiles=profiles,eligibility_checks=p['eligibility_checks'],
                 unique_rows=p['unique_rows'],trials_started=p['trials_started'],
                 evidence={name:r.sha(T/name) for name in files})
    path=T/'integrity.json'
    if path.exists():
        assert r.read(path)==receipt
    else:
        with path.open('x',encoding='utf8',newline='\n')as f:
            json.dump(receipt,f,ensure_ascii=False,allow_nan=False,indent=2)
            f.write('\n')
    print(tests,receipt['eligibility_checks'],r.sha(path),flush=True)

if __name__=='__main__':check()
