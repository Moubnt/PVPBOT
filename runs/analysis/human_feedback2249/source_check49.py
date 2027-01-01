"""Offline identity and option checks across all twelve source models."""
from pathlib import Path
import sys,json
T=Path(__file__).resolve().parent
R=T.parents[2]
sys.path.insert(0,str(R))
from runs.analysis.human_restart import binding as b
from runs.analysis.human_feedback2249 import registry49 as reg

def check():
    assert __debug__
    for v in range(2248,2236,-1):
        spec=b.identity(v,True)
        ref=json.loads((T.parent/f'human_feedback{v}'/'preflight.json').read_bytes())
        expected=reg.PARENT if v==2248 else getattr(reg,f'DATA_{v}')
        assert spec==ref['profile'] and spec['checkpoint_sha256']==expected
        assert spec['branch']==f'V{v}' and not spec['learning']
        assert b.policy_type(v).__name__=='NeutralLightPolicy'
        for key in ('guard','jump','turn'):
            assert spec['jump_weights_sha256' if key=='jump' else key+'_sha256']==b.sha(reg.H/f'v{v}/{key}.json')
        print(v,expected,spec['branch'],b.policy_type(v),'bound',flush=True)
if __name__=='__main__': check()
