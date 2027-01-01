"""V2231b is a separate, digest-bound variant of exactly one frozen checkpoint."""
from pathlib import Path
import hashlib,json,math
from .registry31 import EXPECTED
from .jump_policy import Adapter

T=Path(__file__).resolve().parent
B=T.parent/'human_restart/v2231b'
EXPECTED_B='159b82e970cee281b4dfb265fc51daa7c02c27f3a5184baa804ed05f3663662e'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def checked():
    f=B/'manifest.json'
    if sha(f)!=EXPECTED_B:raise ValueError('unexpected B branch manifest')
    d=json.loads(f.read_bytes())
    if d['parent']!=EXPECTED or d['version']!='V2231b' or d['base_version']!=2231 or d['initial_probability']!=0:
        raise ValueError('wrong jump variant or parent')
    for x in ('contexts.py','jump_policy.py','fit_jump.py'):
        if d['files'][x]!=sha(T/x):raise ValueError('jump code changed')
    if d['weights']!=sha(B/'weights.json'):raise ValueError('jump branch weights changed')
    p=json.loads((B/'weights.json').read_bytes())
    if p['parent']!=EXPECTED or p['branch']!='V2231b' or p['format']!='two_stage_nonnegative_kernel_v1':raise ValueError('unknown jump weights')
    for k in ('jump','heavy'):
        h=p[k]
        if not (h['stage']==k and h['zero_init'] and h['positive']==len(h['centres'])==len(h['coef'])
            and all(math.isfinite(w)and w>=0 for w in h['coef']) and any(w>0 for w in h['coef'])):
            raise ValueError('invalid jump coefficients')
    return d,p
def identity(base):
    if base['weights_version']!=2231 or base['peer']!='human' or base['learning'] or base['checkpoint_sha256']!=EXPECTED:
        raise ValueError('different base model')
    manifest,_=checked()
    signature=hashlib.sha256((EXPECTED_B+sha(Path(__file__))+base['signature']).encode('ascii')).hexdigest()
    return dict(base,variant='v2231b_stationary_jump',jump_only=False,branch='V2231b',
                signature=signature,adapter_manifest=EXPECTED_B,jump_weights_sha256=manifest['weights'])
def attach(backend,spec):
    from runs.analysis.human_restart.binding import identity as original
    if spec!=identity(original(2231,True)) or getattr(backend,'jump_only_attached',False) or getattr(backend,'jump_policy_v2231b',None):
        raise ValueError('invalid jump branch attachment')
    _,payload=checked()
    backend.jump_policy_v2231b=Adapter(backend,payload)
