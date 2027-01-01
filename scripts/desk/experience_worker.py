"""Bounded, offline GPU scoring of anonymized state, action class and measured net exchange."""
from pathlib import Path
import hashlib, json, argparse, time
import numpy as np


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


if __name__=='__main__':
    from experience_kernel import compute
    root=Path(__file__).resolve().parents[2]
    parser=argparse.ArgumentParser()
    parser.add_argument('job')
    p=parser.parse_args()
    if len(p.job)!=16 or not all(c in '0123456789abcdef' for c in p.job):
        raise ValueError('expected job digest')
    folder=root/'runs'/'outcome_gpu'/p.job
    kernel=folder/'rbf.ptx'
    path=folder/'inputs.npz'
    assert hashlib.sha256((sha(path)+sha(kernel)).encode()).hexdigest()[:16]==p.job
    with np.load(path,allow_pickle=False) as data:
        assert data['actions'].max()<=10 and len(data['widths'])<=3
        t=time.perf_counter()
        ret=compute(kernel,**dict(data))
        duration=time.perf_counter()-t
    result=folder/'outputs.npz'
    np.savez_compressed(result,**ret)
    (folder/'receipt.json').write_text(json.dumps(dict(job=p.job,input=sha(path),kernel=sha(kernel),
        output=sha(result),method='NVIDIA Driver API / leave-one-game-out RBF',
        seconds=duration,shape=list(ret['sum_w'].shape))),encoding='utf8')
