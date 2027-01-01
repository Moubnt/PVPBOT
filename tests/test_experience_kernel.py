"""Small CPU reference plus an actual driver launch on the Windows training host."""
from pathlib import Path
import os

import numpy as np
import pytest

from scripts.desk.experience_kernel import compile_kernel, compute


@pytest.fixture(scope="module")
def ptx(tmp_path_factory):
    lib = Path(__file__).resolve().parents[1]/'.venv/Lib/site-packages/torch/lib'
    if (os.name != 'nt' or not (lib/'nvrtc64_120_0.dll').is_file()
            or not (Path(os.environ['SystemRoot'])/'System32/nvcuda.dll').is_file()):
        pytest.skip("Requires the training host's NVRTC and NVIDIA driver")
    return compile_kernel(tmp_path_factory.mktemp('ptx')/'test.ptx')


def reference(x, groups, actions, y, valid, widths):
    shape = (len(widths), len(x), int(actions.max())+1, 3)
    out = {k:np.zeros(shape, dtype=np.float64) for k in ('sum_w', 'sum_y', 'sum_w2')}
    y = np.where(valid, y, 0)
    x = x.astype(np.float64)
    for i, state in enumerate(x):
        dist2 = np.square(x-state).sum(1)
        for k in np.unique(actions):
            use = (groups != groups[i]) & (actions == k)
            w = np.exp(-.5*dist2[None,use]/np.square(widths.astype(np.float64)[:,None]))
            mass = w[:,:,None] * valid[use]
            out['sum_w'][:,i,k] = mass.sum(1)
            out['sum_y'][:,i,k] = (mass*y[use]).sum(1)
            out['sum_w2'][:,i,k] = np.square(mass).sum(1)
    return out


def test_same_fight_excluded_even_when_identical(ptx):
    x = np.zeros((4,3), np.float32)
    result = compute(ptx, x, [2,2,3,4], [0,0,2,2], np.full((4,3),2.), np.ones((4,3)), [1])
    np.testing.assert_array_equal(result['sum_w'][0,:,0,0], [0,0,2,2])
    np.testing.assert_array_equal(result['sum_w'][0,:,2,0], [2,2,1,1])
    np.testing.assert_array_equal(result['sum_y'], 2 * result['sum_w'])
    np.testing.assert_array_equal(result['sum_w2'], result['sum_w'])
    assert np.all(result['sum_w'][:,:,1] == 0)


@pytest.mark.parametrize('n,d,p', [(17, 8, 3), (269, 48, 5)])
def test_masked_signed_returns_match_numpy_across_tiles(ptx,n,d,p):
    rng = np.random.default_rng(1810)
    x = rng.normal(scale=.25, size=(n,d*2)).astype(np.float32)[:,::2]
    groups = rng.integers(-2, 5, n, dtype=np.int32)
    actions = rng.choice([0,2,5], n, p=[.8,.1,.1]).astype(np.int32)
    y = rng.standard_normal((n,3)).astype(np.float32)
    valid = rng.integers(0,2,(n,3)).astype(np.float32)
    y[valid == 0] = np.nan
    widths = np.array([.15,.75,1.5,4.,16.], np.float32)[:p]
    args = (x,groups,actions,y,valid,widths)
    expected, actual = reference(*args), compute(ptx,*args)
    assert actual.keys() == expected.keys()
    for name, value in actual.items():
        assert value.dtype == np.float32 and value.flags.c_contiguous
        np.testing.assert_allclose(value, expected[name], atol=6e-6, rtol=5e-6)


@pytest.mark.parametrize('field,bad', [
    ('actions', [-1,0]), ('groups', [1]), ('groups', [2**32,1]),
    ('x', [[np.inf],[0.]]), ('widths', [0.]), ('widths', [np.nan]),
    ('valid', np.full((2,3),.5)), ('y', np.full((2,3),np.nan)),
])
def test_invalid_inputs_rejected_before_accessing_device(field,bad):
    args = dict(x=np.zeros((2,4)),groups=[0,1],actions=[0,1],
                y=np.zeros((2,3)),valid=np.ones((2,3)),widths=[1.])
    args[field] = bad
    with pytest.raises(ValueError):
        compute(Path('unused.ptx'),**args)
