"""Leave-one-fight-out Gaussian kernel statistics, without a CUDA Python dependency.

Compile once on the host. Only NumPy, ctypes and an NVIDIA driver are needed on
the second PC. No device import, context, or compilation is performed on import.
"""
import ctypes as ct
from contextlib import ExitStack
import os
from pathlib import Path

import numpy as np


# Each block handles one query and one non-empty action class. Training columns
# are grouped by action, so reads across the warp are contiguous. Reduce inside
# each warp, then merge four partial sums without atomics or a dense n*n matrix.
_SOURCE = r"""
extern "C" __global__ void fight_rbf(
    const float *x, const int *groups, const int *offsets, const int *inverse,
    const float *labels, const float *widths, float *out,
    int n, int d, int p, int start) {
    int t = threadIdx.x;
    int q = inverse[start + blockIdx.x];
    int a = blockIdx.y;
    int g = groups[q];
    float acc[27] = {};
    for (int j = offsets[a] + t; j < offsets[a + 1]; j += 128) {
        if (groups[j] == g) continue;
        float dist = 0.f;
        for (int col = 0; col < d; ++col) {
            float delta = x[col*n + q] - x[col*n + j];
            dist = fmaf(delta, delta, dist);
        }
        #pragma unroll
        for (int b = 0; b < 3; ++b) {
            if (b >= p) continue;
            float w = dist == 0.f ? 1.f : expf((-0.5f*dist) / (widths[b]*widths[b]));
            #pragma unroll
            for (int h = 0; h < 3; ++h) {
                int k = 9*b + 3*h;
                float wt = w * labels[(h+3)*n + j];
                acc[k] += wt;
                acc[k+1] = fmaf(wt, labels[h*n + j], acc[k+1]);
                acc[k+2] = fmaf(wt, wt, acc[k+2]);
            }
        }
    }
    __shared__ float partial[27][4];
    #pragma unroll
    for (int c = 0; c < 27; ++c) {
        float z = acc[c];
        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1)
            z += __shfl_down_sync(0xffffffffu, z, delta);
        if ((t & 31) == 0) partial[c][t >> 5] = z;
    }
    __syncthreads();
    if (t < 9*p) {
        out[(blockIdx.x*gridDim.y + a)*9*p + t] =
            (partial[t][0]+partial[t][1]) + (partial[t][2]+partial[t][3]);
    }
}
"""

_P, _C, _U, _I, _Z, _D = ct.c_void_p, ct.c_char_p, ct.c_uint, ct.c_int, ct.c_size_t, ct.c_uint64
_NAMES = ('sum_w', 'sum_y', 'sum_w2')


def _bind(dll, name, args, restype=_I):
    fn = getattr(dll, name)
    fn.argtypes = args
    fn.restype = restype
    return fn


def compile_kernel(dest: Path) -> Path:
    """Write text PTX suitable for both Ada and Blackwell. Does not open a GPU."""
    lib = Path(__file__).resolve().parents[2]/'.venv/Lib/site-packages/torch/lib'
    dest = Path(dest)
    with os.add_dll_directory(str(lib)):
        # NVRTC itself resolves builtins by bare filename with LoadLibrary.
        # Preload the bundled DLL, without changing PATH or process DLL policy.
        builtins = ct.WinDLL(str(lib/'nvrtc-builtins64_128.dll'))
        dll = ct.WinDLL(str(lib/'nvrtc64_120_0.dll'))
        describe = _bind(dll, 'nvrtcGetErrorString', [_I], _C)
        def check(rc):
            if rc:
                raise RuntimeError(f'NVRTC {rc} {describe(rc).decode()}')
        def output(name):
            size = _Z()
            check(_bind(dll, name+'Size', [_P, ct.POINTER(_Z)])(prog, ct.byref(size)))
            buf = ct.create_string_buffer(size.value)
            check(_bind(dll, name, [_P, _P])(prog, buf))
            return buf.value
        prog = _P()
        create = _bind(dll, 'nvrtcCreateProgram', [ct.POINTER(_P), _C, _C, _I, _P, _P])
        check(create(ct.byref(prog), _SOURCE.encode(), b'fight_rbf.cu', 0, None, None))
        try:
            options = (_C*2)(b'--gpu-architecture=compute_80', b'--std=c++14')
            rc = _bind(dll, 'nvrtcCompileProgram', [_P, _I, ct.POINTER(_C)])(prog, len(options), options)
            if rc:
                log = output('nvrtcGetProgramLog').decode(errors='replace')
                raise RuntimeError(f'NVRTC {rc} {describe(rc).decode()}\n{log}')
            ptx = output('nvrtcGetPTX')
        finally:
            check(_bind(dll, 'nvrtcDestroyProgram', [ct.POINTER(_P)])(ct.byref(prog)))
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(ptx)
    return dest


def _driver():
    dll = ct.WinDLL(str(Path(os.environ['SystemRoot'])/'System32/nvcuda.dll'))
    explain = _bind(dll, 'cuGetErrorString', [_I, ct.POINTER(_C)])
    def check(rc, fn, args):
        if rc:
            message = _C()
            explain(rc, ct.byref(message))
            raise RuntimeError(f'{fn.__name__} CUDA {rc} {(message.value or b"").decode(errors="replace")}')
        return rc
    for name, types in {
        'cuInit': [_U],
        'cuDeviceGet': [ct.POINTER(_I), _I],
        'cuCtxCreate_v2': [ct.POINTER(_P), _U, _I],
        'cuCtxDestroy_v2': [_P],
        'cuModuleLoadData': [ct.POINTER(_P), _P],
        'cuModuleGetFunction': [ct.POINTER(_P), _P, _C],
        'cuModuleUnload': [_P],
        'cuMemAlloc_v2': [ct.POINTER(_D), _Z],
        'cuMemFree_v2': [_D],
        'cuMemcpyHtoD_v2': [_D, _P, _Z],
        'cuMemcpyDtoH_v2': [_P, _D, _Z],
        'cuLaunchKernel': [_P, _U, _U, _U, _U, _U, _U, _U, _P, _P, _P],
    }.items():
        _bind(dll, name, types).errcheck = check
    return dll


def _ids(a, n):
    a = np.asarray(a)
    if (a.shape != (n,) or a.dtype.kind not in 'iu' or int(a.min()) < -(2**31)
            or int(a.max()) >= 2**31):
        raise ValueError('expected n int32 identifiers')
    return np.ascontiguousarray(a, dtype=np.int32)


def _inputs(x, groups, actions, y, valid, widths):
    x, y, valid, widths = [np.ascontiguousarray(a, dtype=np.float32) for a in (x, y, valid, widths)]
    if x.ndim != 2 or not (1 <= x.shape[0] <= 10000 and 1 <= x.shape[1] <= 48):
        raise ValueError('expected n by d states, n=1..10000 and d=1..48')
    n = len(x)
    groups, actions = _ids(groups, n), _ids(actions, n)
    if actions.min() < 0 or y.shape != (n, 3) or valid.shape != y.shape:
        raise ValueError('expected nonnegative action classes and three horizons')
    if widths.ndim != 1 or not len(widths) or not np.all(widths > 0) or not np.isfinite(widths).all():
        raise ValueError('expected positive finite bandwidths')
    if not np.isfinite(x).all() or not ((valid == 0) | (valid == 1)).all():
        raise ValueError('nonfinite states or nonbinary validity mask')
    y = np.where(valid != 0, y, np.float32(0))
    if not np.isfinite(y).all():
        raise ValueError('nonfinite unmasked target')
    return x, groups, actions, y, valid, widths


def compute(ptx: Path, x, groups, actions, y, valid, widths):
    """Return float32 arrays [bandwidth, query, action class, horizon].

    Omit every candidate from the same fight. A missing action class, invalid
    future horizon, or absence of independent fights contributes zero mass.
    Load only the PTX generated by compile_kernel for this training run.
    """
    x, groups, actions, y, valid, widths = _inputs(x, groups, actions, y, valid, widths)
    n, d = x.shape
    classes, counts = np.unique(actions, return_counts=True)
    k = int(classes[-1])+1
    offsets = np.r_[0, counts.cumsum()].astype(np.int32)
    order = np.argsort(actions, kind='stable')
    inverse = np.argsort(order).astype(np.int32)
    labels = np.concatenate([y[order], valid[order]], axis=1).T.copy()
    result = np.zeros((n, k, len(widths), 3, 3), np.float32)
    # Keep launches small enough for a desktop GPU and limit temporary memory.
    rows = min(n, 128, max(1, 4096//len(classes)))
    tile = np.empty((rows, len(classes), 3, 3, 3), np.float32)
    code = ct.create_string_buffer(Path(ptx).read_bytes())
    drv = _driver()
    device, ctx, module, kernel = _I(), _P(), _P(), _P()
    drv.cuInit(0)
    drv.cuDeviceGet(ct.byref(device), 0)
    with ExitStack() as scope:
        drv.cuCtxCreate_v2(ct.byref(ctx), 4, device)  # blocking host sync, private context
        scope.callback(drv.cuCtxDestroy_v2, ctx)
        drv.cuModuleLoadData(ct.byref(module), code)
        scope.callback(drv.cuModuleUnload, module)
        drv.cuModuleGetFunction(ct.byref(kernel), module, b'fight_rbf')

        def alloc(array, upload=True):
            ptr = _D()
            drv.cuMemAlloc_v2(ct.byref(ptr), array.nbytes)
            scope.callback(drv.cuMemFree_v2, ptr)
            if upload:
                drv.cuMemcpyHtoD_v2(ptr, array.ctypes.data, array.nbytes)
            return ptr

        arrays = [alloc(a) for a in (x[order].T.copy(), groups[order], offsets, inverse, labels)]
        bandwidths = alloc(widths)
        dest = alloc(tile, upload=False)
        for first in range(0, len(widths), 3):
            p = min(3, len(widths)-first)
            for base in range(0, n, rows):
                count = min(rows, n-base)
                params = [*arrays, _D(bandwidths.value+first*4), dest, _I(n), _I(d), _I(p), _I(base)]
                args = (_P*len(params))(*(ct.addressof(a) for a in params))
                drv.cuLaunchKernel(kernel, count, len(classes), 1, 128, 1, 1, 0, None, args, None)
                # Synchronous readback also reports any asynchronous launch error.
                part = tile.reshape(-1)[:count*len(classes)*p*9].reshape(count,len(classes),p,3,3)
                drv.cuMemcpyDtoH_v2(part.ctypes.data, dest, part.nbytes)
                result[base:base+count, classes, first:first+p] = part
    return {name:np.ascontiguousarray(result[...,i].transpose(2,0,1,3))
            for i,name in enumerate(_NAMES)}
