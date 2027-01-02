"""Frozen, synthetic observations. No game or input backend."""
import threading, time, statistics
benchmark=threading.local()
MASKS = ([0,9,12],[0,9,12,14],[0,1,5,9,10,12,13,14,15],[0,2,4,9,11,12,13])


def parity(policy,jump):
    import torch
    import numpy as np
    results=[]
    timings=[]
    with torch.no_grad(),torch.random.fork_rng(devices=[]):
        for i,indices in enumerate(MASKS):
            for n in range(4):
                torch.manual_seed(1427+i*10+n)
                x=torch.zeros((1,8822),dtype=torch.float32)
                mask=np.zeros((1,28),dtype=bool)
                mask[0,indices]=True
                start=time.perf_counter()
                a,v,lp=jump.infer(policy,x,mask,False)
                timings.append((time.perf_counter()-start)*1000)
                results.append([a[0].tolist(),float(v.item()),float(lp.item())])
    benchmark.median_ms=statistics.median(timings[4:])
    return results


# Probe profiles are tied to exact model manifests. Torch 2.7.1+cpu
# returned identical seeded actions and values, but the one-row log probabilities
# at the two validated CPU dispatch paths differed by up to 5.25e-5. Require
# a match to one *complete* profile, plus a separate four-row distribution
# check. No per-element profile selection or live inference changes.
_V2254_INDEX = '83d3f727d89123777a039dbae72e0992d5773726adc1e07f4df80111ff9557ec'
_SINGLE_ALTERNATE = (
    0.0, 0.0, 0.0, 0.0,
    -0.17977432906627655, -0.17977432906627655, -0.17977432906627655, -0.17977432906627655,
    -2.9240429401397705, -0.8584083914756775, -0.9041587710380554, -0.8584083914756775,
    -1.0871381759643555, -2.6890366077423096, -0.8653528690338135, -0.8653528690338135,
)
_BATCH_REFERENCE = (
    0.0, 0.0, 0.0, 0.0,
    -0.17977602779865265, -0.17977602779865265, -0.17977602779865265, -0.17977602779865265,
    -2.924036979675293, -0.8584131598472595, -0.9041492342948914, -0.8584131598472595,
    -1.0871421098709106, -2.6890206336975098, -0.8653551340103149, -0.8653551340103149,
)


_V2255_INDEX = '45095c9e8615012ebc62b2f51fd63072a4c8a522edb0b9d9ec23b86fd02dba33'
_ALT_2255 = (
    0.0, 0.0, 0.0, 0.0,
    -0.17800506949424744, -0.17800506949424744, -0.17800506949424744, -0.17800506949424744,
    -2.9404280185699463, -0.8541298508644104, -0.9036532044410706, -0.8541298508644104,
    -1.093874216079712, -2.680616855621338, -0.859800398349762, -0.859800398349762,
)
_BATCH_2255 = (
    0.0, 0.0, 0.0, 0.0,
    -0.17800676822662354, -0.17800676822662354, -0.17800676822662354, -0.17800676822662354,
    -2.9404215812683105, -0.8541348576545715, -0.9036436676979065, -0.8541348576545715,
    -1.0938782691955566, -2.680601119995117, -0.859802782535553, -0.859802782535553,
)

_PROFILES = {
    _V2254_INDEX: (_SINGLE_ALTERNATE, _BATCH_REFERENCE),
    _V2255_INDEX: (_ALT_2255, _BATCH_2255),
}


def verify(policy, jump, reference, index_sha256):
    import numpy as np
    import torch
    samples = parity(policy, jump)
    if len(reference) != len(samples) or len(samples) != 16:
        raise ValueError('推理自检样本数不一致')
    for (action, value, _), (expected, target, _) in zip(samples, reference, strict=True):
        if action != expected or not np.isclose(value, target, rtol=1e-5, atol=1e-5):
            raise ValueError('数值推理与原始模型的动作或价值不符')
    lp = np.array([row[2] for row in samples])
    matches_export = np.allclose(lp, [row[2] for row in reference], rtol=1e-5, atol=1e-5)
    if index_sha256 not in _PROFILES:
        if not matches_export:
            raise ValueError('数值推理与原始模型的动作概率不符')
        return
    alternative, expected_batch = _PROFILES[index_sha256]
    if not matches_export and not np.allclose(lp, alternative, rtol=1e-5, atol=1e-5):
        raise ValueError('单帧动作概率与已验证的 CPU 数值结果不符')
    # An independent, non-sampling pass using the exact recorded actions.
    batch = []
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        for i, indices in enumerate(MASKS):
            x = torch.zeros((4, 8822), dtype=torch.float32)
            mask = np.zeros((4, 28), dtype=bool)
            mask[:, indices] = True
            actions = torch.tensor([row[0] for row in reference[4*i:4*i+4]], dtype=torch.long)
            distribution = policy.get_distribution(x, action_masks=mask)
            batch.extend(distribution.log_prob(actions).tolist())
    if not np.allclose(batch, expected_batch, rtol=0., atol=1e-6):
        raise ValueError('批量复算与原始模型的动作概率不符')
