"""Fail closed on the exact V2228B peer, even though its archive is V2227."""
import hashlib
import json
from pathlib import Path

BACKBONE = '0ad6b5095cc9365a2b343b063fe82d600a222d3e92581d199e825fb83c32e354'
SIGNATURE = '7c536bb486a0f96d30f1dc10482f753ab7c6f53769e2ac195014e73f128140e7'
ADAPTER = 'runs/verified/release2228/v2228/adapter/manifest.json'
ADAPTER_SHA = 'bce18067caf1c1459c26a1b5c9b9ec3d798b69430ae00a1c2cf70082f8ad78e2'
MANIFEST = f'runs/analysis/repair2229/peer/v2228b_{SIGNATURE[:12]}/manifest.json'
# Canonical JSON of the trusted V2227 peer descriptor before adding our binding.
BASE_SHA = 'ee768adb5f296a60d557be2671e3a09242bbcbe9604e7693d4b52f877346a706'


def binding():
    return dict(variant='V2228B', signature=SIGNATURE, weights_version=2227,
                adapter_path=ADAPTER, adapter_sha256=ADAPTER_SHA)


def evidence(root, path, manifest):
    """Called by the local asset inventory and independently by the receiving CPU worker."""
    from .reactive_assets import _inspect
    expected = Path(root) / MANIFEST
    if 'frozen_profile' not in manifest and Path(path) != expected:
        return []
    if Path(path) != expected or manifest.get('frozen_profile') != binding():
        raise ValueError('missing or untrusted frozen profile binding')
    base = {k:v for k,v in manifest.items() if k != 'frozen_profile'}
    raw = json.dumps(base, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()
    if hashlib.sha256(raw).hexdigest() != BASE_SHA:
        raise ValueError('V2228B base descriptor differs from the frozen V2227 actor')
    return [_inspect(root, ADAPTER, ADAPTER_SHA)]


def verify_code(root):
    from . import profile2228, profile2228b
    if (profile2228.WEIGHTS.resolve(strict=True) != (Path(root)/ADAPTER).resolve(strict=True)
            or profile2228b.signature() != SIGNATURE):
        raise ValueError('V2228B implementation or adapter signature mismatch')
    return profile2228b


def bind(root, model, backend):
    from .release2227 import ReleasePolicy
    profile = verify_code(root)
    if not (model.boundary_policy_version == 2227 and
            model.policy_class is type(model.policy) is ReleasePolicy):
        raise ValueError('V2228B requires the original V2227 policy class and version')
    profile.equip(model.policy)
    profile.attach(backend)
    if (model.policy.release_read.read.__func__ is not profile._read
            or type(backend.full_tactic_manager.guard_reset_option) is not profile.Guard
            or profile.signature() != SIGNATURE):
        raise ValueError('V2228B peer profile installation failed')
    return binding()
