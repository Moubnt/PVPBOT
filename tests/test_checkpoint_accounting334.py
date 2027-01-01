import hashlib
import json
import pytest
from pvpbot2.checkpoint_accounting import completed_training_checkpoint


def saved(tmp_path):
    p=tmp_path/'candidates/0002_interrupted_0001';p.mkdir(parents=True)
    files={}
    for name in ['model.zip','extra_state.pkl','rng.pkl']:
        (p/name).write_bytes(name.encode());files[name]=hashlib.sha256(name.encode()).hexdigest()
    (p/'manifest.json').write_text(json.dumps(dict(manifest=dict(policy_version=1176),
        resume_boundary='new_episode_required',files=files)))
    return p


def test_refresh_interruption_keeps_complete_saved_update(tmp_path):
    p=saved(tmp_path)
    assert completed_training_checkpoint(tmp_path,p,1176)==p


def test_old_or_corrupt_checkpoint_never_accounts_new_update(tmp_path):
    p=saved(tmp_path)
    with pytest.raises(ValueError):completed_training_checkpoint(tmp_path,p,1177)
    (p/'rng.pkl').write_bytes(b'corrupt')
    with pytest.raises(ValueError):completed_training_checkpoint(tmp_path,p,1176)
