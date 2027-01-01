"""Change only the inference calibration, preserving original experimental proof and all model weights."""
from pathlib import Path
import json,hashlib,shutil
T=Path(__file__).resolve().parent
F=T/'trial01'
def load(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,q):p.write_text(json.dumps(q,allow_nan=False,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
def select():
    assert __debug__ and not (F/'sealed').exists() and not (T.parent/'human_restart/v2252').exists()
    fit=load(F/'fit.json')
    mix=load(T/'mix_choice.json')
    assert sha(T/'fit52.py')==fit['fit'] and sha(T/'mix_choice52.py')==mix['code']
    assert mix['state']==fit['state']==sha(F/'state.pt') and mix['cross']==fit['cross_sha']==sha(T/'cross.json')
    assert sha(F/'calibration48.json')==fit['calibration48_sha']==mix['prior']
    eligible=[float(k) for k,v in mix['options']['history_only'].items()if v['eligible'] and mix['options']['full_fit'][k]['eligible']]
    assert eligible==[mix['selected']]==[.98]
    backup=T/'experiment90'
    backup.mkdir(exist_ok=False)
    for name in ('host_pairs.npz','human_pairs.npz','drift.json','fit.json','ablation.json','calibration48.json'):
        shutil.copyfile(F/name,backup/name)
        assert sha(F/name)==sha(backup/name)
    for path in ('audit.json','refresh.json','stages.log','check.log'):
        shutil.copyfile(T/path,backup/path)
    for name in ('drift.json','host_pairs.npz','human_pairs.npz','ablation.json'):
        assert sha(F/name)==sha(backup/name)
        (F/name).unlink()
    cal=dict(fit['calibration48'],running_heavy_attack_mix=mix['selected'])
    save(F/'calibration48.json',cal)
    fit.update(calibration48=cal,calibration48_sha=sha(F/'calibration48.json'),prior_test=sha(T/'mix_choice.json'),
        initial_fit=sha(backup/'fit.json'),prior_selection=sha(Path(__file__)))
    save(F/'fit.json',fit)
    print('actor unchanged',sha(F/'state.pt'),'mix',mix['selected'])
if __name__=='__main__':select()
