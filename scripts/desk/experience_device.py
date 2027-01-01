"""Report the paired worker's actual training device. Never controls the game."""
from pathlib import Path
import subprocess,json
if __name__=='__main__':
    root=Path(__file__).resolve().parents[2]
    target=root/'runs/experience_probe_1218.json'
    result={}
    try:
        result['smi']=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,memory.used,utilization.gpu,driver_version','--format=csv'],text=True,timeout=8).strip()
    except Exception as exc:result['smi_error']=str(exc)
    try:
        import torch
        result.update(torch=torch.__version__,cuda=torch.cuda.is_available(),build=torch.version.cuda)
        if result['cuda']:
            result.update(device=torch.cuda.get_device_name(),matmul=float((torch.ones((4,4),device='cuda')@torch.ones((4,4),device='cuda')).mean()))
    except Exception as exc:result['torch_error']=str(exc)
    target.write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result))
