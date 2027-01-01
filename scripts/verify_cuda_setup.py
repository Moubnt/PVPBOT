"""Small actual CUDA backward/Adam check; no game connection or real model."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]


def main():
    if torch.__version__ != "2.7.1+cu128" or torch.version.cuda != "12.8":
        raise RuntimeError(f"Unexpected torch build: {torch.__version__} CUDA={torch.version.cuda}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA build installed but GPU unavailable")
    device = torch.device("cuda:0")
    torch.cuda.init()
    torch.manual_seed(20260916)
    torch.cuda.manual_seed_all(20260916)
    torch.cuda.reset_peak_memory_stats(device)
    model = torch.nn.Sequential(torch.nn.Linear(128, 256), torch.nn.Tanh(), torch.nn.Linear(256, 16)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    inputs = torch.randn(64, 128, device=device)
    targets = torch.randn(64, 16, device=device)
    before = [parameter.detach().clone() for parameter in model.parameters()]
    losses, gradient_norms = [], []
    torch.cuda.synchronize()
    begin = time.perf_counter()
    for _ in range(5):
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(model(inputs), targets)
        loss.backward()
        assert all(parameter.grad is not None and parameter.grad.is_cuda
                   and torch.isfinite(parameter.grad).all() for parameter in model.parameters())
        gradient_norms.append(float(torch.sqrt(sum((p.grad ** 2).sum() for p in model.parameters())).item()))
        optimizer.step()
        losses.append(float(loss.item()))
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - begin
    changes = [float((parameter.detach() - old).abs().max().item()) for parameter, old in zip(model.parameters(), before)]
    assert all(parameter.is_cuda for parameter in model.parameters())
    assert all(value > 0 for value in changes)
    assert all(value > 0 for value in gradient_norms)
    assert all(state["exp_avg"].is_cuda and state["exp_avg_sq"].is_cuda for state in optimizer.state.values())
    assert losses[-1] < losses[0]
    assert torch.cuda.memory_allocated(device) > 0
    result = {"passed": True, "utc": datetime.now(timezone.utc).isoformat(), "python": sys.version,
              "torch_version": torch.__version__, "torch_cuda_build": torch.version.cuda,
              "cuda_available": True, "device": str(device), "device_name": torch.cuda.get_device_name(device),
              "device_capability": list(torch.cuda.get_device_capability(device)),
              "gpu_total_memory_bytes": torch.cuda.get_device_properties(device).total_memory,
              "allocated_memory_bytes": torch.cuda.memory_allocated(device),
              "peak_allocated_memory_bytes": torch.cuda.max_memory_allocated(device),
              "losses": losses, "gradient_norms": gradient_norms, "parameter_max_changes": changes,
              "optimizer_moments_on_cuda": True, "five_update_elapsed_s": elapsed,
              "real_game_model_or_training": False,
              "nvidia_smi": subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu", "--format=csv,noheader"],
                                             capture_output=True, text=True, check=True).stdout.strip()}
    path = ROOT / "runs/gpu_setup/cuda_verification.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
