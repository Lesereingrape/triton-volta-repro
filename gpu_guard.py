"""Shared-machine guard. Import and call before importing torch.

Claiming a card means: refuse to start if anyone else is already using it, otherwise
pin this process to that card and nothing else.
"""
import os
import subprocess
import sys


def claim_gpu(index, max_used_mib=1024, max_util=10):
    """Refuse to start if someone else is on this card, otherwise pin this process to it."""
    out = subprocess.check_output(
        ["nvidia-smi", f"--id={index}", "--query-gpu=memory.used,utilization.gpu,name",
         "--format=csv,noheader,nounits"], text=True).strip()
    used, util, name = [x.strip() for x in out.split(",")]
    if int(used) > max_used_mib or int(util) > max_util:
        sys.exit(f"GPU {index} is busy ({used} MiB, {util}% util); not starting.")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(index)
    return name


def driver_version():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).strip()
    return out.splitlines()[0] if out else "unknown"
