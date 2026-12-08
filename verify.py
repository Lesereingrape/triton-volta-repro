"""Do the variants that compile on this GPU actually compute the right answer?

`probe.py` answers "does it lower". This answers the follow-up that matters before anyone calls a
newly-compiling path usable: the kernel is run and its output is compared against a torch fp32
reference for the same math.

    python verify.py                 # four variants, one process
    python verify.py --triton 3.9.0  # label the record with the version under test

One process for all four, deliberately: `probe.py` isolates each variant because an LLVM abort
takes the interpreter with it, and here that difference is the observation. On Triton 3.2.0 this
script dies after printing nothing, at `f16_dot_reduce`; on 3.4.0 and later it prints four rows.

The kernel is extracted verbatim from `probe.py` rather than copied, so the two scripts can never
drift apart and measure different code.
"""
import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROBE = HERE / "probe.py"
NAMES = ["f16_dot_store", "f16_dot_reduce", "f16_dot_chain", "f32_dot_softmax"]

p = argparse.ArgumentParser()
p.add_argument("--triton", default="?", help="version label recorded alongside the result")
p.add_argument("--out", type=Path)
args = p.parse_args()

if args.triton == "?":
    # Trust what the interpreter loads, not what the caller thinks is installed.
    args.triton = subprocess.run([sys.executable, "-c", "import triton;print(triton.__version__)"],
                                 capture_output=True, text=True).stdout.strip() or "unknown"

src = PROBE.read_text(encoding="utf-8")
kernel_src = src[src.index("@triton.jit"):src.index("BM, BN, D =")]
# @triton.jit reads its own source with inspect, so the kernel has to live in a file.
mod_path = HERE / "_kernel_from_probe.py"
mod_path.write_text("import triton\nimport triton.language as tl\n\n" + kernel_src, encoding="utf-8")
if kernel_src not in PROBE.read_text(encoding="utf-8"):
    raise SystemExit("extraction drifted from probe.py")

spec = importlib.util.spec_from_file_location("kern", mod_path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

import torch  # noqa: E402

torch.manual_seed(0)
BM, BN, D = 64, 64, 128
q = torch.randn(BM, D, device="cuda").half()
k = torch.randn(BN, D, device="cuda").half()
v = torch.randn(BN, D, device="cuda").half()
scores = q.float() @ k.float().T

rows = []
for mode in range(4):
    out = torch.zeros(BM * D, device="cuda", dtype=torch.float32)
    try:
        module.probe[(1,)](q, k, v, out, D=D, BM=BM, BN=BN, MODE=mode, num_warps=4)
        torch.cuda.synchronize()
        if mode == 0:
            ref = scores
        elif mode == 1:
            ref = scores.max(1, keepdim=True).values
        elif mode == 2:
            ref = scores.half().float() @ v.float()
        else:
            mx = scores.max(1, keepdim=True).values
            pr = torch.exp2(scores - mx)
            ref = (pr @ v.float()) / pr.sum(1, keepdim=True)
        # Each MODE stores with a different stride; read the block where it actually wrote.
        if mode == 0:
            got = out[:BM * BN].reshape(BM, BN)
        elif mode == 1:
            got = out[:BM].reshape(BM, 1)
        else:
            got = out[:BM * D].reshape(BM, D)
        err = (got - ref).abs().max().item()
        den = ref.abs().max().item()
        rows.append({"variant": NAMES[mode], "compiled_and_ran": True,
                     "max_abs_err": round(err, 6), "ref_max": round(den, 4),
                     "rel": round(err / den, 6) if den else None,
                     "allclose_rtol2e-2": bool(torch.allclose(got, ref, rtol=2e-2, atol=2e-2))})
    except Exception as exc:  # noqa: BLE001 - a compile failure is the result here
        rows.append({"variant": NAMES[mode], "compiled_and_ran": False,
                     "err": f"{type(exc).__name__}: {str(exc)[:120]}"})
    print(json.dumps(rows[-1]), flush=True)

record = {"triton_label": args.triton,
          "triton_loaded": __import__("triton").__version__,
          "device": torch.cuda.get_device_name(0),
          "capability": list(torch.cuda.get_device_capability(0)),
          "torch": torch.__version__, "rows": rows}
if args.out:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=1), encoding="utf-8")
