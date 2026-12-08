"""Which attention building blocks Triton can lower for this GPU.

One variant per process, because a failure is an abort inside LLVM, not a Python exception:
once `LLVM ERROR:` fires the process dies, so the variants cannot be tried sequentially in a
single interpreter.

    python probe.py --gpu 2                                  # one line per variant
    python probe.py --gpu 2 --out results/probe.json         # plus machine-readable record
    python probe.py --gpu 2 --variant f16_dot_chain          # (internal: a single variant)

Each variant is a real piece of an attention kernel, not a synthetic construct: BM=BN=64, D=128,
fp16 operands. The first two differ only in whether the result of `tl.dot` is reduced, which is
exactly what online softmax adds on top of the QK^T product.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from gpu_guard import claim_gpu, driver_version  # noqa: E402

VARIANTS = {
    "f16_dot_store": "fp16 tl.dot, result stored directly",
    "f16_dot_reduce": "fp16 tl.dot, then tl.max over the result (online softmax needs this)",
    "f16_dot_chain": "fp16 tl.dot whose result feeds a second tl.dot (P @ V)",
    "f32_dot_softmax": "operands cast to fp32 before tl.dot, full online-softmax step",
}

p = argparse.ArgumentParser()
p.add_argument("--gpu", type=int, required=True)
p.add_argument("--variant", choices=VARIANTS)
p.add_argument("--out", type=Path)
args = p.parse_args()


def environment():
    """Record what produced this result, without loading CUDA in the reporting process."""
    meta = subprocess.run(
        [sys.executable, "-c",
         "import json,torch,triton;"
         "print(json.dumps({'python':__import__('sys').version.split()[0],"
         "'torch':torch.__version__,'torch_cuda':torch.version.cuda,'triton':triton.__version__,"
         "'capability':list(torch.cuda.get_device_capability(0)),"
         "'device':torch.cuda.get_device_name(0)}))"],
        capture_output=True, text=True, env={**__import__('os').environ,
                                             "CUDA_VISIBLE_DEVICES": str(args.gpu)})
    env = json.loads(meta.stdout) if meta.returncode == 0 else {"unavailable": meta.stderr[-200:]}
    env["driver"] = driver_version()
    env["gpu_index"] = args.gpu
    return env


if args.variant is None:
    rows = []
    for name, what in VARIANTS.items():
        r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--gpu", str(args.gpu),
                            "--variant", name], capture_output=True, text=True)
        err = (r.stderr.strip().splitlines() or [""])[-1][:160] if r.returncode else ""
        rows.append({"variant": name, "what": what, "compiles": r.returncode == 0, "error": err})
        print(f"{name:18s} {'OK  ' if r.returncode == 0 else 'FAIL'} {what}{(' -- ' + err) if err else ''}", flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"environment": environment(), "variants": rows}, indent=2))
    sys.exit(0)

claim_gpu(args.gpu)
import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402


@triton.jit
def probe(Q, K, V, Out, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, MODE: tl.constexpr):
    rows = tl.arange(0, BM)
    d = tl.arange(0, D)
    cols = tl.arange(0, BN)
    q = tl.load(Q + rows[:, None] * D + d[None, :])
    kt = tl.load(K + cols[None, :] * D + d[:, None])
    v = tl.load(V + cols[:, None] * D + d[None, :])
    if MODE == 0:
        s = tl.dot(q, kt)
        tl.store(Out + rows[:, None] * BN + cols[None, :], s)
    elif MODE == 1:
        s = tl.dot(q, kt)
        m = tl.max(s, 1)
        tl.store(Out + rows, m)
    elif MODE == 2:
        s = tl.dot(q, kt)
        o = tl.dot(s.to(tl.float16), v)
        tl.store(Out + rows[:, None] * D + d[None, :], o)
    else:
        s = tl.dot(q.to(tl.float32), kt.to(tl.float32))
        m = tl.max(s, 1)
        pr = tl.exp2(s - m[:, None])
        l = tl.sum(pr, 1)
        o = tl.dot(pr, v.to(tl.float32)) / l[:, None]
        tl.store(Out + rows[:, None] * D + d[None, :], o)


BM, BN, D = 64, 64, 128
q = torch.randn(BM, D, device="cuda").half()
k = torch.randn(BN, D, device="cuda").half()
v = torch.randn(BN, D, device="cuda").half()
out = torch.empty(BM * D, device="cuda", dtype=torch.float32)
mode = list(VARIANTS).index(args.variant)
probe[(1,)](q, k, v, out, D=D, BM=BM, BN=BN, MODE=mode, num_warps=4)
torch.cuda.synchronize()
assert torch.isfinite(out[:BM]).all()
print("ok")
