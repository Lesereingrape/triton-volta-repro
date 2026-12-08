# Triton cannot lower flash-attention's core step on Volta (sm_70)

A minimal, per-process probe that shows which attention building blocks Triton is able to
compile on a given GPU. On a Tesla V100 it produces this:

| variant | what it is | result |
| --- | --- | --- |
| `f16_dot_store` | fp16 `tl.dot`, result stored directly | **OK** |
| `f16_dot_reduce` | fp16 `tl.dot`, then `tl.max` over the result (online softmax needs this) | **FAIL** — `LLVM ERROR: Failed to compute parent layout for slice layout.` |
| `f16_dot_chain` | fp16 `tl.dot` whose result feeds a second `tl.dot` (`P @ V`) | **FAIL** — `LLVM ERROR: Failed to emit transfer from register to shared` |
| `f32_dot_softmax` | operands cast to fp32 before `tl.dot`, full online-softmax step | **OK** |

The split is not arbitrary. The two variants that compile are the ones that either stop before
softmax or abandon fp16; the two that abort are the two structural requirements of a fused
attention kernel — reducing over the scores to track a running maximum, and feeding the score
block into the second matmul. An fp16 `tl.dot` on its own lowers fine on Volta. The moment the
result participates in the online-softmax recurrence, LLVM aborts.

An abort inside LLVM is a process death, not a Python exception, which is why the probe runs one
variant per subprocess. Trying them in a single interpreter would report the first failure and
silently lose the rest.

## Why this matters beyond one kernel

Fused attention written in Triton is the path that popular serving stacks take for the features
that avoid a separate softmax pass over memory. On the same V100, the same machine, at the same
time, vLLM 0.8.5 started with `--enable-chunked-prefill --max-num-batched-tokens 512` served four
`POST /v1/completions` requests with `200 OK` and then aborted:

```
INFO:     172.17.0.1:48028 - "POST /v1/completions HTTP/1.1" 200 OK
LLVM ERROR: Failed to compute parent layout for slice layout.
ERROR 12-04 07:35:55 [client.py:305] RuntimeError('Engine process (pid 302) died.')
```

That is the failure mode worth naming. This is not a startup error you catch in CI and work around
once — the engine comes up, warms up, passes health checks, serves traffic, and then kills itself
mid-request on whichever input first exercises the Triton path. `results/vllm_chunked_prefill_crash.txt`
is the excerpt above with surrounding context.

The same layout error also appears in our own hand-written Triton attention kernel on this card
(`results/probe_20261208.json`, variant `f16_dot_reduce`), which is what makes the vLLM symptom
look like an architecture-level lowering gap rather than one project's kernel bug.

By contrast, on the same machine: the XFormers prefill path and n-gram speculative decoding did not
touch this kernel and ran fine. So the asymmetry is not "Volta is too slow for this feature" but
"this feature's Triton route does not compile on this architecture, and the routes that survive do
so because they are implemented in CUDA".

One caveat on the evidence: the `--enable-prefix-caching` control is asserted here from the same
mechanism, but **its log capture failed at the time** (the container was already dead when logs were
collected), so that half is described from notes rather than from a surviving log. Only the
chunked-prefill crash above has primary evidence in this repository.

## Prior art (searched 2026-12-08, GitHub issue/PR title+body search)

The symptom is not unknown. What is missing is a minimal decomposition of it, which is what this
repository provides.

- **The error string does not appear in Triton's tracker at all.** Searching
  `repo:triton-lang/triton "Failed to compute parent layout"` returns **0** results;
  `repo:vllm-project/vllm "Failed to compute parent layout"` returns **7**. Every report so far has
  landed downstream, in vLLM, where it looks like a vLLM bug.
- [vllm-project/vllm#15235](https://github.com/vllm-project/vllm/issues/15235) (2025-03-20,
  reporter on Triton 3.2.0 — the same version as the matrix above) was closed **2026-01-16 as
  `not_planned`, by the stale bot** for lack of activity, not by a fix. Its last human report
  describes the failure mode measured here: the server hosts the model fine and answers `curl`
  requests, and dies once a caller exercises the other path.
- [vllm-project/vllm#17152](https://github.com/vllm-project/vllm/issues/17152) and
  [vllm-project/vllm#17449](https://github.com/vllm-project/vllm/issues/17449) are the same
  layout error, also closed.
- [vllm-project/vllm#17392](https://github.com/vllm-project/vllm/issues/17392)
  ("Failed to run model Qwen3-30B-A3B on DGX V100x4", 40 comments) was closed 2025-11-07 by
  [vllm-project/vllm#28305](https://github.com/vllm-project/vllm/pull/28305) — a **documentation-only
  change, +4/−0 in `docs/usage/troubleshooting.md`**, describing a *different* error
  (`the provided PTX was compiled with an unsupported toolchain`, i.e. driver/CUDA forward
  compatibility). So the V100 thread was resolved by attributing it to the environment. That page
  now also states that forward compatibility is **"only supported on select professional and
  datacenter NVIDIA GPUs"**.
- On the Triton side there is exactly one adjacent item:
  [triton-lang/triton#4598](https://github.com/triton-lang/triton/pull/4598), a 2024 RFC to support
  lowering of the nested layout `#slice->#dot->#mma` — the mechanism the `f16_dot_chain` variant
  needs. It was closed after one comment: *"As mentioned let's wait to see if this change is really
  needed. In the meantime it is better if this stays downstream."*

`f16_dot_store` / `f16_dot_reduce` / `f16_dot_chain` is that unanswered question answered: reducing
over a dot result, and chaining one dot into the next, are not exotic requests — they are what any
online-softmax attention body does, and they are the only two things on this list that LLVM refuses.

## Usage

Requires a CUDA GPU and a Triton that matches your torch build.

```bash
python probe.py --gpu 2
python probe.py --gpu 2 --out results/probe.json
```

`--out` writes a self-describing record: the variant results plus the exact python / torch /
triton / capability / device / driver that produced them, collected in a subprocess so the
reporting process never loads CUDA.

`--gpu` goes through `gpu_guard.claim_gpu`, which reads that card's memory and utilisation and
**refuses to start if anyone else is on it**. On a shared machine, the polite failure is not
starting.

## What this does not claim

- **No control run on another architecture.** The probe is architecture-agnostic by design, but so
  far it has only been executed on sm_70. Until the same four variants are run on Ampere/Hopper,
  this is an observation about this machine, not a proven property of Triton's Volta backend.
  Run `python probe.py --gpu <n>` elsewhere and open an issue with the JSON.
- **No version bisect.** Whether this is a regression, a long-standing gap, or fixed in a newer
  Triton is untested here. The environment block pins what was observed, nothing more.
- **No performance measurement.** The fp32 variant compiling does not make it a fix: Volta's
  tensor cores are fp16, so casting operands to fp32 gives up the hardware that `tl.dot` exists to
  use. The magnitude of that cost was deliberately not measured, because on this box the host CPU
  was saturated (load average 69-86 on 72 cores) and timings taken there would not be defensible.
  Device-side CUDA-event timing would be needed.
- **Not an upstream bug report.** This repository reproduces and describes; the vLLM-side
  observations were made on a specific version during an engine bring-up and are reported as
  recorded, not re-verified against current `main`.

## Reproduction environment

`results/probe_20261208.json` was produced by `probe.py` on:

```
python   3.10.22
torch    2.6.0+cu124   (CUDA 12.4)
triton   3.2.0
device   Tesla V100-PCIE-32GB
capability (7, 0)
driver   575.51.03
```
