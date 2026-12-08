# Triton could not lower flash-attention's core step on Volta (sm_70) — fixed in 3.4.0

A minimal, per-process probe that shows which attention building blocks Triton is able to
compile on a given GPU. On a Tesla V100 with Triton 3.2.0 — the release `torch` 2.6.0 pins — it
produces this:

| variant | what it is | result on 3.2.0 |
| --- | --- | --- |
| `f16_dot_store` | fp16 `tl.dot`, result stored directly | **OK** |
| `f16_dot_reduce` | fp16 `tl.dot`, then `tl.max` over the result (online softmax needs this) | **FAIL** — `LLVM ERROR: Failed to compute parent layout for slice layout.` |
| `f16_dot_chain` | fp16 `tl.dot` whose result feeds a second `tl.dot` (`P @ V`) | **FAIL** — `LLVM ERROR: Failed to emit transfer from register to shared` |
| `f32_dot_softmax` | operands cast to fp32 before `tl.dot`, full online-softmax step | **OK** |

The split is not arbitrary. On 3.2.0 the two variants that compile are the ones that either stop
before softmax or abandon fp16; the two that abort are the two structural requirements of a fused
attention kernel — reducing over the scores to track a running maximum, and feeding the score
block into the second matmul. An fp16 `tl.dot` on its own lowered fine on Volta. The moment the
result participated in the online-softmax recurrence, LLVM aborted.

An abort inside LLVM is a process death, not a Python exception, which is why the probe runs one
variant per subprocess. Trying them in a single interpreter would report the first failure and
silently lose the rest.

## The same four variants across nine Triton releases

The table above was measured on Triton 3.2.0. Before deciding what to do with that finding, the
probe was re-run against every release that ships a cp310 wheel, holding `torch` constant at
2.6.0+cu124 and swapping only Triton — `PYTHONPATH` precedence over the venv's `site-packages`,
with `triton.__version__` asserted in the same interpreter before each run. The record is
`results/bisect_20261208.json`; `build_bisect.py` regenerates it from the per-variant logs in
`results/raw/`, and `verify.py` produced the numeric rows.

| triton | released | pinned by | `f16_dot_store` | `f16_dot_reduce` | `f16_dot_chain` | `f32_dot_softmax` |
| --- | --- | --- | --- | --- | --- | --- |
| 3.2.0 | 2025-01-22 | torch 2.6.0 | OK | **abort**, rc −6 | **abort**, rc −6 | OK |
| 3.3.0 | 2025-04-09 | torch 2.7.0 | fails, rc 1 | fails, rc 1 | fails, rc 1 | OK |
| 3.3.1 | 2025-05-29 | torch 2.7.1 | fails, rc 1 | fails, rc 1 | fails, rc 1 | OK |
| 3.4.0 | 2025-07-30 | torch 2.8.0 | OK | OK | OK | OK |
| 3.5.1 | 2025-11-11 | torch 2.9.0 pins 3.5.0 | OK | OK | OK | OK |
| 3.6.0 | 2026-01-20 | torch 2.10.0 | OK | OK | OK | OK |
| 3.7.1 | 2026-06-17 | — | OK | OK | OK | OK |
| 3.8.0 | 2026-08-28 | — | OK | OK | OK | OK |
| 3.9.0 | 2026-10-27 | — | OK | OK | OK | OK |

3.9.0 publishes no cp310 wheel, so that row ran on python 3.12.16 with the same torch 2.6.0+cu124
and the same driver; the other eight ran on the python 3.10.22 venv of the first table.

Three distinctions survive the run, and they are the reason the headline changed.

**An abort and a failure are not the same bug.** On 3.2.0 the two layout errors come out of
`llvm::report_fatal_error`, which raises a C++ exception across the pybind boundary, is never
caught, and terminates the process with SIGABRT (rc −6). On 3.3.0 and 3.3.1 the same variants
return rc 1 with a catchable `RuntimeError: PassManager::run failed`, and a *different* message —
`LLVM ERROR: Unsupported rounding mode for conversion.` So 3.3.x is not the same hole re-opened:
the layout path stopped killing the process, and a separate conversion problem took its place. A
caller can survive the second shape; it cannot survive the first.

**The 3.2.0 abort literal is absent from every shipped binary from 3.3.0 on.** Counting occurrences
of each error string inside `triton/_C/libtriton.so` (`results/raw/strings_check.json`):

| triton | `Failed to compute parent layout for slice layout` | `Failed to emit transfer from register to shared` |
| --- | ---: | ---: |
| 3.2.0 | 1 | 1 |
| 3.3.0, 3.3.1, 3.4.0 | 0 | 1 |
| 3.5.1 through 3.9.0 | 0 | 0 |

`Unsupported rounding mode for conversion` is present in all nine. This is corroborating evidence
only: a binary can build a message at runtime, and a missing literal does not by itself prove the
code path is gone.

**Compiling is not the same as computing.** `verify.py` runs the same kernel against a torch fp32
reference. On 3.4.0, 3.8.0 and 3.9.0 all four variants agree with the reference
(`rtol=atol=2e-2`), with identical maximum absolute errors across the three releases — 1.9e-05
(`f16_dot_store`), 1.9e-05 (`f16_dot_reduce`), 0.000107 (`f16_dot_chain`), 1e-05
(`f32_dot_softmax`). On 3.2.0 the script dies before printing any row, at `f16_dot_reduce` — which
is the same abort seen from the other side.

So the finding stands for the release it originally measured, and does not stand for Triton today:
**every release from 3.4.0 (2025-07-30) compiles all four and gets them right.** For anyone on a
V100, the practical consequence is a version floor rather than a workaround — the chain is
`vllm 0.8.5 → torch==2.6.0 → triton==3.2.0` (read from each package's PyPI metadata, not from the
image), and the first torch that moves past the boundary is 2.8.0 with triton 3.4.0. There is no
live defect here to report upstream.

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
(`results/probe_20261208.json`, variant `f16_dot_reduce`), which is what made the vLLM symptom look
like an architecture-level lowering gap rather than one project's kernel bug. The matrix above
narrows that reading: it was a gap in the release that the stack was pinned to, not a permanent
property of Volta support in Triton.

By contrast, on the same machine: the XFormers prefill path and n-gram speculative decoding did not
touch this kernel and ran fine. So the asymmetry was not "Volta is too slow for this feature" but
"this feature's Triton route did not compile on this architecture in that release, and the routes
that survived did so because they are implemented in CUDA".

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
  reporter on Triton 3.2.0 — the version of the first table above) was closed **2026-01-16 as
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
- Two things explain why nothing tracked this, and both are still true on `main` as read
  2026-12-08. Triton's `README.md` lists its platform support as **"NVIDIA GPUs (Compute Capability
  8.0+)"** — Volta is outside the advertised contract. And
  [triton-lang/triton#9970](https://github.com/triton-lang/triton/pull/9970), *"[BACKEND] Restore
  MMA support for Turing GPUs"*, was **closed unmerged on 2026-04-09** after 10 comments; in it a
  maintainer states the policy: *"We don't want to officially support it. We are fine with some
  small best effort support but nothing more."* Pre-Ampere tensor-core lowering is a lower priority
  than the tracker's silence suggests, which is consistent with a gap like this one closing as a
  side effect of layout work rather than as a Volta fix.
- The matrix above is what keeps this repository from becoming an eighth "+1" on the vLLM thread:
  it does not identify the change that closed the gap (no commit-level bisect was run), but it
  bounds it to a six-month window — 3.2.0 shipped 2025-01-22, and 3.4.0 compiled all four on
  2025-07-30 — and shows that the downstream reports describe a defect that no longer reproduces.

`f16_dot_store` / `f16_dot_reduce` / `f16_dot_chain` is that unanswered question answered: reducing
over a dot result, and chaining one dot into the next, are not exotic requests — they are what any
online-softmax attention body does, and on 3.2.0 they were the only two things on this list that
LLVM refused. That they compile now does not make #4598's request less reasonable at the time it was
made; it just means the question stopped being load-bearing.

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

For the version sweep, one `torch` install was reused and only Triton changed: each release was
`uv pip install --target`-ed into its own directory and given precedence over the venv's
`site-packages` through `PYTHONPATH`, then `triton.__version__` was printed in the same interpreter
to prove the intended build was the one under test. `verify.py` runs the four kernels against a
torch fp32 reference:

```bash
python verify.py --triton 3.9.0 --out results/raw/3.9.0/numeric.json
python build_bisect.py        # rebuilds results/bisect_20261208.json from results/raw/
```

`build_bisect.py` reads only the captured logs; the numbers in the two tables above are not typed
into the README by hand, and the script refuses a log in which the GPU guard declined to start.
`results/raw/sweep_harness.json` is the per-version output of the sweep driver itself (loaded
version, exit code, whether `LLVM ERROR` appeared, how many claims the guard rejected before the run
started), kept because a retry count is the difference between "this version failed" and "this
version was never measured".

## What this does not claim

- **No control run on another architecture.** The probe is architecture-agnostic by design, but every
  row of both tables was executed on the same sm_70 card. The version sweep says nothing about
  Ampere or Hopper; if anything, it makes a non-Volta control less interesting, since the releases
  that pass are the ones everyone uses. Run `python probe.py --gpu <n>` elsewhere and open an issue
  with the JSON.
- **Release-level boundary, not a fix.** No Triton was built from source, so this identifies the
  first *wheel* where all four variants compile (3.4.0) and not the commit that fixed it, nor
  whether it was fixed deliberately for Volta. Releases without a cp310 wheel were skipped on the
  python 3.10 venv; 3.9.0 was tested on python 3.12 instead, so its row differs in interpreter while
  holding torch and driver constant. Current `main` was not measured.
- **No performance measurement.** On 3.2.0 the fp32 variant compiling was not a fix: Volta's tensor
  cores are fp16, so casting operands to fp32 gives up the hardware that `tl.dot` exists to use.
  Whether the fp16 path on 3.4.0+ is actually fast on a V100 was not measured, and on this box the
  host CPU was saturated (load average 69-86 on 72 cores), so timings taken there would not be
  defensible. Device-side CUDA-event timing would be needed.
- **No upstream issue was filed.** The four variants and the raw logs are in a state to be reported,
  but filing them would assert a defect that no Triton release since 3.4.0 reproduces. If a future
  release regresses, `results/bisect_20261208.json` and `results/raw/` are the report.
- **The vLLM side is as-recorded.** Those observations came from a specific version during an engine
  bring-up, and were not re-run against a newer vLLM; the dependency chain quoted above comes from
  PyPI metadata, not from inspecting the image.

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

The nine-release sweep used the same card, driver and torch build; only Triton changed, and the 3.9.0
row the same way with python 3.12.16 because that wheel does not exist for 3.10. Both environments
are recorded inside `results/bisect_20261208.json`, which is generated by `build_bisect.py` from the
logs under `results/raw/` rather than written by hand.
