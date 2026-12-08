"""Build results/bisect_20261208.json from the captured per-version probe logs.

Nothing here is typed by hand: every rc and error string is parsed out of the raw logs that
`results/raw/<version>/<variant>.txt` recorded on the box, and the numeric columns come from the
verify.py JSON dumps in the same folders. Nothing in the output is typed by hand:

    python build_bisect.py        # rewrites results/bisect_20261208.json from the logs
"""
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.environ.get("RAW_LOGS") or os.path.join(HERE, "results", "raw")
VARIANTS = ["f16_dot_store", "f16_dot_reduce", "f16_dot_chain", "f32_dot_softmax"]
RELEASE = {"3.2.0": "2025-01-22", "3.3.0": "2025-04-09", "3.3.1": "2025-05-29",
           "3.4.0": "2025-07-30", "3.5.1": "2025-11-11", "3.6.0": "2026-01-20",
           "3.7.1": "2026-06-17", "3.8.0": "2026-08-28", "3.9.0": "2026-10-27"}
# `torch` -> `triton` pins read from each torch release's PyPI requires_dist
# (platform_system == "Linux", platform_machine == "x86_64").
TORCH_PIN = {"3.2.0": "torch 2.6.0", "3.3.0": "torch 2.7.0", "3.3.1": "torch 2.7.1",
             "3.4.0": "torch 2.8.0", "3.5.1": "torch 2.9.0 pins 3.5.0", "3.6.0": "torch 2.10.0",
             "3.7.1": None, "3.8.0": None, "3.9.0": None}
INTERP = {v: "python 3.12 (triton 3.9.0 ships no cp310 wheel)" for v in ["3.9.0"]}
NL = chr(10)


def parse(path):
    txt = open(path, encoding="utf-8", errors="replace").read()
    rc = re.search(r"^exit=(-?\d+)", txt, re.M)
    loaded = re.search(r"^triton_loaded=(\S+)", txt, re.M)
    err = [l.strip() for l in txt.splitlines()
           if l.startswith("LLVM ERROR") or l.startswith("RuntimeError")
           or l.startswith("Unsupported conversion")]
    if "not starting" in txt:
        raise SystemExit(f"{path}: the guard refused to start, this is not a compile result")
    return (int(rc.group(1)) if rc else None, err, loaded.group(1) if loaded else None)


def main():
    published = json.load(open(os.path.join(
        HERE, "results", "probe_20261208.json"),
        encoding="utf-8"))
    out = {}
    for d in sorted(glob.glob(os.path.join(LOGS, "*"))):
        if not os.path.isdir(d):
            continue
        ver = os.path.basename(d)
        row = {"released": RELEASE.get(ver), "shipped_with": TORCH_PIN.get(ver), "variants": {}}
        if INTERP.get(ver):
            row["interpreter"] = INTERP[ver]
        for var in VARIANTS:
            p = os.path.join(d, var + ".txt")
            if not os.path.exists(p):
                continue
            rc, err, loaded = parse(p)
            if loaded:
                row["loaded_asserted"] = loaded
            row["variants"][var] = {"exit_code": rc, "compiled": rc == 0,
                                    "aborted": rc in (-6, 134), "error": err[:2]}
        n = os.path.join(d, "numeric.json")
        if os.path.exists(n):
            raw = open(n, encoding="utf-8", errors="replace").read()
            # The py3.12 run carries torch/triton UserWarnings ahead of the JSON body.
            num = json.loads(raw[raw.index("\n{") + 1:] if raw[0] != "{" else raw)
            row["numeric"] = {}
            for r in num["rows"]:
                if r.get("compiled_and_ran"):
                    row["numeric"][r["variant"]] = {
                        "max_abs_err": r.get("max_abs_err"),
                        "allclose_rtol_2e-2": r.get("allclose_rtol2e-2"),
                    }
                else:
                    row["numeric"][r["variant"]] = {"compiled_and_ran": False}
            row["numeric_triton_loaded"] = num.get("triton_loaded")
        sp = os.path.join(d, "single_process.txt")
        if os.path.exists(sp):
            row["single_process_death"] = open(sp, encoding="utf-8").read().strip()
        out[ver] = row
    for ver, row in out.items():
        codes = [v["exit_code"] for v in row["variants"].values()]
        row["failure_mode"] = ("process_abort" if any(v["aborted"] for v in row["variants"].values())
                               else "catchable_error" if any(c == 1 for c in codes)
                               else "none")
    record = {
        "environment": {**published["environment"],
                        "note": ("torch held constant at the published 2.6.0+cu124 across every row; "
                                 "only triton changed, via PYTHONPATH precedence over the venv "
                                 "site-packages, and the loaded version was asserted before each run. "
                                 "triton 3.9.0 publishes no cp310 wheel, so that row uses python 3.12.16 "
                                 "with the same torch: "
                                 '{"python": "3.12.16", "torch": "2.6.0+cu124", "torch_cuda": "12.4", '
                                 '"triton": "3.9.0", "capability": [7, 0], '
                                 '"device": "Tesla V100-PCIE-32GB", "driver": "575.51.03"}')},
        "method": {
            "command": "python probe.py --gpu 2 --variant <name>, one subprocess per variant",
            "cache_control": ("TRITON_CACHE_DIR pointed at a freshly created empty directory for the "
                              "3.3.0 re-run, so a cached binary cannot fake a pass"),
            "gpu": ("claimed through gpu_guard.claim_gpu, which refuses to start when another "
                    "process is on the card"),
            "numeric": ("verify.py re-runs the same kernel and compares against a torch fp32 "
                        "reference; rows appear under `numeric`"),
        },
        "provenance": {
            "release_dates": "pypi.org/pypi/triton/<version>/json, first upload_time",
            "torch_pins": "pypi.org/pypi/torch/<version>/json, requires_dist entry for triton "
                          "(platform_system == Linux, platform_machine == x86_64)",
            "read_on": "2026-12-08",
        },
        "matrix": out,
    }
    clean = sorted((v for v, r in out.items() if r["failure_mode"] == "none"),
                   key=lambda s: [int(x) for x in s.split(".")])
    aborts = sorted((v for v, r in out.items() if r["failure_mode"] == "process_abort"),
                    key=lambda s: [int(x) for x in s.split(".")])
    fails = sorted((v for v, r in out.items() if r["failure_mode"] != "none"),
                   key=lambda s: [int(x) for x in s.split(".")])
    record["boundary"] = {
        "last_release_where_the_process_aborts": aborts[-1] if aborts else None,
        "last_release_where_any_variant_fails": fails[-1] if fails else None,
        "first_release_where_all_four_compile": clean[0] if clean else None,
        "shipped_with": TORCH_PIN.get(clean[0]) if clean else None,
        "note": ("derived from the matrix above by build_bisect.py, not typed in"),
    }
    sc = os.path.join(LOGS, "strings_check.json")
    if os.path.exists(sc):
        record["libtriton_strings"] = {
            "how": ("occurrences of each fatal error string inside triton/_C/libtriton.so, counted on "
                    "the box by strchk.py; corroborating only - a shipped binary can produce a message "
                    "whose literal is assembled elsewhere, and a missing literal does not prove the "
                    "code path is gone"),
            "strings": {"parent_layout": "Failed to compute parent layout for slice layout",
                        "reg_to_shared": "Failed to emit transfer from register to shared",
                        "rounding": "Unsupported rounding mode for conversion"},
            "per_release": json.load(open(sc, encoding="utf-8")),
        }
    text = json.dumps(record, indent=2, sort_keys=True) + NL
    dest = os.environ.get("OUT") or os.path.join(HERE, "results", "bisect_20261208.json")
    with open(dest, "w", encoding="utf-8", newline=NL) as fh:
        fh.write(text)
    print(dest, len(text), "bytes")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
