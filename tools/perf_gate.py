"""Phase 39: the CI performance and accuracy gate.

    python3 tools/perf_gate.py --head build/apps/qre_perf [--base base-build/apps/qre_perf]
                               [--golden configs/perf_golden.json] [--threshold 0.05] [--assets]
    python3 tools/perf_gate.py --head build/apps/qre_perf --update-golden      # after an intended change of results

Speed: each case of cpp/apps/qre_perf.cpp runs under valgrind's callgrind, which counts the instructions executed
inside qre_perf_measured() only. With --base (the same harness built against the target branch, in the same job),
a case fails when it needs more than (1 + threshold) times the base's instructions. Instruction counts do not depend
on how busy the shared CI machine is: in Experiment 44 they repeated exactly, where wall time on one machine
varied by up to 59%.
Accuracy: each case's results must match configs/perf_golden.json (relative 1e-8, or the case's own tolerance there).
A pull request that changes results on purpose updates that file with --update-golden, so the change is reviewed.
Page weight (--assets): the gzipped sizes of the page's own files must stay within the budgets in the same file.
Writes a Markdown table to $GITHUB_STEP_SUMMARY when set. Exit code 1 if anything fails.
"""
import argparse
import gzip
import json
import math
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOLDEN = os.path.join(ROOT, "configs", "perf_golden.json")
STATIC = os.path.join(ROOT, "python_reference", "qre", "web", "static")
ASSETS = ["app.js", "engine.js", "imports.js", "style.css", "story.css", "index.html", "engine/qre.wasm"]


def list_cases(binary):
    out = subprocess.run([binary, "--list"], capture_output=True, text=True, check=True, cwd=ROOT).stdout
    return [line.split("\t", 1) for line in out.splitlines() if line.strip()]


def run_case(binary, name, count=True):
    """(instructions or None, results) of one case."""
    if not count:
        out = subprocess.run([binary, "--case", name], capture_output=True, text=True, check=True, cwd=ROOT).stdout
        return None, json.loads(out)["results"]
    with tempfile.TemporaryDirectory() as tmp:
        cg = os.path.join(tmp, "cg.out")
        p = subprocess.run(["valgrind", "--tool=callgrind", "--toggle-collect=qre_perf_measured",
                            f"--callgrind-out-file={cg}", binary, "--case", name],
                           capture_output=True, text=True, cwd=ROOT)
        if p.returncode != 0:
            raise RuntimeError(f"{name}: qre_perf failed under valgrind\n{p.stderr[-2000:]}")
        m = re.search(r"Collected : (\d+)", p.stderr)
        if not m:
            raise RuntimeError(f"{name}: no instruction count in valgrind's output\n{p.stderr[-2000:]}")
        return int(m.group(1)), json.loads(p.stdout)["results"]


def close(a, b, rel):
    return len(a) == len(b) and all(math.isclose(x, y, rel_tol=rel, abs_tol=rel * 1e-3) for x, y in zip(a, b))


def gz_size(path):
    with open(path, "rb") as fh:
        return len(gzip.compress(fh.read(), compresslevel=9, mtime=0))


def fmt(n):
    return f"{n / 1e6:,.1f} M" if n is not None else "–"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--head", required=True, help="qre_perf built from this commit")
    ap.add_argument("--base", help="qre_perf built against the target branch (speed comparison)")
    ap.add_argument("--golden", default=GOLDEN)
    ap.add_argument("--threshold", type=float, default=0.05, help="allowed instruction growth per case (0.05 = 5%%)")
    ap.add_argument("--assets", action="store_true", help="also check the page's gzipped sizes against the budgets")
    ap.add_argument("--update-golden", action="store_true", help="write the head's results as the new expected ones")
    ap.add_argument("--no-count", action="store_true", help="results only, without valgrind (fast local check)")
    ap.add_argument("--cases", help="comma-separated subset")
    a = ap.parse_args(argv)

    golden = json.load(open(a.golden)) if os.path.exists(a.golden) else {"cases": {}, "assets": {}}
    names = [n for n, _ in list_cases(a.head)]
    if a.cases:
        names = [n for n in names if n in a.cases.split(",")]
    if a.base and not os.path.exists(a.base):
        print(f"no base build at {a.base}: checking results and page weight only")
        a.base = None
    base_names = set(n for n, _ in list_cases(a.base)) if a.base else set()

    rows, failures = [], []
    for name in names:
        ih, res = run_case(a.head, name, count=not a.no_count)
        ib = None
        if a.base and name in base_names and not a.no_count:
            try:
                ib = run_case(a.base, name)[0]
            except (RuntimeError, ValueError) as e:    # e.g. the base engine does not know a newer config key
                print(f"{name}: base branch could not run this case, so no speed comparison ({str(e).splitlines()[0]})")
        g = golden["cases"].get(name)
        if a.update_golden:
            golden["cases"][name] = {"results": res, "rel_tol": (g or {}).get("rel_tol", 1e-8),
                                     "instructions": ih if ih is not None else (g or {}).get("instructions")}
            ok_acc = "updated"
        elif g is None:
            ok_acc = "new (no expected results yet)"
        elif close(res, g["results"], g.get("rel_tol", 1e-8)):
            ok_acc = "same"
        else:
            ok_acc = "CHANGED"
            failures.append(f"{name}: results {res} differ from configs/perf_golden.json {g['results']}; if this "
                            "is intended, run  python3 tools/perf_gate.py --head <qre_perf> --update-golden  and commit")
        ratio = ih / ib if ih is not None and ib else None
        if ratio is not None and ratio > 1 + a.threshold:
            failures.append(f"{name}: {fmt(ih)} instructions against {fmt(ib)} on the base branch "
                            f"(+{100 * (ratio - 1):.1f}%, limit +{100 * a.threshold:.0f}%)")
        rows.append((name, ib, ih, ratio, ok_acc))
        print(f"{name:16s} base {fmt(ib):>10s}  head {fmt(ih):>10s}  "
              f"{'' if ratio is None else f'{100 * (ratio - 1):+6.2f}%':>8s}  results {ok_acc}", flush=True)

    asset_rows = []
    if a.assets or a.update_golden:
        budgets = golden.setdefault("assets", {})
        for f in ASSETS:
            p = os.path.join(STATIC, f)
            if not os.path.exists(p):
                continue
            size = gz_size(p)
            if a.update_golden and f not in budgets:
                budgets[f] = int(math.ceil(size * 1.15 / 1024) * 1024)          # 15% headroom, rounded up to a KiB
            limit = budgets.get(f)
            asset_rows.append((f, size, limit))
            print(f"{f:16s} {size / 1024:8.1f} KiB gzipped, budget {'–' if limit is None else f'{limit / 1024:.0f} KiB'}")
            if a.assets and limit is not None and size > limit:
                failures.append(f"{f}: {size / 1024:.1f} KiB gzipped, over its budget of {limit / 1024:.0f} KiB "
                                "(raise it in configs/perf_golden.json only with a reason)")

    if a.update_golden:
        golden["note"] = ("Expected results and page-weight budgets for tools/perf_gate.py (Phase 39). Instruction counts "
                          "are informational: the gate compares against the base branch built in the same CI job.")
        with open(a.golden, "w") as fh:
            json.dump(golden, fh, indent=1)
            fh.write("\n")
        print(f"wrote {os.path.relpath(a.golden, ROOT)}")

    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as fh:
            fh.write("### Performance and accuracy gate\n\n| Case | Base instructions | This change | Difference | Results |\n"
                     "| :-- | --: | --: | --: | :-- |\n")
            for name, ib, ih, ratio, acc in rows:
                fh.write(f"| {name} | {fmt(ib)} | {fmt(ih)} | {'' if ratio is None else f'{100 * (ratio - 1):+.2f}%'} | {acc} |\n")
            if asset_rows:
                fh.write("\n| Page file (gzipped) | Size | Budget |\n| :-- | --: | --: |\n")
                for f, size, limit in asset_rows:
                    fh.write(f"| {f} | {size / 1024:.1f} KiB | {'–' if limit is None else f'{limit / 1024:.0f} KiB'} |\n")
            fh.write("\n" + ("**Failed:**\n\n" + "\n".join(f"- {x}" for x in failures) if failures else "All within limits.") + "\n")
    if failures:
        print("\nFAILED:\n" + "\n".join("  " + x for x in failures), file=sys.stderr)
        return 1
    print("\nAll within limits.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
