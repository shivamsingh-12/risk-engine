"""Experiment 44 (Phase 39): can a CI gate catch slowdowns on a shared machine without crying wolf?

Part A, stability. Every case of cpp/apps/qre_perf.cpp, 5 times natively (wall time, best of 3 each) and 5 times
under callgrind (instructions inside qre_perf_measured): the spread (max/min - 1) of each.
Part B, detection. Copies of cpp/ with planted changes, built like CI (Release, g++), compared with the clean build by
tools/perf_gate.py's own functions:
  P0  a comment added to the kernel                         -> must pass (no false alarm)
  P1  the kernel computes the portfolio's losses twice      -> slower kernel_scenario
  P2  the GARCH-t likelihood takes each day's log twice     -> slower garch_fit, same results
  P3  Kendall's tau back to the O(n^2) pair count           -> slower dependence, same results
  P4  the HMM stops at a looser tolerance (1e-8 -> 1e-5)     -> faster, but different results: the accuracy check
Run from the repo root:  python3 python_reference/experiments/perf-gate/gate_experiment.py BUILD_DIR   (~15 minutes)"""
import csv
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import perf_gate as pg  # noqa: E402

PLANTS = {
    "P0 comment only": [("include/qre/kernel/scenario.hpp", "namespace qre::kernel{", "namespace qre::kernel{   //planted comment")],
    "P1 kernel losses twice": [("include/qre/kernel/scenario.hpp", "        portfolio_losses(R, T, N, w, losses);\n        double v = 0.0, e = 0.0;",
                                "        portfolio_losses(R, T, N, w, losses);\n        portfolio_losses(R, T, N, w, losses);\n        double v = 0.0, e = 0.0;")],
    "P2 GARCH-t log twice": [("include/qre/risk/garch.hpp", "            ll += c - 0.5 * std::log(h[t]) - 0.5 * (nu + 1.0)",
                              "            ll += c - 0.25 * std::log(h[t]) - 0.25 * std::log(h[t]) - 0.5 * (nu + 1.0)")],
    "P3 naive Kendall": [("include/qre/risk/dependence.hpp", "        inline double kendall_tau_b(const std::vector<double>& x, const std::vector<double>& y){\n            const std::size_t n = x.size();",
                          "        inline double kendall_tau_b(const std::vector<double>& x, const std::vector<double>& y){\n            if(x.size() > 1) return kendall_tau_b_naive(x, y);\n            const std::size_t n = x.size();")],
    "P4 looser HMM tolerance": [("include/qre/models/hmm.hpp", "    inline Fit choose(const std::vector<double>& x, int max_iter = 1000, double tol = 1e-8){",
                                 "    inline Fit choose(const std::vector<double>& x, int max_iter = 1000, double tol = 1e-5){")],
}


def build(src_cpp, out):
    subprocess.run(["cmake", "-S", src_cpp, "-B", out, "-DCMAKE_BUILD_TYPE=Release", "-DQRE_BUILD_TESTS=OFF",
                    "-DQRE_BUILD_EXPERIMENTS=OFF"], check=True, capture_output=True)
    subprocess.run(["cmake", "--build", out, "--target", "qre_perf", "--parallel"], check=True, capture_output=True)
    return os.path.join(out, "apps", "qre_perf")


def main():
    clean = os.path.join(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "build"), "apps", "qre_perf")
    only = sys.argv[2].split(",") if len(sys.argv) > 2 else None        # plant ids to (re)run, e.g. P2
    names = [n for n, _ in pg.list_cases(clean)]
    golden = json.load(open(pg.GOLDEN))

    if only:
        with open(os.path.join(HERE, "results", "stability.csv")) as fh:
            rows = [{**r, "instr_min": int(r["instr_min"])} for r in csv.DictReader(fh)]
        return part_b(clean, names, golden, rows, only)
    # Part A
    rows = []
    for n in names:
        reps = 3 if n == "engine_ci" else 5
        counts = [pg.run_case(clean, n)[0] for _ in range(reps)]
        rows.append({"case": n, "runs": reps, "instr_min": min(counts), "instr_spread": max(counts) / min(counts) - 1})
        print(rows[-1], flush=True)
    walls = {n: [] for n in names}
    for _ in range(5):
        out = subprocess.run([clean, "--time", "--repeat", "3"], capture_output=True, text=True, cwd=ROOT).stdout
        for l in out.splitlines():
            walls[l.split()[0]].append(float(l.split()[1]))
    for r in rows:
        w = walls[r["case"]]
        r["wall_ms_median"] = round(statistics.median(w), 2)
        r["wall_spread"] = round(max(w) / min(w) - 1, 4)
        r["instr_spread"] = round(r["instr_spread"], 6)
    with open(os.path.join(HERE, "results", "stability.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    part_b(clean, names, golden, rows, None)


def part_b(clean, names, golden, rows, only):
    base_counts = {r["case"]: r["instr_min"] for r in rows}
    det = []
    with tempfile.TemporaryDirectory() as tmp:
        for plant, edits in PLANTS.items():
            if only and plant.split()[0] not in only:
                continue
            src = os.path.join(tmp, "src")
            shutil.rmtree(src, ignore_errors=True)
            shutil.copytree(os.path.join(ROOT, "cpp"), src, ignore=shutil.ignore_patterns("build*"))
            for f, a, b in edits:
                p = os.path.join(src, f)
                s = open(p).read()
                assert s.count(a) == 1, (plant, f)
                open(p, "w").write(s.replace(a, b))
            binary = build(src, os.path.join(tmp, "b-" + plant.split()[0]))
            for n in names:
                ih, res = pg.run_case(binary, n)
                ratio = ih / base_counts[n]
                g = golden["cases"][n]
                same = pg.close(res, g["results"], g.get("rel_tol", 1e-8))
                speed_fail = ratio > 1.05
                det.append({"plant": plant, "case": n, "change": round(ratio - 1, 5), "results_same": same,
                            "gate": "FAIL" if (speed_fail or not same) else "pass"})
                print(det[-1], flush=True)
    path = os.path.join(HERE, "results", "detection.csv")
    if only and os.path.exists(path):
        with open(path) as fh:
            keep = [r for r in csv.DictReader(fh) if r["plant"].split()[0] not in only]
        det = sorted(keep + det, key=lambda r: (r["plant"], names.index(r["case"])))
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(det[0]))
        wr.writeheader()
        wr.writerows(det)


if __name__ == "__main__":
    main()
