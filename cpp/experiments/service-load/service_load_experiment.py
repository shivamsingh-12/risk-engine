"""Experiment 32 (Phase 27): where does qre_serve spend its time under load, and what does each fix buy?

Runs qre_serve and qre_load (both C++) on this machine, in the configurations below, and writes CSVs to results/.

    cmake --build build --target qre_serve qre_load
    python3 cpp/experiments/service-load/service_load_experiment.py --build build

Parts:
  1  idle kept-alive connections and many clients, with each worker owning a connection (the first design) or taking
     one request at a time (the fix), without linger
  2  the cost of a cache hit and of a miss by request size: raw-byte lookup on or off, from_chars or strtod
  3  where a cold request's time goes (the Server-Timing phases)
  4  throughput against worker threads when every request computes
  5  request mode with a short linger (a worker waits up to N microseconds for a hot connection's next request,
     only while no other connection is queued): does it win back connection mode's speed without its stalls?
"""
import argparse
import csv
import http.client
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")


class Serve:
    def __init__(self, build, *flags):
        self.p = subprocess.Popen([os.path.join(build, "apps", "qre_serve"), "--port", "0", "--no-access-log", *flags],
                                  stderr=subprocess.PIPE, text=True)
        line = self.p.stderr.readline()
        self.port = int(re.search(r":(\d+) \(", line).group(1))

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.p.terminate()
        self.p.wait(timeout=30)


def load(build, port, path, body=None, connections=4, duration=5.0, warmup=1.0, idle=0, vary=False):
    cmd = [os.path.join(build, "apps", "qre_load"), "--port", str(port), "--path", path, "--connections", str(connections),
           "--duration", str(duration), "--warmup", str(warmup), "--idle", str(idle)]
    if body:
        cmd += ["--body", body]
    if vary:
        cmd += ["--vary-seed"]
    return json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)


def bodies(tmp):
    rng = np.random.default_rng(32)
    paths = {}
    for rows in (250, 1000, 4000):
        r = rng.normal(0, 0.012, (rows, 5)).round(6)
        p = os.path.join(tmp, f"var_{rows}.json")
        json.dump({"returns": r.tolist(), "weights": [0.2] * 5, "methods": ["historical", "parametric", "ewma", "fhs"],
                   "confidence": [0.99, 0.975], "window": 250}, open(p, "w"))
        paths[rows] = p
    p = os.path.join(tmp, "option.json")
    json.dump({"options": [{"type": "call", "spot": 100, "strike": 105, "rate": 0.04, "vol": 0.2, "time": 0.5}]}, open(p, "w"))
    paths["option"] = p
    return paths


def write(name, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(name, r, flush=True)


KEEP = ("ok", "non_2xx", "failed", "timed_out", "rps", "p50_ms", "p99_ms", "p999_ms", "max_ms")


def part1(build, b):
    rows = []
    for dispatch in ("connection", "request"):
        for idle in (0, 2, 4, 8, 32):
            with Serve(build, "--threads", "4", "--dispatch", dispatch, "--linger-us", "0") as s:
                r = load(build, s.port, "/v1/options/price", b["option"], connections=4, duration=6, idle=idle)
            rows.append({"dispatch": dispatch, "threads": 4, "active_clients": 4, "idle_connections": idle, **{k: r[k] for k in KEEP}})
        for clients in (16, 64):
            with Serve(build, "--threads", "4", "--dispatch", dispatch, "--linger-us", "0") as s:
                r = load(build, s.port, "/v1/options/price", b["option"], connections=clients, duration=6)
            rows.append({"dispatch": dispatch, "threads": 4, "active_clients": clients, "idle_connections": 0, **{k: r[k] for k in KEEP}})
    write("part1_dispatch.csv", rows)


def part2(build, b):
    rows = []
    for size in (250, 1000, 4000):
        kb = os.path.getsize(b[size]) / 1024
        for label, flags, vary in (("hit, raw-byte lookup", [], False), ("hit, parse first (before)", ["--no-raw-key"], False),
                                   ("miss, from_chars", [], True), ("miss, strtod (before)", ["--slow-numbers"], True)):
            with Serve(build, "--threads", "4", *flags) as s:
                r = load(build, s.port, "/v1/var", b[size], connections=4, duration=5, vary=vary)
            rows.append({"rows": size, "body_kb": round(kb, 1), "case": label, **{k: r[k] for k in KEEP}})
    write("part2_cache_and_parsing.csv", rows)


def part3(build, b):
    """Server-Timing phases of cold requests (each with a new seed, so none is cached), medians of 25."""
    rows = []
    for size in (250, 1000, 4000):
        base = json.load(open(b[size]))
        for label, flags in (("from_chars", []), ("strtod (before)", ["--slow-numbers"])):
            with Serve(build, "--threads", "2", *flags) as s:
                phases, total = {}, []
                for i in range(26):
                    body = json.dumps({**base, "seed": 1000 + i})
                    c = http.client.HTTPConnection("127.0.0.1", s.port)
                    t0 = time.perf_counter()
                    c.request("POST", "/v1/var", body, {"Content-Type": "application/json"})
                    resp = c.getresponse()
                    resp.read()
                    dt = (time.perf_counter() - t0) * 1000
                    timing = resp.getheader("Server-Timing")
                    c.close()
                    if i == 0:
                        continue                         # first request warms the process
                    total.append(dt)
                    for part in timing.split(", "):
                        n, d = part.split(";dur=")
                        phases.setdefault(n, []).append(float(d))
            rows.append({"rows": size, "body_kb": round(len(body) / 1024, 1), "numbers": label,
                         **{f"{n}_ms": round(statistics.median(v), 3) for n, v in phases.items()},
                         "client_total_ms": round(statistics.median(total), 3)})
    write("part3_phases.csv", rows)


def part4(build, b):
    rows = []
    for threads in (1, 2, 4, 8):
        with Serve(build, "--threads", str(threads)) as s:
            r = load(build, s.port, "/v1/var", b[1000], connections=8, duration=5, vary=True)
        rows.append({"threads": threads, "clients": 8, **{k: r[k] for k in KEEP}})
    write("part4_threads.csv", rows)


def part5(build, b):
    rows = []
    for linger in (0, 50, 200, 1000):
        for clients, idle in ((4, 0), (4, 32), (16, 0), (64, 0)):
            with Serve(build, "--threads", "4", "--linger-us", str(linger)) as s:
                r = load(build, s.port, "/v1/options/price", b["option"], connections=clients, duration=6, idle=idle)
            rows.append({"linger_us": linger, "threads": 4, "active_clients": clients, "idle_connections": idle, **{k: r[k] for k in KEEP}})
    write("part5_linger.csv", rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", default="build")
    ap.add_argument("--parts", default="12345")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    b = bodies(tempfile.mkdtemp(prefix="qre_exp32_"))
    print("cpus:", os.cpu_count(), file=sys.stderr)
    for k, f in (("1", part1), ("2", part2), ("3", part3), ("4", part4), ("5", part5)):
        if k in a.parts:
            f(a.build, b)


if __name__ == "__main__":
    main()
