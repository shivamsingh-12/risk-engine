"""Experiment 28 (Phase 23): what does it take to serve the app from a tenth of a CPU core and 512 MB?

    docker build -t qre-demo .
    python python_reference/experiments/hosted-demo/hosted_demo_experiment.py [--parts latency,load,idle] [--seconds 90]

Needs Docker (all parts run inside the demo image, under --cpus and --memory limits). Results go to results/*.csv.
"""
import argparse
import csv
import json
import os
import random
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = 18123
URL = f"http://127.0.0.1:{PORT}"
NAME = "qre-exp28"
TICKERS = ["AAPL", "MSFT", "NVDA", "JPM", "XOM", "PG", "JNJ", "CAT", "SPY", "TLT", "GLD", "IEF", "EFA", "KO", "GS"]

# The same server without the demo's protections: every request computes, any number may wait, nobody is refused.
UNPROTECTED = """
from qre.web import demo, server
class NoCache(demo.ResultCache):
    def get(self, key): return None
    def put(self, key, body): pass
demo.ResultCache = NoCache
demo.WAITING = 10**9
demo.Slot.__init__.__defaults__ = (10**9, 1e6)
server.serve('0.0.0.0', 10000, demo=True)
"""
# All eight models on a portfolio nobody baked: what the demo declines to do.
ALL_MODELS = """
import json, sys, time
from qre.web import demo
from qre.web.server import App
a = demo.DemoApp(); a.engine_timeout = None; t = time.perf_counter()
App.analyze(a, a._analysis_request(json.loads(sys.argv[1])))
print(time.perf_counter() - t)
"""


def sh(*args, **kw):
    return subprocess.run(args, capture_output=True, text=True, check=True, **kw).stdout.strip()


def call(path, body=None, client=None, timeout=300):
    """(status, seconds)"""
    headers = {"Content-Type": "application/json", **({"X-Forwarded-For": client} if client else {})}
    req = urllib.request.Request(URL + path, None if body is None else json.dumps(body).encode(), headers)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            r.read()
            return r.status, time.perf_counter() - t0
    except urllib.error.HTTPError as e:
        e.read()
        return e.code, time.perf_counter() - t0
    except OSError:
        return 0, time.perf_counter() - t0


def portfolio(rng, n=4):
    return {"holdings": [{"ticker": t, "weight": rng.randint(5, 95)} for t in rng.sample(TICKERS, n)]}


class Box:
    """The demo image running under CPU and memory limits."""

    def __init__(self, image, cpus, code=None):
        subprocess.run(["docker", "rm", "-f", NAME], capture_output=True)
        t0 = time.perf_counter()
        sh("docker", "run", "-d", "--name", NAME, f"--cpus={cpus}", "--memory=512m", "-p", f"{PORT}:10000", image,
           *(["python", "-c", code] if code else []))
        while call("/healthz", timeout=5)[0] != 200:
            time.sleep(0.05)
            if time.perf_counter() - t0 > 120:
                raise RuntimeError(sh("docker", "logs", NAME))
        self.start_s = time.perf_counter() - t0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        subprocess.run(["docker", "rm", "-f", NAME], capture_output=True)

    def peak_memory_mb(self):
        """Most memory the container's processes held at once (sum of resident sets, sampled now)."""
        code = ("import glob\nt=0\nfor p in glob.glob('/proc/[0-9]*/status'):\n"
                "  for l in open(p):\n    if l.startswith('VmHWM'): t=max(t,int(l.split()[1]))\nprint(t/1024)")
        return float(sh("docker", "exec", NAME, "python", "-c", code))


def save(name, rows):
    with open(os.path.join(HERE, "results", name), "w", newline="") as fh:
        w = csv.DictWriter(fh, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def latency(image, repeats=5):
    rows = []
    for cpus in (2, 0.5, 0.1):
        rng = random.Random(1)
        with Box(image, cpus) as box:
            examples = json.loads(urllib.request.urlopen(URL + "/api/examples").read())
            what = {
                "baked example (8 models)": [("/api/analyze", {"holdings": examples[i % 5]["holdings"]}) for i in range(repeats)],
                "own portfolio (4 models)": [("/api/analyze", portfolio(rng)) for _ in range(repeats)],
                "stress test": [("/api/stress", portfolio(rng)) for _ in range(repeats)],
            }
            what["same portfolio again"] = what["own portfolio (4 models)"]
            for name, reqs in what.items():
                t = []
                for path, body in reqs:
                    code, s = call(path, body)
                    assert code == 200, (name, code)
                    t.append(s)
                    time.sleep(0.3 if cpus >= 0.5 else 1.0)          # let the CPU quota refill
                rows.append({"cpus": cpus, "request": name, "median_ms": round(1000 * statistics.median(t), 1),
                             "max_ms": round(1000 * max(t), 1)})
                print(rows[-1], flush=True)
            t = float(sh("docker", "exec", NAME, "python", "-c", ALL_MODELS, json.dumps(portfolio(rng))))
            rows.append({"cpus": cpus, "request": "own portfolio, all 8 models (not offered)",
                         "median_ms": round(1000 * t, 1), "max_ms": round(1000 * t, 1)})
            rows.append({"cpus": cpus, "request": "container start to healthy", "median_ms": round(1000 * box.start_s, 1),
                         "max_ms": round(1000 * box.start_s, 1)})
            print(rows[-2], rows[-1], sep="\n", flush=True)
    save("latency.csv", rows)


def pct(x, q):
    return round(sorted(x)[min(len(x) - 1, int(q * len(x)))], 2) if x else ""


def load(image, seconds):
    """Visitors who each analyze a new portfolio, look at it for 5 seconds, and repeat, at 0.1 CPU. A probe checks
    /healthz once a second and one more visitor opens a baked example every 5 seconds."""
    rows = []
    for mode, code in (("protected", None), ("unprotected", UNPROTECTED)):
        for visitors in (2, 8, 24):
            with Box(image, 0.1, code) as box:
                examples = json.loads(urllib.request.urlopen(URL + "/api/examples").read())
                done, health, opened = [], [], []
                end = time.monotonic() + seconds

                def visitor(k):
                    rng = random.Random(1000 + k)
                    time.sleep(rng.random() * 5)
                    while time.monotonic() < end:
                        done.append((*call("/api/analyze", portfolio(rng), f"10.0.0.{k}"), time.monotonic()))
                        time.sleep(5)

                def probe():
                    while time.monotonic() < end:
                        health.append(call("/healthz")[1])
                        time.sleep(1)

                def opener():
                    i = 0
                    while time.monotonic() < end:
                        opened.append(call("/api/analyze", {"holdings": examples[i % 5]["holdings"]}, "10.9.9.9")[1])
                        i += 1
                        time.sleep(5)
                threads = [threading.Thread(target=visitor, args=(k,), daemon=True) for k in range(visitors)]
                threads += [threading.Thread(target=f, daemon=True) for f in (probe, opener)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(max(0.0, end + 1 - time.monotonic()))
                in_time = [d for d in done if d[2] <= end + 1]
                ok = [s for c, s, _ in in_time if c == 200]
                rows.append({
                    "mode": mode, "visitors": visitors, "answered_per_min": round(60 * len(ok) / seconds, 1),
                    "refused_per_min": round(60 * sum(c == 503 for c, _, _ in in_time) / seconds, 1),
                    "wait_p50_s": pct(ok, 0.5), "wait_max_s": pct(ok, 1.0),
                    "example_p50_s": pct(opened, 0.5), "example_max_s": pct(opened, 1.0), "examples_opened": len(opened),
                    "healthz_p50_s": pct(health, 0.5), "healthz_max_s": pct(health, 1.0),
                    "largest_process_mb": round(box.peak_memory_mb()),
                })
                print(rows[-1], flush=True)
    save("load.csv", rows)


IDLE = """
import json, resource, subprocess, sys, time, urllib.request
idle, streams, secs = sys.argv[1], int(sys.argv[2]), 20
ps = []
for i in range(streams):
    p = subprocess.Popen(['/app/bin/qre_stream', '--data', '/app/data/market_data/long_history_close.csv', '--holdings',
        'AAPL=1,JPM=1,XOM=1,PG=1,JNJ=1,CAT=1', '--weights', '--port', '0', '--rate', '1000', '--publish-hz', '5',
        '--duration', str(secs), '--idle-us', idle], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    ps.append((p, p.stdout.readline()))
import re
port = int(re.search(r':(\\d+)', ps[0][1]).group(1))
time.sleep(secs - 3)
snap = json.loads(urllib.request.urlopen(f'http://127.0.0.1:{port}/snapshot').read())
for p, _ in ps: p.communicate()
u = resource.getrusage(resource.RUSAGE_CHILDREN)
print(json.dumps({'cpu': (u.ru_utime + u.ru_stime) / secs / streams, 'snap': snap}))
"""


def idle(image):
    rows = []
    for idle_us, streams, cpus in ((50, 1, 2), (500, 1, 2), (2000, 1, 2), (5000, 1, 2), (20000, 1, 2),
                                   (50, 1, 0.1), (5000, 1, 0.1), (5000, 3, 0.1)):
        out = json.loads(sh("docker", "run", "--rm", f"--cpus={cpus}", "--memory=512m", image, "python", "-c", IDLE,
                            str(idle_us), str(streams)).splitlines()[-1])
        s = out["snap"]
        lat = s["latency_ns"]["all"]
        rows.append({"cpus": cpus, "idle_us": idle_us, "streams": streams, "cores_per_stream": round(out["cpu"], 4),
                     "ticks_per_s": round(s["ticks_per_sec"]), "p50_ms": round(lat["p50"] / 1e6, 3),
                     "p99_ms": round(lat["p99"] / 1e6, 3)})
        print(rows[-1], flush=True)
    save("idle.csv", rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", default="qre-demo")
    ap.add_argument("--parts", default="latency,load,idle")
    ap.add_argument("--seconds", type=float, default=90)
    a = ap.parse_args()
    if "latency" in a.parts:
        latency(a.image)
    if "load" in a.parts:
        load(a.image, a.seconds)
    if "idle" in a.parts:
        idle(a.image)
