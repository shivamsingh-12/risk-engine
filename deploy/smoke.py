"""Phase 23: check a running demo from the outside, as a visitor's browser would use it.

    python deploy/smoke.py http://localhost:8000
    python deploy/smoke.py https://YOUR-APP.onrender.com --wait 180      (a sleeping free server needs about a minute)
    python deploy/smoke.py URL --version SHA --wait 1500                  after a deploy: wait until SHA is serving

Standard library only. Exit code 0 if every check passes.
"""
import argparse
import base64
import json
import os
import socket
import ssl
import sys
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit


def call(base, path, body=None, timeout=150):
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "User-Agent": "qre-smoke"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def read_exactly(sock, n):
    out = b""
    while len(out) < n:
        chunk = sock.recv(n - len(out))
        if not chunk:
            raise RuntimeError("stream closed early")
        out += chunk
    return out


def first_messages(base, path, n=3, timeout=30, origin=None):
    """Open a WebSocket by hand and return its handshake status and first n text messages."""
    u = urlsplit(base)
    tls = u.scheme == "https"
    sock = socket.create_connection((u.hostname, u.port or (443 if tls else 80)), timeout=timeout)
    if tls:
        sock = ssl.create_default_context().wrap_socket(sock, server_hostname=u.hostname)
    with sock:
        key = base64.b64encode(os.urandom(16)).decode()
        sock.sendall((f"GET {path} HTTP/1.1\r\nHost: {u.netloc}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                      f"Origin: {origin or base}\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        head = b""
        while b"\r\n\r\n" not in head:
            head += read_exactly(sock, 1)
        status, out = int(head.split()[1]), []
        while status == 101 and len(out) < n:
            b0, b1 = read_exactly(sock, 2)
            size = b1 & 127
            if size > 125:
                size = int.from_bytes(read_exactly(sock, 2 if size == 126 else 8), "big")
            payload = read_exactly(sock, size)
            if b0 & 15 == 1:
                out.append(json.loads(payload))
        return status, out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("url")
    p.add_argument("--wait", type=float, default=60, help="seconds to wait for the server to wake up")
    p.add_argument("--version", help="wait (up to --wait) until /healthz reports this git commit")
    p.add_argument("--max-age-days", type=int, help="fail if the newest stored close is older than this")
    a = p.parse_args()
    base = a.url.rstrip("/")
    failed = []

    def check(name, fn):
        t0 = time.perf_counter()
        try:
            note, ok = fn() or "", True
        except Exception as e:
            note, ok = f"{type(e).__name__}: {e}", False
            failed.append(name)
        print(f"{'ok  ' if ok else 'FAIL'} {name:<34}{1000 * (time.perf_counter() - t0):8.0f} ms  {note}", flush=True)

    def health():
        end = time.monotonic() + a.wait
        version = None
        while True:
            try:
                code, _, body = call(base, "/healthz", timeout=70)
                if code == 200 and json.loads(body).get("ok"):
                    version = json.loads(body)["version"]
                    if not a.version or version == a.version:
                        break
            except (OSError, ValueError):
                code = None
            assert time.monotonic() < end, (f"running {version}, expected {a.version}" if version else
                                            f"not healthy after {a.wait:.0f} s (last status {code})")
            time.sleep(2 if version is None else 15)
        return f"version {version[:12]}"

    def page():
        for path, text in (("/", b"app.js"), ("/app.js", b"React"), ("/vendor/react.production.min.js", b"react")):
            code, headers, body = call(base, path)
            assert code == 200 and text in body, f"{path}: {code}"
            assert "default-src 'self'" in {k.lower(): v for k, v in headers.items()}["content-security-policy"]

    state = {}

    def status():
        st = json.loads(call(base, "/api/status")[2])
        state["examples"] = json.loads(call(base, "/api/examples")[2])
        assert st["engine"].startswith("C++"), st["engine"]
        assert st["stream"]["available"] and st["demo"]["tickers"]
        if a.max_age_days is not None:
            import datetime as dt
            age = (dt.date.today() - dt.date.fromisoformat(st["demo"]["data_to"])).days
            assert age <= a.max_age_days, f"newest close is {age} days old"
        return f"prices to {st['demo']['data_to']}, {len(st['demo']['tickers'])} tickers"

    def analyze(req, models):
        code, _, body = call(base, "/api/analyze", req)
        assert code == 200, body[:200]
        r = json.loads(body)
        assert len(r["risk"]["models"]) == models, r["risk"]["models"]
        return r

    def examples():
        for ex in state["examples"]:
            analyze({"holdings": ex["holdings"]}, 8)
        return f"{len(state['examples'])} examples, 8 models each"

    own = {"holdings": [{"ticker": "MSFT", "weight": 37}, {"ticker": "TLT", "weight": 41}, {"ticker": "GLD", "weight": 22}]}

    def custom():
        r = analyze(own, 4)
        return f"engine {r['timing_s']['engine']:.2f} s"

    def stress():
        code, _, body = call(base, "/api/stress", {**own, "shocks": [{"ticker": "SPY", "shock": -0.2}]})
        assert code == 200 and json.loads(body)["scenarios"], body[:200]

    def options():
        code, _, body = call(base, "/api/options", {**own, "options": [{"underlying": "MSFT", "kind": "put", "strike_pct": 95, "days": 30, "contracts": 1}]})
        assert code == 200, body[:200]
        out = json.loads(body)
        assert len(out["methods"]) == 7 and out["recommended"] == "fhs_full_vol", [m["key"] for m in out["methods"]]
        return f"VaR {out['methods'][-2]['var']:,.0f}"

    def rejects():
        for req in ({"holdings": [{"ticker": "NOPE", "weight": 1}]}, {"holdings": "x"}, {**own, "years": 99}, []):
            code, _, body = call(base, "/api/analyze", req)
            assert code == 400, f"{req}: {code} {body[:100]}"

    def stream():
        code, _, body = call(base, "/api/stream/start", own)
        assert code == 200, body[:200]
        st = json.loads(body)
        code, msgs = first_messages(base, st["path"])
        assert code == 101 and len(msgs) == 3, f"handshake {code}, {len(msgs)} messages"
        call(base, "/api/stream/stop", {"token": st["token"]})
        assert first_messages(base, st["path"])[0] == 404, "a stopped stream is still reachable"

    for name, fn in (("healthy", health), ("page and security headers", page), ("status", status),
                     ("examples (computed at build)", examples), ("own portfolio", custom), ("stress test", stress), ("options", options),
                     ("bad requests get 400", rejects), ("live stream over WebSocket", stream)):
        check(name, fn)
        if name == "healthy" and failed:
            break
    print("all checks passed" if not failed else f"failed: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
