"""Phase 23: the app as a public demo on a very small server.

    python -m qre.web --demo --host 0.0.0.0 --port 10000        serve
    python -m qre.web.demo bake DIR                              compute the example results ahead of time

The local app trusts its one user. A public one cannot, and the free host it runs on has a tenth of a CPU core and
512 MB of memory. So the demo:

  data       uses only the stored price history (no Yahoo Finance calls from a public server)
  baked      ships the example portfolios' results, computed when the image is built, so the first page is instant
  cache      keeps recent results in memory as JSON bytes (least recently used go first, bounded by size)
  one slot   runs one calculation at a time; a few requests may wait, the rest get 503 + Retry-After
  models     runs the four fast models for portfolios that are not baked, and says so in the notes
  limits     bounds holdings, history, request rate per visitor, and the time a calculation may take
  streams    gives each visitor their own qre_stream (a few at most, two minutes each), reached through this server
             at /stream/<token>, because qre_stream itself listens on localhost only and hosts expose one port

Per-visitor limits use the first X-Forwarded-For address, which the host's proxy sets. A client could fake that
header on another host, so the limits are a courtesy; the single slot and the stream cap are what protect the server.
"""
import collections
import datetime as dt
import hashlib
import json
import os
import re
import secrets
import select
import socket
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit

import numpy as np

from qre.data import hardening as hd
from qre.web import data, streaming, tickers
from qre.web.server import App, MAX_QUOTES

MAX_HOLDINGS = 10
MIN_DAYS = 500                   # a ticker needs prices on 90% of the last this-many rows to be offered
MAX_YEARS = 5
MAX_VALUE = 1e12
WAITING = 4                      # requests that may wait for the slot
WAIT_S = 60.0
ENGINE_TIMEOUT_S = 120.0
CACHE_BYTES = 32 * 1024 * 1024
MAX_STREAMS = 3
STREAM_S = 120                   # lifetime of one stream
STREAM_CONNECT_S = 20            # a stream nobody connects to is stopped after this
STREAM_RATE = 1000               # ticks per second
STREAM_IDLE_US = 5000            # qre_stream sleep when idle: 1.5% of a core instead of 16% (Experiment 28)
DEFAULT_SHOCKS = [{"ticker": "SPY", "shock": -0.2}]          # what the page asks for when it opens

EXAMPLES = [
    {"name": "Six large stocks", "holdings": [(t, 1) for t in ("AAPL", "CAT", "JNJ", "JPM", "PG", "XOM")]},
    {"name": "Big tech", "holdings": [(t, 1) for t in ("AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META")]},
    {"name": "60/40 stocks and bonds", "holdings": [("SPY", 60), ("IEF", 40)]},
    {"name": "Multi-asset", "holdings": [("SPY", 30), ("EFA", 15), ("EEM", 5), ("IEF", 25), ("LQD", 10), ("GLD", 10),
                                         ("VNQ", 5)]},
    {"name": "Long stocks, short financials", "holdings": [("SPY", 80), ("TLT", 50), ("XLF", -30)]},
]


STANDARD_VALUE = 100_000
CONFIDENCE = (0.99, 0.975, 0.95)       #what the guided flow asks for (Phase 28): its three levels of caution


def scale_value(out, value):
    """An analysis computed for STANDARD_VALUE, as it reads for `value` (only these two fields are in money)."""
    if isinstance(out, (bytes, str)):
        out = json.loads(out)
    out = {**out, "input": {**out["input"], "value": value}}
    if out.get("latest") and out["latest"].get("pnl") is not None:
        out["latest"] = {**out["latest"], "pnl": out["latest"]["pnl"] * value / STANDARD_VALUE}
    return out


class Rejected(Exception):
    """A request the server will not serve right now: HTTP status, message, seconds to wait."""

    def __init__(self, code, message, retry_after):
        super().__init__(message)
        self.code, self.retry_after = code, int(max(1, retry_after))


#In the stored file but not offered: since late October 2026 PARA's prices are another security's (tools/update_prices.py)
EXCLUDED = {"PARA": "PARA's recent prices belong to a different security, so the demo does not offer it"}


class StoredPrices:
    """The stored history, parsed once. Same interface as a price fetcher."""

    def __init__(self, path=data.LONG_HISTORY):
        self.table = hd.load_price_csv(path)
        recent = np.isfinite(self.table.prices[-MIN_DAYS:])            # blanks on holidays and odd missing days are fine
        self.tickers = [t for j, t in enumerate(self.table.tickers) if not t.startswith("^") and t not in EXCLUDED
                        and recent[:, j].sum() >= 0.9 * MIN_DAYS]
        self.last_date = dt.date.fromisoformat(self.table.dates[-1])

    def __call__(self, tickers, start, end):
        for t in tickers:
            if t in EXCLUDED:
                raise data.DataError(EXCLUDED[t])
        missing = [t for t in tickers if t not in self.table.tickers]
        if missing:
            raise data.DataError(f"{', '.join(missing)} not in the demo's {len(self.tickers)} tickers. "
                                 f"Try one of: {', '.join(self.tickers)}")
        keep = [i for i, d in enumerate(self.table.dates) if start <= d < end]
        cols = [self.table.tickers.index(t) for t in tickers]
        return [self.table.dates[i] for i in keep], list(tickers), self.table.prices[keep][:, cols]


class NoCache:
    """PriceCache's interface without the disk: prices are already in memory."""

    def get(self, source, tickers, start, end, fetcher, now=None, refresh=False):
        return (*fetcher(tickers, start, end), True)


class ResultCache:
    """Finished responses as JSON bytes: a read-only baked directory, then an in-memory LRU bounded by bytes."""

    def __init__(self, baked_dir=None, max_bytes=CACHE_BYTES):
        self.baked = baked_dir if baked_dir and os.path.isdir(baked_dir) else None
        self.max_bytes = max_bytes
        self.items = collections.OrderedDict()
        self.bytes = 0
        self.lock = threading.Lock()

    @staticmethod
    def key(kind, parts):
        return hashlib.sha256(json.dumps([kind, parts], sort_keys=True).encode()).hexdigest()[:32]

    def baked_path(self, key):
        return os.path.join(self.baked, key + ".json") if self.baked else None

    def get(self, key):
        with self.lock:
            if key in self.items:
                self.items.move_to_end(key)
                return self.items[key]
        p = self.baked_path(key)
        if p and os.path.isfile(p):
            with open(p, "rb") as fh:
                return fh.read()
        return None

    def put(self, key, body):
        if len(body) > self.max_bytes:
            return
        with self.lock:
            self.bytes += len(body) - len(self.items.pop(key, b""))
            self.items[key] = body
            while self.bytes > self.max_bytes:
                self.bytes -= len(self.items.popitem(last=False)[1])


class RateLimiter:
    """Token bucket per client: `burst` requests at once, then one every `every_s` seconds."""

    def __init__(self, burst, every_s, clock=time.monotonic, max_clients=5000):
        self.burst, self.every_s, self.clock, self.max_clients = burst, every_s, clock, max_clients
        self.state = collections.OrderedDict()
        self.lock = threading.Lock()

    def take(self, client):
        with self.lock:
            now = self.clock()
            tokens, last = self.state.pop(client, (self.burst, now))
            tokens = min(self.burst, tokens + (now - last) / self.every_s)
            ok = tokens >= 1.0
            self.state[client] = (tokens - 1.0 if ok else tokens, now)
            while len(self.state) > self.max_clients:
                self.state.popitem(last=False)
        if not ok:
            raise Rejected(429, "too many requests; please slow down", (1.0 - tokens) * self.every_s + 1)

    def refund(self, client):
        """Give back the token of a request that turned out to cost nothing (answered from stored results)."""
        with self.lock:
            if client in self.state:
                tokens, last = self.state[client]
                self.state[client] = (min(self.burst, tokens + 1.0), last)


class Slot:
    """One calculation at a time, with a short bounded queue."""

    def __init__(self, waiting=WAITING, wait_s=WAIT_S):
        self.lock = threading.Lock()
        self.count = threading.Lock()
        self.inside = 0
        self.waiting, self.wait_s = waiting, wait_s

    def __enter__(self):
        with self.count:
            if self.inside > self.waiting:
                raise Rejected(503, "the demo server is busy with other visitors; try again in a moment", 10)
            self.inside += 1
        if not self.lock.acquire(timeout=self.wait_s):
            with self.count:
                self.inside -= 1
            raise Rejected(503, "the demo server is busy with other visitors; try again in a moment", 20)
        return self

    def __exit__(self, *exc):
        self.lock.release()
        with self.count:
            self.inside -= 1


class Streams:
    """Up to MAX_STREAMS qre_stream processes, one per visitor, each addressed by an unguessable token."""

    def __init__(self, exe=None, max_streams=MAX_STREAMS, life_s=STREAM_S, connect_s=STREAM_CONNECT_S):
        self.exe, self.max_streams, self.life_s, self.connect_s = exe, max_streams, life_s, connect_s
        self.sessions = {}
        self.starting = 0
        self.lock = threading.Lock()

    def start(self, *args, **kw):
        self.reap()
        with self.lock:
            if len(self.sessions) + self.starting >= self.max_streams:
                raise Rejected(503, "all live streams are in use; one frees up within two minutes", 30)
            self.starting += 1
        mgr = streaming.StreamManager(self.exe, duration=self.life_s, idle_us=STREAM_IDLE_US, publish_hz=5,
                                      at_exit=False)
        try:
            st = mgr.start(*args, **kw)
            token = secrets.token_urlsafe(18)
            with self.lock:
                self.sessions[token] = {"mgr": mgr, "port": st["port"], "born": time.monotonic(), "connected": False}
        except BaseException:
            mgr.stop()
            raise
        finally:
            with self.lock:
                self.starting -= 1
        t = threading.Timer(self.connect_s + 0.5, self.reap)
        t.daemon = True
        t.start()
        return {"running": True, "source": st["source"], "tickers": st["tickers"], "path": f"/stream/{token}",
                "token": token, "seconds": self.life_s}

    def connect(self, token):
        """The local port for a token, once: a second connection to the same stream is refused."""
        with self.lock:
            s = self.sessions.get(token)
            if s is None or s["connected"]:
                return None
            s["connected"] = True
            return s["port"]

    def stop(self, token=None):
        with self.lock:
            found = [self.sessions.pop(token)] if token in self.sessions else []
        for s in found:
            s["mgr"].stop()
        return {"running": False}

    def stop_all(self):
        for token in list(self.sessions):
            self.stop(token)

    def reap(self):
        now = time.monotonic()
        with self.lock:
            old = [t for t, s in self.sessions.items()
                   if now - s["born"] > self.life_s + 5 or (not s["connected"] and now - s["born"] > self.connect_s)
                   or not s["mgr"].status()["running"]]
        for t in old:
            self.stop(t)


class DemoApp(App):
    public = True

    def __init__(self, baked_dir=None, qre_run=None, qre_stream=None, prices=None, version=None, slot=None):
        self.prices = prices or StoredPrices()
        last = self.prices.last_date
        super().__init__(None, fetchers={"stored": self.prices}, qre_run=qre_run, qre_stream=qre_stream,
                         quotes=lambda t: {}, clock=lambda: dt.datetime.combine(last, dt.time(18, 0)))
        self.cache = NoCache()
        self.stress_fetchers = {"stored": self.prices}
        self.streams = Streams(qre_stream)
        self.results = ResultCache(baked_dir)
        self.slot = slot or Slot()
        self.version = version or "dev"
        self.engine_timeout = ENGINE_TIMEOUT_S
        self.requests = RateLimiter(30, 2.0)
        self._caller = threading.local()                  #the client of the request this thread is answering
        self.stream_starts = RateLimiter(4, 30.0)

    # ---- what the page reads first
    def status(self):
        st = super().status()
        return {"engine": st["engine"], "yfinance": False, "default_models": "all",
                "stream": {"available": st["stream"]["available"]}, "tickers": tickers.listing(self.prices.tickers),
                "accounts": st["accounts"], "ocr": st["ocr"],
                "demo": {"data_to": self.prices.last_date.isoformat(), "tickers": self.prices.tickers,
                         "max_holdings": MAX_HOLDINGS, "max_years": MAX_YEARS, "stream_seconds": STREAM_S,
                         "stream_rate": STREAM_RATE, "version": self.version[:12]}}

    def _stream_status(self):
        return {"available": streaming.find_qre_stream(self.streams.exe) is not None}

    def examples(self):
        return [{"name": e["name"], "source": "stored",
                 "holdings": [{"ticker": t, "weight": w} for t, w in e["holdings"]]} for e in EXAMPLES]

    # ---- requests
    def _clean(self, req, **fields):
        """The holdings, checked and rounded, plus only the named fields: nothing else reaches the engine."""
        h = req.get("holdings")
        if not isinstance(h, list) or not all(isinstance(x, dict) for x in h):
            raise data.DataError("holdings must be a list of {ticker, weight}")
        tickers, w = self._holdings(req)
        if len(tickers) > MAX_HOLDINGS:
            raise data.DataError(f"the demo takes at most {MAX_HOLDINGS} holdings")
        out = {"holdings": [{"ticker": t, "weight": round(x, 6)} for t, x in zip(tickers, w)], "source": "stored"}
        for k, default in fields.items():
            out[k] = req.get(k, default)
        if "years" in fields:
            try:
                out["years"] = int(out["years"])
            except (TypeError, ValueError):
                raise data.DataError("history must be a whole number of years") from None
            if not 2 <= out["years"] <= MAX_YEARS:
                raise data.DataError(f"the demo takes 2 to {MAX_YEARS} years of history")
        if "value" in fields:
            try:
                out["value"] = round(self._value(req), 2)
            except TypeError:
                raise data.DataError("portfolio value must be a number") from None
            if out["value"] > MAX_VALUE:
                raise data.DataError("portfolio value is too large")
        return out

    def _cached(self, kind, req, compute):
        key = self.results.key(kind, req)
        body = self.results.get(key)
        client = getattr(self._caller, "client", None)
        if body is not None and client:
            #Phase 29: the limit protects the CPU; an answer that is already stored costs nothing, so it is not counted
            self.requests.refund(client)
            self._caller.client = None
        if body is None:
            with self.slot:
                body = self.results.get(key)                # someone ahead in the queue may have computed it
                if body is None:
                    try:
                        body = json.dumps(compute(req)).encode()
                    except subprocess.TimeoutExpired:
                        raise Rejected(503, "that calculation took too long for this small server; try fewer holdings "
                                            "or less history", 30) from None
                    self.results.put(key, body)
        return body

    def _analysis_request(self, req):
        r = self._clean(req, years=3, value=STANDARD_VALUE, confidence=list(CONFIDENCE), models="all", combination="equal")
        try:
            r["confidence"] = [round(float(c), 4) for c in r["confidence"]]
        except (TypeError, ValueError):
            raise data.DataError("confidence levels must be numbers") from None
        if not 1 <= len(r["confidence"]) <= 3:
            raise data.DataError("choose one to three confidence levels")
        return r

    def analyze(self, req):
        r = self._analysis_request(req)
        #Phase 28: results are fractions of the portfolio, so every value shares one stored result (the baked examples
        #are computed at STANDARD_VALUE) and only the money fields are scaled for the visitor's own amount
        value, r["value"] = r["value"], float(STANDARD_VALUE)       #a float, as _clean writes it: the key is its JSON
        if r["models"] == "all" and self.results.get(self.results.key("analyze", r)) is None:
            r["models"] = "fast"
            out = self._cached("analyze-fast", r, self._analyze_fast)
        else:
            out = self._cached("analyze", r, super().analyze)
        return out if value == STANDARD_VALUE else scale_value(out, value)

    def _analyze_fast(self, r):
        out = App.analyze(self, r)
        out["data"]["notes"].append("This small demo server runs the four fast models for portfolios you enter. The "
                                    "examples show all eight; to run them on anything, use the app on your own computer.")
        return out

    def latest_prices(self, req):
        """Phase 30: latest stored closes, for imported share counts. Only the stored prices exist here."""
        raw = req.get("tickers")
        if not isinstance(raw, list) or not raw or len(raw) > MAX_QUOTES:
            raise data.DataError(f"send a list of 1 to {MAX_QUOTES} tickers")
        r = {"tickers": sorted({str(t).strip().upper()[:12] for t in raw if str(t).strip()}), "source": "stored"}
        return self._cached("quotes", r, super().latest_prices)

    def scenarios(self, req):
        """Phase 31: one stored answer per set of holdings and years, whatever the weights (the sliders move them)."""
        r = self._clean(req, years=3)
        r["holdings"] = [{"ticker": h["ticker"], "weight": 1.0} for h in r["holdings"]]
        return self._cached("scenarios", r, super().scenarios)

    def stress(self, req):
        r = self._clean(req, value=100000, shocks=None, horizon_days=10, confidence=0.99, reverse_loss=0.2)
        r["shocks"] = r["shocks"] or []
        if not isinstance(r["shocks"], list) or len(r["shocks"]) > 5:
            raise data.DataError("the demo takes at most 5 shocks")
        return self._cached("stress", r, super().stress)

    def optimize(self, req):
        r = self._clean(req, years=3, method="min_variance", min_weight=0.0, max_weight=1.0, gamma=5.0)
        return self._cached("optimize", r, super().optimize)

    def options(self, req):
        r = self._clean(req, value=100000, years=3, options=None, confidence=0.99)
        if not isinstance(r["options"], list) or len(r["options"]) > 8:
            raise data.DataError("add one to eight options")
        r["options"] = [{k: o.get(k) for k in ("underlying", "kind", "strike_pct", "days", "contracts", "vol")}
                        if isinstance(o, dict) else o for o in r["options"]]
        return self._cached("options", r, super().options)

    def stream_start(self, req):
        r = self._clean(req, value=100000)
        with self.slot:
            return super().stream_start({**r, "mode": "simulated", "rate": STREAM_RATE, "speed": 0.02})

    def stream_stop(self, req):
        return self.streams.stop(str(req.get("token", "")))

    def close(self):
        self.streams.stop_all()

    # ---- hooks called by the HTTP handler
    def admit(self, path, headers, peer):
        client = (headers.get("X-Forwarded-For") or peer).split(",")[0].strip()[:64]
        (self.stream_starts if path == "/api/stream/start" else self.requests).take(client)
        self._caller.client = None if path == "/api/stream/start" else client    #one request per thread

    def log(self, **fields):
        line = json.dumps({"ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds"), **fields})
        sys.stdout.write(line + "\n")                    # one write, so lines from two threads do not mix
        sys.stdout.flush()

    def bake(self, out_dir):
        """Compute every example's first page with all eight models, and write it where ResultCache looks."""
        os.makedirs(out_dir, exist_ok=True)
        for ex in self.examples():
            t0 = time.perf_counter()
            r = self._analysis_request({"holdings": ex["holdings"]})
            body = json.dumps(App.analyze(self, r)).encode()
            weights = json.loads(body)["input"]["weights"]
            s = self._clean({"holdings": [{"ticker": h["ticker"], "weight": w} for h, w in zip(ex["holdings"], weights)],
                             "value": 100000, "shocks": DEFAULT_SHOCKS},
                            value=100000, shocks=None, horizon_days=10, confidence=0.99, reverse_loss=0.2)
            jobs = [("analyze", r, body), ("stress", s, json.dumps(App.stress(self, s)).encode())]
            #Phase 28: the story's "calmer mix" card, exactly as the page asks for it (long-only, two or more holdings)
            if len(weights) > 1 and all(w > 0 for w in weights):
                o = self._clean({"holdings": [{"ticker": h["ticker"], "weight": w} for h, w in zip(ex["holdings"], weights)],
                                 "source": "stored", "years": 3, "method": "min_variance", "min_weight": 0, "max_weight": 1, "gamma": 5},
                                years=3, method="min_variance", min_weight=0.0, max_weight=1.0, gamma=5.0)
                jobs.append(("optimize", o, json.dumps(App.optimize(self, o)).encode()))
            for kind, req, b in jobs:
                with open(os.path.join(out_dir, ResultCache.key(kind, req) + ".json"), "wb") as fh:
                    fh.write(b)
            print(f"baked {ex['name']} in {time.perf_counter() - t0:.1f} s", flush=True)


# ------------------------------------------------------------------------------------------ WebSocket pass-through
KEY_RE = re.compile(r"^[A-Za-z0-9+/]{22}==$")


def same_origin(headers):
    """Browsers always send Origin on a WebSocket; it must be the page's own host. Other clients send none."""
    origin = headers.get("Origin")
    return not origin or urlsplit(origin).netloc.lower() == (headers.get("Host") or "").lower()


def relay_websocket(client, headers, port, max_s):
    """Forward the handshake to qre_stream on localhost, then copy bytes both ways until either side closes."""
    key = headers.get("Sec-WebSocket-Key", "")
    if not KEY_RE.match(key):
        raise ValueError("bad Sec-WebSocket-Key")
    with socket.create_connection(("127.0.0.1", port), timeout=5) as up:
        up.sendall(("GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                    f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        client.settimeout(10)                      # a visitor who stops reading is dropped
        end = time.monotonic() + max_s
        while time.monotonic() < end:
            ready, _, _ = select.select([client, up], [], [], 5.0)
            for s in ready:
                chunk = s.recv(65536)
                if not chunk:
                    return
                (up if s is client else client).sendall(chunk)


def main(argv):
    if len(argv) == 2 and argv[0] == "bake":
        app = DemoApp()
        app.engine_timeout = None
        app.bake(argv[1])
        return 0
    print("usage: python -m qre.web.demo bake DIR", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
